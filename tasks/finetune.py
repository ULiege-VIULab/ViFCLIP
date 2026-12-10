"""FT-1 -- downstream video-text retrieval fine-tuning (MSR-VTT / DiDeMo / ActivityNet / MSVD).

Thin entry point on top of the pre-training code: the dataloaders, the training loop (`train`), the
model/optimizer/scheduler construction (`setup_model(pretrain=False)`, which loads `pretrained_path` and
interpolates the temporal positional embedding 8 -> 12 frames) and the evaluation wrapper are the ones of
`tasks/pretrain.py` / `tasks/model_setup.py` / `tasks/validation.py`. What this file adds:

  * the global batch is fixed (Table 10: 256) and split over the GPUs, instead of a per-GPU batch;
  * a pre-flight check that the training videos exist (ActivityNet's are currently not staged);
  * a checkpoint-coverage report: every key of the model must come from the checkpoint (or be listed),
    and the weights must actually be the checkpoint's -- `load_state_dict(strict=False)` is silent;
  * the checkpoint rule is "last epoch" (no selection on the test set) and the test set is evaluated
    every `eval_freq` epochs + after the last epoch;
  * a `run_info.json` (git hash, config, seed, checkpoint, environment) next to the outputs.

Loss: global VTC only (one caption <-> the video [CLS]); see finetune/finetune_base.py.

Run (torchrun is mandatory, even on one GPU -- the shared code calls torch.distributed unconditionally):
    torchrun --standalone --nproc_per_node=4 tasks/finetune.py finetune/msrvtt.py \
        output_dir <dir> pretrained_path <ckpt> max_txt_l <context> ...      (or: sbatch finetune/run.sh)
"""
import datetime
import json
import logging
import os
import random
import socket
import subprocess
import sys
import time
from os.path import join

import pandas as pd
import torch
import torch.backends.cudnn as cudnn
import torch.distributed as dist

from models.utils import set_memory_efficient_gelu
from models.viclip import ViCLIP
from tasks.pretrain import setup_dataloaders, train
from tasks.validation import validate as validate
from tasks.model_setup import setup_model
from utils.config import setup_main
from utils.distributed import get_rank, get_world_size, is_main_process, local_broadcast_process_authkey, setup_seed

logger = logging.getLogger(__name__)

# keys that legitimately differ in shape between the checkpoint and the fine-tuned model
# (interpolated by setup_model -> interpolate_pos_embed_vit)
RESIZED_KEYS = ("vision_encoder.temporal_positional_embedding",)
# checkpoint modules that the fine-tuned model does not build when their flag is off. The vifclip checkpoint
# carries `inter_frame_attention.*`: it is only used by the sub-caption loss, which FT-1a does not use.
DROPPABLE_PREFIXES = ("inter_frame_attention.",)


class FinetuneViCLIP(ViCLIP):
    """ViCLIP whose modules that no loss of this run reaches do not require grad.

    DDP (find_unused_parameters=False, as in pre-training) raises on the second step if a trainable parameter
    receives no gradient. `inter_frame_attention` is only used by the sub-caption loss.
    """

    def __init__(self, config, is_pretrain=True):
        # identical math, -1.5 GiB peak at 64 clips x 12 frames (models/utils.py::_QuickGELUFn)
        set_memory_efficient_gelu(config.get("memory_efficient_gelu", False))
        super().__init__(config=config, is_pretrain=is_pretrain)
        if hasattr(self, "inter_frame_attention") and not config.get("use_subcaption_alignment", False):
            for p in self.inter_frame_attention.parameters():
                p.requires_grad = False
            logger.info("inter_frame_attention is not used by the global VTC loss -> frozen (no grad)")


# --------------------------------------------------------------------------------------------------
# pure helpers
# --------------------------------------------------------------------------------------------------
def resolve_batch(config, world_size):
    """Per-GPU batch size such that the GLOBAL batch is `config.global_batch_size` (0: keep `config.batch_size`)."""
    global_batch = int(config.get("global_batch_size", 0))
    if global_batch <= 0:
        return int(config.batch_size)
    assert global_batch % world_size == 0, \
        f"global_batch_size {global_batch} is not divisible by the number of GPUs {world_size}"
    return global_batch // world_size


def preflight_check_videos(train_file, num_samples=300, min_found=0.98, seed=0):
    """Fail fast (before any model is built) if the training videos are not on disk.

    A missing video is silently replaced by a random one in the dataset (dataset/base_dataset.py), so a
    folder without the training videos would otherwise train on a handful of videos without any error.
    """
    triples = [train_file] if isinstance(train_file[0], str) else train_file
    stats = {}
    for ann_path, video_root, *_ in triples:
        with open(ann_path) as f:
            ann = json.load(f)
        videos = sorted({v for a in ann for v in ([a["video"]] if isinstance(a["video"], str) else a["video"])})
        sample = random.Random(seed).sample(videos, min(num_samples, len(videos)))
        missing = [v for v in sample if not os.path.exists(join(video_root, v))]
        found = 1.0 - len(missing) / max(1, len(sample))
        stats[ann_path] = dict(videos=len(videos), sampled=len(sample), missing=len(missing), found=found)
        logger.info(f"pre-flight {os.path.basename(ann_path)}: {len(videos)} videos, "
                    f"{len(sample) - len(missing)}/{len(sample)} sampled videos found in {video_root}")
        if found < min_found:
            raise RuntimeError(
                f"Training videos missing: only {len(sample) - len(missing)}/{len(sample)} sampled videos of "
                f"{ann_path} exist under {video_root} (e.g. {missing[:3]}). Stage the videos and point "
                f"train_file[1] at them (see the dataset config in finetune/).")
    return stats


def compare_state_dicts(ckpt_state, model_state, droppable_prefixes=DROPPABLE_PREFIXES, resized_keys=RESIZED_KEYS):
    """Key/shape coverage of a checkpoint against the fine-tuned model.

    Returns dict(missing=[model keys not in the ckpt], unexpected=[ckpt keys not in the model, minus droppable
    modules the model does not build], shape_mismatch=[(key, ckpt_shape, model_shape)], dropped=[...]).
    """
    missing = sorted(k for k in model_state if k not in ckpt_state)
    extra = sorted(k for k in ckpt_state if k not in model_state)
    dropped, unexpected = [], []
    for k in extra:
        has_module = any(m.startswith(k.split(".")[0] + ".") for m in model_state)
        if k.startswith(tuple(droppable_prefixes)) and not has_module:
            dropped.append(k)
        else:
            unexpected.append(k)
    shape_mismatch = [
        (k, tuple(ckpt_state[k].shape), tuple(model_state[k].shape))
        for k in model_state
        if k in ckpt_state and ckpt_state[k].shape != model_state[k].shape and k not in resized_keys
    ]
    return dict(missing=missing, unexpected=unexpected, shape_mismatch=shape_mismatch, dropped=dropped)


def assert_checkpoint_loaded(ckpt_state, model_state, resized_keys=RESIZED_KEYS, max_report=10):
    """Every key the two share (except the interpolated ones) must be bit-identical after the load."""
    different = [
        k for k in model_state
        if k in ckpt_state and k not in resized_keys and ckpt_state[k].shape == model_state[k].shape
        and not torch.equal(ckpt_state[k].to(model_state[k].device, model_state[k].dtype), model_state[k])
    ]
    assert not different, f"{len(different)} tensors differ from the checkpoint right after the load: {different[:max_report]}"


def check_checkpoint_coverage(path, model_without_ddp):
    """Fail loudly instead of `strict=False` silently dropping / keeping the wrong weights."""
    ckpt = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
    ckpt_state = ckpt["model"] if "model" in ckpt else ckpt["module"]
    model_state = model_without_ddp.state_dict()
    report = compare_state_dicts(ckpt_state, model_state)
    logger.info(f"checkpoint coverage: {len(model_state)} model tensors, {len(ckpt_state)} checkpoint tensors, "
                f"missing {len(report['missing'])}, unexpected {len(report['unexpected'])}, "
                f"dropped (module not built) {len(report['dropped'])}, shape mismatch {len(report['shape_mismatch'])}")
    if report["dropped"]:
        logger.info(f"dropped checkpoint tensors (module not built in this run): {report['dropped'][:4]} ...")
    if report["missing"] or report["unexpected"] or report["shape_mismatch"]:
        raise RuntimeError(
            f"{path} does not match the model built from the config (wrong max_txt_l / pe_stretch / frame tokens / "
            f"registers?): missing={report['missing'][:10]} unexpected={report['unexpected'][:10]} "
            f"shape_mismatch={report['shape_mismatch'][:10]}")
    assert_checkpoint_loaded(ckpt_state, model_state)
    logger.info("checkpoint coverage OK: every shared tensor is bit-identical to the checkpoint")
    return report


def _git(*args):
    try:
        return subprocess.check_output(["git", *args], cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except Exception:  # not a git checkout
        return None


def write_run_info(config, extra):
    """Reproducibility record: commit, config, seed, checkpoint, environment."""
    ckpt = config.pretrained_path
    info = dict(
        time=datetime.datetime.now().isoformat(timespec="seconds"),
        git_commit=_git("rev-parse", "HEAD"),
        git_branch=_git("rev-parse", "--abbrev-ref", "HEAD"),
        git_dirty=bool(_git("status", "--porcelain")),
        argv=sys.argv,
        seed=config.seed,
        pretrained_path=ckpt,
        pretrained_size_bytes=os.path.getsize(ckpt) if ckpt and os.path.isfile(ckpt) else None,
        train_file=config.train_file,
        test_types=config.test_types,
        host=socket.gethostname(),
        slurm_job_id=os.environ.get("SLURM_JOB_ID"),
        world_size=get_world_size(),
        gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        torch=torch.__version__,
        python=sys.version.split()[0],
        **extra,
    )
    for pkg in ("torchvision", "decord", "numpy"):
        try:
            info[pkg] = __import__(pkg).__version__
        except Exception:
            info[pkg] = None
    with open(join(config.output_dir, "run_info.json"), "w") as f:
        json.dump(info, f, indent=2, default=str)


# --------------------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------------------
def run_evaluation(model_without_ddp, test_name2loaders, device, config):
    """Retrieval metrics of the configured test sets (computed on rank 0, broadcast to all ranks)."""
    eval_res = {}
    for test_name, test_loader in test_name2loaders.items():
        if test_name not in config.test_types:
            logger.info(f"Skip eval {test_name} split. All test_types {config.test_types}")
            continue
        t0 = time.time()
        eval_res.update(validate(model_without_ddp, test_loader, device, config, prefix=test_name))
        logger.info(f"evaluation of {test_name} ({len(test_loader.dataset)} videos) took {time.time() - t0:.0f}s")
    assert eval_res, f"no test set evaluated: test_types={config.test_types}, available={list(test_name2loaders)}"
    return eval_res


def save_checkpoint(config, model_without_ddp, optimizer, scheduler, scaler, epoch, global_step):
    state_dict = model_without_ddp.state_dict()
    for prefix in config.get("no_save_params_prefix", []):
        for key in [k for k in state_dict if k.startswith(prefix)]:
            state_dict.pop(key)
    torch.save(
        {"model": state_dict, "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
         "scaler": scaler.state_dict(), "config": config, "epoch": epoch, "global_step": global_step},
        join(config.output_dir, "ckpt_latest.pth"),
    )


def evaluate_only(config):
    """`evaluate True`: no training. Scores `pretrained_path` -- a pretrained checkpoint (zero-shot) or a fine-tuning
    `ckpt_latest.pth` -- on the test set with exactly the evaluation path of the fine-tuning runs (same dataset flags,
    frame count, sampling, text length). Used to separate the frame-count effect from the fine-tuning effect."""
    device = torch.device(config.device)
    config.auto_resume = False                      # never pick up a ckpt_latest.pth from output_dir
    config.scheduler.num_training_steps, config.scheduler.num_warmup_steps = 1, 0  # optimizer is built but unused
    _, test_name2loaders, _ = setup_dataloaders(config, mode=config.mode)
    model, model_without_ddp, _, _, _, _, _ = setup_model(
        config, model_cls=FinetuneViCLIP, pretrain=False, find_unused_parameters=False)
    check_checkpoint_coverage(config.pretrained_path, model_without_ddp)
    logger.info(f"evaluate only: {config.pretrained_path} | {config.num_frames_test} test frames | max_txt_l {config.max_txt_l}")
    eval_res = run_evaluation(model_without_ddp, test_name2loaders, device, config)
    if is_main_process():
        table = pd.DataFrame(eval_res)
        logger.info(f"\n{table.transpose().to_string(max_cols=30)}")
        table.to_json(join(config.output_dir, "eval_res.json"))
        write_run_info(config, dict(mode="evaluate_only"))
    dist.barrier()


def main(config):
    assert config.output_dir, "output_dir is required"
    assert config.pretrained_path, "pretrained_path (the checkpoint to fine-tune) is required"
    if config.get("evaluate", False):
        return evaluate_only(config)
    assert config.criterion.loss_weight.get("vtc_short", 0) > 0, "FT-1a is a global-VTC fine-tune"

    setup_seed(config.seed + get_rank())
    device = torch.device(config.device)
    world_size = get_world_size()

    # Table 10 fixes the GLOBAL batch (256); split it over the GPUs of this node
    per_gpu_batch = resolve_batch(config, world_size)
    config.inputs.batch_size["video"] = per_gpu_batch
    config.inputs.batch_size["image"] = per_gpu_batch
    logger.info(f"batch: {per_gpu_batch}/GPU x {world_size} GPUs = {per_gpu_batch * world_size} (global)")

    logger.info(f"train_file: {config.train_file}")
    preflight_check_videos(config.train_file, min_found=config.get("min_train_video_found", 0.98))

    train_loaders, test_name2loaders, train_media_types = setup_dataloaders(config, mode=config.mode)
    steps_per_epoch = sum(len(d) for d in train_loaders)
    if config.get("max_train_steps", 0):
        steps_per_epoch = min(steps_per_epoch, config.max_train_steps)
    num_epochs = config.scheduler.epochs
    config.scheduler.num_training_steps = steps_per_epoch * num_epochs
    config.scheduler.num_warmup_steps = int(steps_per_epoch * config.scheduler.warmup_epochs)
    cudnn.benchmark = True  # fixed input size
    logger.info(f"{steps_per_epoch} steps/epoch x {num_epochs} epochs = {config.scheduler.num_training_steps} steps "
                f"(warmup {config.scheduler.num_warmup_steps}); lr {config.optimizer.lr}; "
                f"{config.num_frames} train / {config.num_frames_test} test frames; max_txt_l {config.max_txt_l}")

    (model, model_without_ddp, optimizer, scheduler, scaler, start_epoch, global_step) = setup_model(
        config, model_cls=FinetuneViCLIP, pretrain=False, find_unused_parameters=False,
    )
    if start_epoch == 0:
        check_checkpoint_coverage(config.pretrained_path, model_without_ddp)
    else:
        logger.info(f"resumed from {config.output_dir}/ckpt_latest.pth at epoch {start_epoch}")
    n_trainable = sum(p.numel() for p in model_without_ddp.parameters() if p.requires_grad)
    logger.info(f"trainable parameters: {n_trainable / 1e6:.1f}M")

    if is_main_process():
        write_run_info(config, dict(
            per_gpu_batch=per_gpu_batch, global_batch=per_gpu_batch * world_size, steps_per_epoch=steps_per_epoch,
            train_rows=sum(len(d.dataset) for d in train_loaders), trainable_params=n_trainable,
        ))

    logger.info("Start fine-tuning")
    start_time = time.time()
    eval_res = None
    for epoch in range(start_epoch, num_epochs):
        global_step = train(model, train_loaders, optimizer, epoch, global_step, device, scheduler, scaler, config)
        if is_main_process():
            logger.info(f"epoch {epoch}: peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB (rank 0)")
            save_checkpoint(config, model_without_ddp, optimizer, scheduler, scaler, epoch, global_step)

        last = epoch == num_epochs - 1
        eval_freq = config.get("eval_freq", 1)
        if last or (eval_freq > 0 and (epoch + 1) % eval_freq == 0):
            eval_res = run_evaluation(model_without_ddp, test_name2loaders, device, config)
            if is_main_process():
                table = pd.DataFrame(eval_res)
                logger.info(f"Epoch {epoch}\n{table.transpose().to_string(max_cols=30)}")
                table.to_json(join(config.output_dir, f"eval_res_epoch{epoch:02d}.json"))
                table.to_json(join(config.output_dir, "eval_res_latest.json"))
        dist.barrier()

    if is_main_process() and eval_res is not None:
        # checkpoint rule: the last epoch (no selection on the test set)
        with open(join(config.output_dir, "final_results.json"), "w") as f:
            json.dump(dict(epoch=num_epochs - 1, selection_rule="last epoch", results=eval_res), f, indent=2)
    logger.info(f"Training time {datetime.timedelta(seconds=int(time.time() - start_time))}")
    logger.info(f"Checkpoints and logs saved at {config.output_dir}")


if __name__ == "__main__":
    cfg = setup_main()
    local_broadcast_process_authkey()
    main(cfg)
