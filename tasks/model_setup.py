import copy
import logging
import os
import os.path as osp
from os.path import join


import torch
from torch.utils.data import ConcatDataset, DataLoader

from models.clip.clip_vision import interpolate_pos_embed_vit
from utils.optim import create_optimizer, create_scheduler

logger = logging.getLogger(__name__)


def get_media_types(datasources):
    """get the media types for for all the dataloaders.

    Args:
        datasources (List): List of dataloaders or datasets.

    Returns: List. The media_types.

    """
    if isinstance(datasources[0], DataLoader):
        datasets = [dataloader.dataset for dataloader in datasources]
    else:
        datasets = datasources
    media_types = [
        dataset.datasets[0].media_type
        if isinstance(dataset, ConcatDataset)
        else dataset.media_type
        for dataset in datasets
    ]

    return media_types


def setup_model(config, model_cls, pretrain=False, find_unused_parameters=False):
    """Build the model, optimizer, scheduler and scaler; load `config.pretrained_path` (resume or initialise) when it is a file."""
    logger.info("Creating model")
    config = copy.deepcopy(config)

    model = model_cls(config=config, is_pretrain=pretrain)

    model = model.to(torch.device(config.device))

    model_without_ddp = model

    if config.distributed:
        model = torch.nn.parallel.DistributedDataParallel(
            model,
            device_ids=[config.gpu],
            find_unused_parameters=find_unused_parameters,  # `False` for image-only task
            # opt-in (fine-tuning): gradients are views into DDP's buckets instead of a second copy (-1.7 GiB for 427M
            # params); same values. Absent/False = unchanged (pre-training).
            gradient_as_bucket_view=bool(config.get("ddp_gradient_as_bucket_view", False)),
        )

    optimizer = create_optimizer(config.optimizer, model)
    scaler = torch.cuda.amp.GradScaler(enabled=config.amp_enable)  # never used in the step (bf16); kept in checkpoints
    scheduler = create_scheduler(config.scheduler, optimizer)

    start_epoch = 0
    global_step = 0

    # auto resume the latest checkpoint
    if config.get("auto_resume", False):
        logger.info("Auto resuming")
        model_latest = join(config.output_dir, "ckpt_latest.pth")
        model_best = join(config.output_dir, "ckpt_best.pth")
        large_num = -1
        for p in os.listdir(config.output_dir):
            if 'ckpt' in p:
                num = p.split('_')[1].split('.')[0]
                if str.isnumeric(num):
                    if int(num) > large_num:
                        large_num = int(num)
        if large_num != -1:
            model_latest = join(config.output_dir, f"ckpt_{large_num:02d}.pth")

        if osp.exists(model_latest):
            config.pretrained_path = model_latest
            config.resume = True
        elif osp.exists(model_best):
            config.pretrained_path = model_best
            config.resume = True
        else:
            logger.info(f"Not found checkpoint in {config.output_dir}")

    if config.pretrained_path.strip() and (osp.isfile(config.pretrained_path) or "s3://" in config.pretrained_path):
        logger.info(f"Loading checkpoint from {config.pretrained_path}")

        # These trusted repository checkpoints embed the run config (an
        # easydict.EasyDict). PyTorch 2.6+ defaults to the restricted
        # weights-only unpickler, which rejects that config and breaks resume;
        # explicitly opt into the historical full load for our own artifacts.
        checkpoint = torch.load(
            config.pretrained_path, map_location="cpu", weights_only=False
        )
        state_dict = checkpoint["model"]

        if config.resume:
            optimizer.load_state_dict(checkpoint["optimizer"])
            scheduler.load_state_dict(checkpoint["scheduler"])
            scaler.load_state_dict(checkpoint["scaler"])
            start_epoch = checkpoint["epoch"] + 1
            global_step = checkpoint["global_step"]

        elif config.evaluate or (not pretrain):  # downstream init from pretrained ckpt
            # opt-in: a text context longer than the checkpoint's (e.g. 77 vs 32) keeps the trained positions as they are and
            # leaves the extra ones at the model's init (OpenAI CLIP); the default below stretches all of them by interpolation
            pe_key = "text_encoder.positional_embedding"
            if config.get("text_pe_keep_trained", False) and pe_key in state_dict \
                    and state_dict[pe_key].shape[0] < model_without_ddp.state_dict()[pe_key].shape[0]:
                n_old = state_dict[pe_key].shape[0]
                padded = model_without_ddp.state_dict()[pe_key].cpu().clone()
                padded[:n_old] = state_dict[pe_key]
                state_dict[pe_key] = padded
                logger.info(f"Text positional embedding: {n_old} trained positions + {len(padded) - n_old} kept from the init")

            # interpolate positional embeddings.
            if "vit" in config.model.vision_encoder.name:
                state_dict = interpolate_pos_embed_vit(state_dict, model_without_ddp)
            else:
                raise ValueError(
                    f" vision encoder: {config.model.vision_encoder.name} not implelented"
                )

        msg = model_without_ddp.load_state_dict(state_dict, strict=False)
        logger.info(msg)
        logger.info(f"Loaded checkpoint from {config.pretrained_path}")
    else:
        logger.warning("No pretrained checkpoint provided, training from scratch")

    return (
        model,
        model_without_ddp,
        optimizer,
        scheduler,
        scaler,
        start_epoch,
        global_step,
    )
