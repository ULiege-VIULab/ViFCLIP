"""Install check: can every dependency and every repo module be imported?

    python scripts/verify_env.py                 # training / fine-tuning environment
    python scripts/verify_env.py --eval          # UVRB evaluation environment
    python scripts/verify_env.py --require-gpu   # also fail when no CUDA GPU is visible (run it on a GPU node)

Exit status 0 = everything importable (a missing GPU is only a warning unless --require-gpu is given).
"""
import argparse
import importlib
import os
import sys

# third-party packages the code imports (apex / deepspeed are optional and imported lazily)
TRAIN_PACKAGES = [
    "torch", "torchvision", "numpy", "decord", "pyarrow", "pandas", "einops", "ftfy", "regex", "timm", "easydict",
    "yaml", "termcolor", "tqdm", "wandb", "packaging", "open_clip",
]
TRAIN_MODULES = [
    "dataset.paths", "models.viclip", "dataset", "dataset.pyarrow_dataset", "tasks.model_setup", "tasks.pretrain",
    "tasks.finetune", "tasks.validation", "utils.optim", "utils.log", "utils.config",
]
EVAL_PACKAGES = [
    "torch", "torchvision", "numpy", "einops", "ftfy", "regex", "timm", "tqdm", "packaging", "cv2",
    "transformers", "huggingface_hub", "datasets", "mteb",
]
EVAL_MODULES = [
    "evaluation.retrieval.data", "evaluation.model_wrappers.loading", "evaluation.retrieval.evaluate_mteb_task",
]

bad = []


def check(names):
    for name in names:
        try:
            module = importlib.import_module(name)
            print(f"  OK   {name:44s} {getattr(module, '__version__', '')}")
        except Exception as exc:  # noqa: BLE001 - report every failure at once
            bad.append(name)
            print(f"  FAIL {name:44s} {type(exc).__name__}: {exc}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--eval", action="store_true", help="check the evaluation environment instead of the training one")
    parser.add_argument("--require-gpu", action="store_true", help="fail when no CUDA GPU is visible")
    args = parser.parse_args()

    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    os.environ.setdefault("VL_DATA_DIR", ".")  # dataset/paths.py only needs the variable to exist
    packages, modules = (EVAL_PACKAGES, EVAL_MODULES) if args.eval else (TRAIN_PACKAGES, TRAIN_MODULES)

    print(f"== packages ({'evaluation' if args.eval else 'training'} environment) ==")
    check(packages)
    print("== repository modules ==")
    check(modules)

    print("== torch / CUDA ==")
    import torch

    print(f"  torch {torch.__version__} | cuda build {torch.version.cuda}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)} (compute capability {torch.cuda.get_device_capability(0)}), "
              f"{torch.cuda.device_count()} visible")
        x = torch.randn(1024, 1024, device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            y = (x @ x).sum()
        torch.cuda.synchronize()
        print(f"  bf16 matmul on the GPU OK ({y.item():.1f})")
    elif args.require_gpu:
        bad.append("no CUDA GPU visible")
        print("  FAIL no CUDA GPU visible")
    else:
        print("  WARNING no CUDA GPU visible here (fine on a login node; training and evaluation need one)")

    print()
    if bad:
        print(f"FAILED: {bad}")
        sys.exit(1)
    print("ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
