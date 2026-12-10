#!/usr/bin/env python3
"""UVRB retrieval with native weights, BF16 autocast, and batch size 32."""

import argparse
from functools import wraps
import importlib
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

if __package__:
    _PACKAGE_ROOT = __package__.rsplit(".retrieval", 1)[0]
else:
    _REPO_ROOT = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(_REPO_ROOT))
    _PACKAGE_ROOT = Path(__file__).resolve().parents[1].name

_data = importlib.import_module(f"{_PACKAGE_ROOT}.retrieval.data")
load_uvrb = _data.load_uvrb
_loading = importlib.import_module(f"{_PACKAGE_ROOT}.model_wrappers.loading")
LOCAL_ADAPTERS, load_model = _loading.LOCAL_ADAPTERS, _loading.load_model

_RELEASE_ROOT = Path(__file__).resolve().parents[1]
UVRB_ROOT = Path(os.environ.get("UVRB_ROOT", _RELEASE_ROOT / "data" / "UVRB"))
RESULT_ROOT = Path(os.environ.get("RETRIEVAL_RESULT_ROOT", _RELEASE_ROOT / "results"))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--task", required=True, choices=_data.UVRB_TASKS)
    parser.add_argument("--adapter", choices=LOCAL_ADAPTERS)
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0,
                        help="MTEB data-loading workers (0 or 1 uses the main process)")
    parser.add_argument("--retrieval-scoring", choices=("cls", "cls_frame_mean"),
                        help="ViFCLIP defaults to cls_frame_mean for native retrieval; otherwise cls")
    parser.add_argument("--uvrb-root", type=Path, default=UVRB_ROOT,
                        help="Directory containing the extracted UVRB dataset folders")
    parser.add_argument("--uvrb-data-dir", type=Path)
    parser.add_argument("--output-dir", type=Path, default=RESULT_ROOT)
    args = parser.parse_args(argv)
    if args.num_workers < 0:
        parser.error("--num-workers must be nonnegative")
    if args.adapter == "vifclip":
        args.model = "ViFCLIP"
    if args.adapter == "longviclip" and args.model_path is None:
        parser.error("LongViCLIP requires --model-path pointing to the supplied checkpoint")
    if args.adapter in {"vifclip", "umt", "internvideo2"} and args.model_path is None:
        parser.error(f"{args.adapter} requires --model-path")
    supports_frame_scoring = args.adapter == "vifclip"
    if args.retrieval_scoring is None:
        args.retrieval_scoring = "cls_frame_mean" if supports_frame_scoring else "cls"
    if args.retrieval_scoring == "cls_frame_mean" and not supports_frame_scoring:
        parser.error("cls_frame_mean requires --adapter vifclip")
    return args


def main(argv=None):
    args = parse_args(argv)
    cache_root = Path(os.environ.get(
        "HF_HOME",
        Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "huggingface",
    )).expanduser()
    os.environ.setdefault("HF_HOME", str(cache_root))
    os.environ.setdefault("MTEB_CACHE", str(cache_root / "mteb"))
    import mteb
    apply_precision = importlib.import_module(
        f"{_PACKAGE_ROOT}.model_wrappers.precision"
    ).apply_precision

    args.uvrb_root = args.uvrb_root.expanduser()
    args.uvrb_data_dir = (args.uvrb_data_dir or args.uvrb_root / args.task).expanduser()
    if args.model_path:
        args.model_path = args.model_path.expanduser().resolve()
    task = mteb.get_tasks(tasks=["MSRVTTT2V"], exclude_beta=False, exclude_superseded=False)[0]
    uvrb = load_uvrb(task, args.uvrb_data_dir, args.task)
    model = load_model(args)
    if args.adapter == "vifclip":
        model.set_retrieval_scoring(args.retrieval_scoring)
    precision = apply_precision(model)
    if args.num_workers > 1:
        from torch.utils.data import DataLoader

        original_encode = model.encode

        @wraps(original_encode)
        def encode(inputs, **kwargs):
            # MTEB's chunked corpus search drops num_proc before constructing this loader.
            if inputs.num_workers == 0 and "video" in inputs.dataset.features:
                inputs = DataLoader(inputs.dataset, batch_size=inputs.batch_size, sampler=inputs.sampler,
                                    collate_fn=inputs.collate_fn, num_workers=args.num_workers,
                                    prefetch_factor=1)
            return original_encode(inputs, **kwargs)

        model.encode = encode
    result = mteb.evaluate(model, tasks=[task], num_proc=args.num_workers or None,
                           encode_kwargs={"batch_size": args.batch_size}, cache=None)

    data = json.loads(result.model_dump_json())
    data.update(
        uvrb_data=uvrb,
        inference_precision=precision.metadata(),
        run_config={
            key: value for key, value in vars(args).items()
            if key not in {"model_path", "uvrb_root", "uvrb_data_dir", "output_dir"}
        },
        weights_sha256=getattr(model, "weights_sha256", None),
        frame_sampling=getattr(model, "frame_sampling", "wrapper default"),
        retrieval_scoring=args.retrieval_scoring,
    )
    if args.adapter == "vifclip":
        data["model_name"] = args.model
        filename = "ViFCLIP.json"
    elif args.adapter == "longviclip":
        filename = "LongViCLIP.json"
    else:
        filename = args.model.replace("/", "_") + ".json"
    output = args.output_dir / task.metadata.name / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", dir=output.parent, delete=False) as handle:
            temporary = Path(handle.name)
            json.dump(data, handle, indent=2, default=str)
            handle.write("\n")
        temporary.replace(output)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(f"Saved {output.name}")


if __name__ == "__main__":
    main()
