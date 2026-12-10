"""Extract the OpenAI CLIP weights that initialise the vision and text encoders.

    python preprocess/extract_clip.py --arch ViT-B-16 --out $VL_PRETRAINED_DIR/clip     # or ViT-L-14

Writes `vit_b16.pth` / `vit_l14.pth` (vision tower), `*_text.pth` (text tower) and `*.meta.json` (source checksum, shapes),
the files read by `models/clip/`. Needs `open_clip_torch` and internet access: open_clip downloads the weights.
"""
import argparse
import hashlib
import json
import os
from collections import OrderedDict

import torch


_ARCH_TO_STEM = {"ViT-B-16": "vit_b16", "ViT-L-14": "vit_l14"}


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--arch", required=True, choices=sorted(_ARCH_TO_STEM))
    p.add_argument("--pretrained", default="openai", help="open_clip weights tag")
    p.add_argument("--cache-dir", default=None, help="open_clip download cache")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--stem", default=None, help="output file name stem (default: vit_b16 / vit_l14)")
    args = p.parse_args()

    import open_clip

    stem = args.stem or _ARCH_TO_STEM[args.arch]
    os.makedirs(args.out, exist_ok=True)

    print(f"loading open_clip {args.arch} / {args.pretrained} "
          f"(cache_dir={args.cache_dir}) ...")
    model = open_clip.create_model(
        args.arch, pretrained=args.pretrained, cache_dir=args.cache_dir,
    )
    model.eval()
    sd = model.state_dict()

    logit_scale = sd.get("logit_scale")
    if logit_scale is not None:
        print(f"source logit_scale = {logit_scale.exp().item():.3f} (dropped)")

    vision_sd = OrderedDict(
        (k[len("visual."):], v) for k, v in sd.items() if k.startswith("visual.")
    )
    text_sd = OrderedDict(
        (k, v) for k, v in sd.items()
        if not k.startswith("visual.") and k != "logit_scale"
    )

    assert "conv1.weight" in vision_sd and "positional_embedding" in vision_sd, \
        f"unexpected vision keys: {list(vision_sd)[:8]}"
    assert "token_embedding.weight" in text_sd and "text_projection" in text_sd, \
        f"unexpected text keys: {list(text_sd)[:8]}"

    vision_path = os.path.join(args.out, f"{stem}.pth")
    text_path = os.path.join(args.out, f"{stem}_text.pth")
    torch.save(vision_sd, vision_path)
    torch.save(text_sd, text_path)

    src_pt = None
    if args.cache_dir:
        cand = os.path.join(args.cache_dir, f"{args.arch}.pt")
        if os.path.isfile(cand):
            src_pt = cand

    meta = {
        "arch": args.arch,
        "pretrained": args.pretrained,
        "source_pt": src_pt,
        "source_sha256": _sha256(src_pt) if src_pt else None,
        "vision_keys": len(vision_sd),
        "text_keys": len(text_sd),
        "vision_patch_tokens": int(vision_sd["positional_embedding"].shape[0]) - 1,
        "vision_width": int(vision_sd["conv1.weight"].shape[0]),
        "vision_embed_dim": int(vision_sd["proj"].shape[1]),
        "text_width": int(text_sd["token_embedding.weight"].shape[1]),
        "text_ctx_len": int(text_sd["positional_embedding"].shape[0]),
        "text_vocab": int(text_sd["token_embedding.weight"].shape[0]),
        "text_embed_dim": int(text_sd["text_projection"].shape[1]),
    }
    with open(os.path.join(args.out, f"{stem}.meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"vision: {meta['vision_keys']} tensors, "
          f"{meta['vision_patch_tokens']} patch tokens, "
          f"width {meta['vision_width']} -> {meta['vision_embed_dim']}  -> {vision_path}")
    print(f"text:   {meta['text_keys']} tensors, ctx {meta['text_ctx_len']}, "
          f"vocab {meta['text_vocab']}, "
          f"width {meta['text_width']} -> {meta['text_embed_dim']}  -> {text_path}")
    print(f"meta -> {os.path.join(args.out, f'{stem}.meta.json')}")


if __name__ == "__main__":
    main()
