# Installation

Requires Linux with an NVIDIA GPU. Run everything from the repository root.

## Installation Steps

1. **Clone the repository**

```bash
git clone https://github.com/ULiege-VIULab/ViFCLIP.git
cd ViFCLIP
```

2. **Create the environment**

```bash
bash scripts/setup_env.sh
```

3. **Activate the environment**

```bash
source scripts/env.sh
```

4. **Check the installation**

```bash
python scripts/verify_env.py
```

## Paths

```bash
export VL_DATASET_STORE=/path/to/datasets      # videos and captions (see DATA.md)
export VL_EXP_DIR=/path/to/runs                # checkpoints and outputs
export VL_PRETRAINED_DIR=/path/to/pretrained   # CLIP weights
```

Put them in `scripts/env.local.sh` to set them automatically.

## CLIP Initialization Weights

Both encoders start from the original [OpenAI CLIP](https://github.com/openai/CLIP) weights (ViT-B/16 and ViT-L/14).
Extract them once into `$VL_PRETRAINED_DIR/clip/` (internet access needed; the weights are downloaded by `open_clip`):

```bash
python preprocess/extract_clip.py --arch ViT-B-16 --pretrained openai --out $VL_PRETRAINED_DIR/clip
python preprocess/extract_clip.py --arch ViT-L-14 --pretrained openai --out $VL_PRETRAINED_DIR/clip   # ViT-L only
```

This creates `vit_b16.pth`, `vit_b16_text.pth`, `vit_l14.pth` and `vit_l14_text.pth`.

## LongViCLIP and ViFCLIP Weights

Choose the Hugging Face repository for the model you want to use:

- [LongViCLIP checkpoints](https://huggingface.co/viulab/LongViCLIP)
- [ViFCLIP checkpoints](https://huggingface.co/viulab/ViFCLIP)

Download them into `evaluation/models/`, where the evaluation looks for them:

```bash
hf download viulab/LongViCLIP longviclip_base.pth longviclip_large.pth --local-dir evaluation/models
hf download viulab/ViFCLIP vifclip_base.pth vifclip_large.pth --local-dir evaluation/models
```

## Evaluation Environment

```bash
bash scripts/setup_env.sh eval
source evaluation/env_mteb.sh
```

See [`evaluation/EVAL.md`](evaluation/EVAL.md) for the data and the commands.
