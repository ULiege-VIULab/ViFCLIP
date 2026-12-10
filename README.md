# ViFCLIP: Video-text Representation Learning with Fine-grained Video-text Alignment

Official repository of the paper [ViFCLIP](https://arxiv.org/abs/2611.37688) (Farach, Vandeghen, Thoker, Ghanem, Cioppa).

ViFCLIP aligns frame tokens with subcaptions sampled from detailed captions. This repository provides:

- **Pretraining** of ViFCLIP and LongViCLIP (ViT-B/16 and ViT-L/14).
- **A common evaluation protocol** for zero-shot text-to-video retrieval, for fair comparison with prior methods: one fixed
  split per benchmark, one retrieval procedure for all tasks, and open-weight checkpoints with documented inference
  settings for every model. See [`evaluation/EVAL.md`](evaluation/EVAL.md).

Checkpoints on Hugging Face:

| Model | Base (ViT-B/16) | Large (ViT-L/14) |
|---|---|---|
| LongViCLIP | [longviclip_base](https://huggingface.co/viulab/LongViCLIP) | [longviclip_large](https://huggingface.co/viulab/LongViCLIP) |
| ViFCLIP | [vifclip_base](https://huggingface.co/viulab/ViFCLIP) | [vifclip_large](https://huggingface.co/viulab/ViFCLIP) |

```text
.
|-- pretrain/       # vit_{b,l}/{vifclip,longviclip}/{config.py, run.sh}
|-- evaluation/     # UVRB retrieval evaluation (own environment)
|-- models/  dataset/  tasks/  utils/   # code
|-- preprocess/     # CLIP weight extraction, annotation building
`-- scripts/        # environment setup
```

## 1. Environment

See [`INSTALL.md`](INSTALL.md) for the details.

```bash
bash scripts/setup_env.sh
source scripts/env.sh
python scripts/verify_env.py
python preprocess/extract_clip.py --arch ViT-B-16 --pretrained openai --out $VL_PRETRAINED_DIR/clip
python preprocess/extract_clip.py --arch ViT-L-14 --pretrained openai --out $VL_PRETRAINED_DIR/clip   # ViT-L only
```

## 2. Data

Pretraining uses InternVid-10M-FLT with the MVC captions. Download and build instructions are in [`DATA.md`](DATA.md).

```bash
export VL_DATASET_STORE=/path/to/datasets
```

## 3. Pretrain

Each recipe is a folder with its `config.py` and a Slurm launcher `run.sh`. All recipes use a **global batch size of 4096**
(number of GPUs x `batch_size` per GPU). Adapt the number of GPUs in the launcher to your hardware and set `batch_size` so
that the product stays 4096.

```bash
sbatch pretrain/vit_b/vifclip/run.sh
```

## 4. Evaluate

UVRB text-to-video retrieval (12 benchmarks) runs in a separate environment; data and weights are described in
[`evaluation/EVAL.md`](evaluation/EVAL.md).

```bash
bash scripts/setup_env.sh eval
source evaluation/env_mteb.sh

python -m evaluation.retrieval.evaluate_mteb_task \
  --model ViFCLIP --adapter vifclip --model-path /path/to/ckpt_latest.pth \
  --task MSRVTT --uvrb-root "$UVRB_ROOT" --batch-size 32
```

## Citation

```bibtex
@misc{Farach2026ViFCLIP,
      title={ViFCLIP: Video-text Representation Learning with Fine-grained Video-text Alignment},
      author={Hamza Farach and Renaud Vandeghen and Fida Mohammad Thoker and Bernard Ghanem and Anthony Cioppa},
      year={2026},
      eprint={2611.37688},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2611.37688},
}
```

## License

This code is released under the [MIT License](LICENSE).

## Acknowledgements

This implementation builds on [ViCLIP / InternVideo](https://github.com/OpenGVLab/InternVideo),
[VINDLU](https://github.com/klauscc/VindLU), [UMT](https://github.com/OpenGVLab/unmasked_teacher) and
[CLIP](https://github.com/openai/CLIP). We thank the authors and contributors of these projects.
