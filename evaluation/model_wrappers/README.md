# Model setup

Select models with `MODELS` in the launcher. For direct evaluation, pass the
model ID with `--model`, the adapter with `--adapter`, and local weights with
`--model-path`. The launcher accepts per-model path overrides using the
uppercase adapter key followed by `_PATH`, with `LONGVICLIP_CKPT` for LongViCLIP.

Paths below are relative to `MODEL_ROOT` unless specified otherwise.

| Adapter | Model ID | Default launcher path | Assets |
| --- | --- | --- | --- |
| None | `OpenGVLab/ViCLIP-L-14-hf` | MTEB cache | Downloaded by MTEB. Select with `MODELS=viclip_l`. |
| `videoclip_xl` | `alibaba-pai/VideoCLIP-XL` | `VideoCLIP-XL` | `VideoCLIP-XL.bin` and tokenizer vocabulary |
| `longviclip` | `LongViCLIP/LongViCLIP` | `$RELEASED_MODELS_DIR/longviclip_large.pth` | LongViCLIP release weights |
| `vifclip` | `ViFCLIP` | `$RELEASED_MODELS_DIR/vifclip_large.pth` | ViFCLIP release weights |
| `languagebind` | `LanguageBind/LanguageBind_Video_Huge_V1.5_FT` | `LanguageBind_Video_Huge_V1.5_FT` | Public checkpoint or local model directory |
| `clip4clip` | `Searchium-ai/clip4clip-webvid150k` | `CLIP4Clip-Searchium-WebVid150k` | Public checkpoint or local model directory |
| `internvideo2` | `OpenGVLab/InternVideo2-Stage2_1B-224p-f4` | `InternVideo2-Stage2_1B-224p-f4` | Directory with gated checkpoint and BERT tokenizer/config in `tokenizer/` required |
| `gve` | `Alibaba-NLP/GVE-3B` | `GVE-3B` | Public checkpoint or local model directory |
| `gme` | `Alibaba-NLP/gme-Qwen2-VL-2B-Instruct` | `GME-2B` | Public checkpoint or local model directory |
| `unite` | `friedrichor/Unite-Base-Qwen2-VL-2B` | `UNITE-2B` | Public checkpoint or local model directory |
| `vlm2vec` | `VLM2Vec/VLM2Vec-V2.0` | `VLM2Vec-V2` | Public checkpoint or local model directory |
| `bge_vl` | `BAAI/BGE-VL-v1.5-mmeb` | `BGE-VL-v1.5-mmeb` | MTEB registry or local directory. Use a separate MTEB environment with `bge_vl/requirements.txt` |
| `umt` | `local/umt-l-17m` | `UMT-L-17M` | Directory with `multi_modality/l16_17m.pth` and `bert-large-uncased/` required |

For public Hub checkpoints, download the model repository into its listed
directory. For example, from the repository root:

```bash
export MODEL_ROOT="${MODEL_ROOT:-$PWD/evaluation/models}"
hf download friedrichor/Unite-Base-Qwen2-VL-2B \
  --revision 850056e7a4b4129768e1c76795eac3c4331de76d \
  --local-dir "$MODEL_ROOT/UNITE-2B"
```

For VideoCLIP-XL, the direct evaluator can download both assets from the pinned
revision. For local weights, put `VideoCLIP-XL.bin` in the model directory
and the vocabulary at `utils/text_encoder/bpe_simple_vocab_16e6.txt.gz`
inside that directory. The adapter fetches the vocabulary if it is absent.
See the [upstream source and license details](videoclip_xl/UPSTREAM.md).

InternVideo2 bundles the T2V components of the [OpenGVLab Stage 2 code](https://github.com/OpenGVLab/InternVideo/tree/3965eef16e2dadd0ea6c8d0cc29c8a3039df52e3/InternVideo2/multi_modality).
The bundled [Apache 2.0 license](internvideo2_stage2_1b/upstream/LICENSE)
covers that upstream source.

LanguageBind also requires the LanguageBind video dependencies, including
`languagebind`, `decord`, `pytorchvideo`, and `peft`. A prepared local
model directory may supply these packages in its `dependencies/` subdirectory.

The launcher selects the BGE-VL environment under `$MODEL_ROOT/BGE-VL-v1.5-mmeb/environment`.
With the base MTEB environment active, create the BGE-VL overlay:

```bash
export BGE_ENV_PREFIX="$MODEL_ROOT/BGE-VL-v1.5-mmeb/environment"
python -m venv --system-site-packages --without-pip "$BGE_ENV_PREFIX"
"$BGE_ENV_PREFIX/bin/python" -m pip install \
  -r evaluation/model_wrappers/bge_vl/requirements.txt
```

## LongViCLIP and ViFCLIP release weights

Each public `.pth` contains `{"model": state_dict}`. Both adapters identify the
base or large architecture from `vision_encoder.proj` and load every parameter
strictly. The release uses eight 224 × 224 frames. LongViCLIP uses a 134-token
text context. ViFCLIP uses 248 tokens, one frame token per frame, two registers,
and two inter-frame attention layers.

To preview the large checkpoints:

```bash
export RELEASED_MODELS_DIR=/path/to/released_models
MODELS="longviclip vifclip" DRY_RUN=1 bash evaluation/run_retrieval.sh
```

To evaluate the base checkpoints, set `LONGVICLIP_CKPT` and `VIFCLIP_PATH` to
`longviclip_base.pth` and `vifclip_base.pth` in that directory. Use separate
`RETRIEVAL_RESULT_ROOT` directories when comparing sizes because the launcher
uses one result filename per method and task.
