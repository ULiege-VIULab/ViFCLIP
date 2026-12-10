# Video retrieval evaluation

Reproduce the paper’s text-to-video retrieval evaluation on 12 benchmarks from
the [Universal Video Retrieval Benchmark (UVRB)](https://huggingface.co/datasets/Alibaba-NLP/UVRB).
The [model setup guide](model_wrappers/README.md) lists the weights and local
directories for all 13 methods.

## 1. Prepare the environment

The environment files provide the Python and native-library dependencies (shortcut: `bash scripts/setup_env.sh eval`):

```bash
micromamba create -f evaluation/environment_mteb.yml
eval "$(micromamba shell hook --shell bash)"
micromamba activate mteb
python -m pip install -r evaluation/requirements_mteb.txt
source evaluation/env_mteb.sh
```

If using Conda, create and activate the environment from the same YAML file,
then install `requirements_mteb.txt`. `source evaluation/env_mteb.sh` activates the
environment created by `bash scripts/setup_env.sh eval`, or an already active Conda or
virtual environment. Set `MTEB_ENV_PREFIX` to select a specific prefix. Hugging Face
files are cached under `HF_HOME` (default `~/.cache/huggingface`) and MTEB results
cache under `$HF_HOME/mteb`; set these variables before sourcing the script if you
want a different cache location.

Evaluation uses CUDA and requires a GPU. The supplied environment uses
PyTorch with CUDA 13.2, and the evaluator applies BF16 autocast by default.


## 2. Download UVRB videos and annotations

From the repository root, select MSRVTT or the full T2V suite. Each task
directory must contain `videos/` and the three annotation files under
`jsonl/`. The download uses the [pinned UVRB revision](https://huggingface.co/datasets/Alibaba-NLP/UVRB/tree/2b5ec7627ad4b9a96aecfec958347994d79bc899).
Allow space for the archive parts and extracted videos.

```bash
export UVRB_ROOT="$PWD/evaluation/data/UVRB"
export UVRB_REVISION=2b5ec7627ad4b9a96aecfec958347994d79bc899
export TASKS=MSRVTT
# For the full suite, use:
# export TASKS="CMRB CRB-G CRB-S CRB-T DREAM-E DiDeMo LoVR-TH LoVR-V MSRVTT PEV-K VDC-D VDC-O"

(
  set -euo pipefail
  export LC_ALL=C
  read -r -a tasks <<< "$TASKS"
  for task in "${tasks[@]}"; do
    download_dir="$UVRB_ROOT/.downloads/$task"
    mkdir -p "$download_dir"
    hf download Alibaba-NLP/UVRB \
      --repo-type dataset \
      --revision "$UVRB_REVISION" \
      --include "$task.tar.gz.part*" \
      --local-dir "$download_dir"
    # the archives hold ./UVRB/<task>/...: strip ./UVRB to extract into $UVRB_ROOT/<task>
    cat "$download_dir"/"$task".tar.gz.part* | tar -xzf - -C "$UVRB_ROOT" --strip-components=2
    test -d "$UVRB_ROOT/$task/videos"
    for annotation in queries corpus instances; do
      test -f "$UVRB_ROOT/$task/jsonl/$annotation.jsonl"
    done
  done
)
```

## 3. Run a model on MSRVTT

From the repository root, after activating the environment and downloading the
task, select one of these commands. The default output directory is
`evaluation/results/`; change it with `--output-dir` or
`RETRIEVAL_RESULT_ROOT`.

### ViCLIP-L

MTEB downloads the public model on first use. No local adapter or checkpoint
path is required:

```bash
python -m evaluation.retrieval.evaluate_mteb_task \
  --model OpenGVLab/ViCLIP-L-14-hf \
  --task MSRVTT \
  --uvrb-root "$UVRB_ROOT" \
  --batch-size 32
```

### VideoCLIP-XL

This package downloads the model weights and tokenizer from the pinned
`alibaba-pai/VideoCLIP-XL` Hugging Face revision on first use:

```bash
python -m evaluation.retrieval.evaluate_mteb_task \
  --model alibaba-pai/VideoCLIP-XL \
  --adapter videoclip_xl \
  --task MSRVTT \
  --uvrb-root "$UVRB_ROOT" \
  --batch-size 32
```

The model repository declares CC-BY-NC-SA-4.0; follow its terms when using or
redistributing the weights. See the [VideoCLIP-XL model repository](https://huggingface.co/alibaba-pai/VideoCLIP-XL).

### Download the LongViCLIP and ViFCLIP weights

The released checkpoints are on Hugging Face ([LongViCLIP](https://huggingface.co/viulab/LongViCLIP),
[ViFCLIP](https://huggingface.co/viulab/ViFCLIP)). Put them in `evaluation/models/`, where
the Slurm launcher of section 4 looks for them:

```bash
hf download viulab/LongViCLIP longviclip_base.pth longviclip_large.pth --local-dir evaluation/models
hf download viulab/ViFCLIP vifclip_base.pth vifclip_large.pth --local-dir evaluation/models
```

### LongViCLIP

Pass the supplied checkpoint explicitly. The MTEB name
`LongViCLIP/LongViCLIP` is a metadata identifier required by MTEB; it does not
refer to a remote model repository.

```bash
export LONGVICLIP_CKPT="$PWD/evaluation/models/longviclip_large.pth"
python -m evaluation.retrieval.evaluate_mteb_task \
  --model LongViCLIP/LongViCLIP \
  --adapter longviclip \
  --model-path "$LONGVICLIP_CKPT" \
  --task MSRVTT \
  --uvrb-root "$UVRB_ROOT" \
  --batch-size 32
```

The adapter identifies ViT-B/16 or ViT-L/14 from the vision projection shape
and strictly loads the weights using the corresponding release architecture. It does not package or download a LongViCLIP checkpoint.

### ViFCLIP

Point `VIFCLIP_PATH` to the released weights. Use `vifclip_base.pth` for
ViT-B/16 or `vifclip_large.pth` for ViT-L/14. The same adapter selects the
architecture from the checkpoint.

```bash
export VIFCLIP_PATH="$PWD/evaluation/models/vifclip_large.pth"
python -m evaluation.retrieval.evaluate_mteb_task \
  --model ViFCLIP \
  --adapter vifclip \
  --model-path "$VIFCLIP_PATH" \
  --task MSRVTT \
  --uvrb-root "$UVRB_ROOT" \
  --batch-size 32
```

The default score averages the CLS cosine similarity and the maximum
frame-token cosine similarity with equal weights (`cls_frame_mean`).
The result is saved to `evaluation/results/UVRBMSRVTTT2V/ViFCLIP.json`
by default.

### Run ViFCLIP on the downloaded benchmarks

With `TASKS`, `UVRB_ROOT`, and `VIFCLIP_PATH` set above, run one benchmark
at a time on a GPU:

```bash
(
  set -e
  read -r -a tasks <<< "$TASKS"
  for task in "${tasks[@]}"; do
    python -m evaluation.retrieval.evaluate_mteb_task \
      --model ViFCLIP --adapter vifclip --model-path "$VIFCLIP_PATH" \
      --task "$task" --uvrb-root "$UVRB_ROOT"
  done
)
```

On Slurm, submit one job per benchmark:

```bash
MODELS=vifclip bash evaluation/run_retrieval.sh \
  --account=ACCOUNT_NAME --partition=GPU_PARTITION_NAME
```

Each benchmark writes its own `ViFCLIP.json` under the results directory.

Results are saved as `<output-dir>/<MTEB-task>/<model>.json`.
Use `--batch-size` for direct runs or `BATCH_SIZE` for Slurm submissions
to adjust batch size for your GPU.

## 4. Submit evaluations with Slurm (optional)

With `TASKS` and `MODELS` unset, the launcher submits 156 jobs (12 UVRB text-to-video datasets × 13 methods).
Set `UVRB_ROOT` to the extracted datasets. `MODEL_ROOT` defaults to
`evaluation/models/` and contains the prepared model directories.
`RELEASED_MODELS_DIR` defaults to `MODEL_ROOT` and contains the LongViCLIP
and ViFCLIP weights. Set `LONGVICLIP_CKPT` and `VIFCLIP_PATH` to select
individual weight files. The launcher uses the BGE-VL environment under
`$MODEL_ROOT/BGE-VL-v1.5-mmeb/environment`. Set `BGE_ENV_PREFIX` to use
another Transformers 5 environment. See the [wrapper guide](model_wrappers/README.md)
for model dependencies and path overrides.

```bash
DRY_RUN=1 bash evaluation/run_retrieval.sh
bash evaluation/run_retrieval.sh --account=ACCOUNT_NAME --partition=GPU_PARTITION_NAME
```

With `UVRB_ROOT` and `VIFCLIP_PATH` set as above, submit ViFCLIP on MSRVTT:

```bash
TASKS=MSRVTT MODELS=vifclip bash evaluation/run_retrieval.sh \
  --account=ACCOUNT_NAME --partition=GPU_PARTITION_NAME
```

Use space-separated `TASKS` and `MODELS` to select multiple benchmarks or models.
Batch size and wall time depend on the method and dataset. Override them with
`BATCH_SIZE` and the Slurm `--time` option.

LongViCLIP uses main-process video decoding on LoVR-V, VDC-D, and VDC-O to
avoid exhausting shared memory with full-resolution batches. Set
`RETRIEVAL_NUM_WORKERS` to override the decoder worker count for a submission.

Set `RETRIEVAL_SCORING=cls` in the launcher or pass `--retrieval-scoring cls`
to the evaluator for a CLS-only comparison. Use a separate output directory to
keep both runs, since both write `ViFCLIP.json` and record scoring inside it.

## 5. Gather results

The gatherer reads the saved result JSON files. By default it reports all 12 T2V benchmarks and 13 release methods.
Use `--tasks MSRVTT DiDeMo` to select a subset.

```bash
python -m evaluation.retrieval.gather_results \
  --results-dir "${RETRIEVAL_RESULT_ROOT:-evaluation/results}" \
  --output "${RETRIEVAL_RESULT_ROOT:-evaluation/results}/results_t2v.md"
```

The gatherer prints Markdown by default. Use
`--format html --output results.html` for HTML.
