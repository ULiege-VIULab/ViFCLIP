#!/usr/bin/env bash
# Evaluation only (no training), 1 GPU: a pretrained or fine-tuned checkpoint on one benchmark.
#   DATASET=msvd MODEL=longviclip [CKPT_OVERRIDE=<run dir>/ckpt_latest.pth] [LABEL=<name>] sbatch finetune/eval.sh [key value ...]
# Output: $VL_EXP_DIR/finetune_eval/<dataset>/<label>-<jobid>/. Evaluate a 12-frame fine-tuned checkpoint at 12 frames.
#
#SBATCH --time=00:30:00
#SBATCH --partition=debug-gpu
#SBATCH --qos=debug-gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=60G
#SBATCH --job-name=ft-eval
#SBATCH --output=log/%x-%j/%x-%j.out
#SBATCH --error=log/%x-%j/%x-%j.err
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO"
# shellcheck disable=SC1091
source scripts/env.sh >/dev/null
# shellcheck disable=SC1091
source finetune/presets.sh

DATASET="${DATASET:?set DATASET=msrvtt|didemo|anet|msvd}"
MODEL="${MODEL:?set MODEL=longviclip|vifclip}"
CFG="finetune/${DATASET}.py"
[[ -f "$CFG" ]] || { echo "unknown DATASET='$DATASET' (no $CFG)" >&2; exit 2; }
ft_preset "$MODEL"
[[ -f "$CKPT" ]] || { echo "checkpoint not found: $CKPT" >&2; exit 2; }
LABEL="${LABEL:-$MODEL}"
OUT="${OUT:-$VL_EXP_DIR/finetune_eval/$DATASET/${LABEL}-${SLURM_JOB_ID:-local}}"
mkdir -p "$OUT"
echo "=== eval only | $DATASET | $MODEL | $CKPT | overrides: $* | out: $OUT"

# shellcheck disable=SC2086
torchrun --standalone --nnodes=1 --nproc_per_node=1 \
    tasks/finetune.py "$CFG" \
    output_dir "$OUT" pretrained_path "$CKPT" evaluate True auto_resume False \
    $MODEL_ARGS "$@"
