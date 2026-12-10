#!/usr/bin/env bash
# Fine-tune a pretrained checkpoint on one retrieval benchmark (1 node, 4 GPUs).
#   DATASET=msrvtt|didemo|anet|msvd MODEL=longviclip|vifclip sbatch finetune/run.sh [key value ...]
# `key value ...` override config keys (e.g. optimizer.lr 3e-5 scheduler.epochs 5). CKPT_OVERRIDE=<file> replaces the checkpoint.
# OUT=<dir> sets the output folder (default $VL_EXP_DIR/finetune/<dataset>/<model>-<jobid>); re-submit with the same OUT to resume.
# Outputs: config.json, run_info.json, ckpt_latest.pth, eval_res_epochXX.json, final_results.json (last epoch).
#
#SBATCH --time=16:00:00
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=60G
#SBATCH --job-name=ft
#SBATCH --output=log/%x-%j/%x-%j.out
#SBATCH --error=log/%x-%j/%x-%j.err
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO"
# shellcheck disable=SC1091
source scripts/env.sh
# shellcheck disable=SC1091
source finetune/presets.sh

DATASET="${DATASET:?set DATASET=msrvtt|didemo|anet|msvd}"
MODEL="${MODEL:?set MODEL=longviclip|vifclip}"
CFG="finetune/${DATASET}.py"
[[ -f "$CFG" ]] || { echo "unknown DATASET='$DATASET' (no $CFG)" >&2; exit 2; }
ft_preset "$MODEL"
[[ -f "$CKPT" ]] || { echo "checkpoint not found: $CKPT" >&2; exit 2; }

RUN_NAME="${RUN_NAME:-${MODEL}-${SLURM_JOB_ID:-local}}"
OUT="${OUT:-$VL_EXP_DIR/finetune/$DATASET/$RUN_NAME}"
GPUS_PER_NODE="${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export WANDB_DIR="$OUT"
mkdir -p "$OUT"

echo "=================================================================="
echo " job        : ${SLURM_JOB_ID:-<none>} (${SLURM_JOB_NAME:-ft}) on $(hostname)"
echo " dataset    : $DATASET ($CFG)    model: $MODEL"
echo " checkpoint : $CKPT"
echo " model args : $MODEL_ARGS"
echo " gpus       : $GPUS_PER_NODE   (global batch 256 unless overridden: global_batch_size)"
echo " output_dir : $OUT"
echo " overrides  : $*"
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | sed 's/^/   /'
echo "=================================================================="

# shellcheck disable=SC2086
torchrun --standalone --nnodes=1 --nproc_per_node="$GPUS_PER_NODE" \
    tasks/finetune.py "$CFG" \
    output_dir "$OUT" pretrained_path "$CKPT" \
    $MODEL_ARGS "$@"

echo "=== finished: $(date -Is) ==="
[[ -f "$OUT/final_results.json" ]] && cat "$OUT/final_results.json"
