#!/usr/bin/env bash

#SBATCH --time="6:00:00"
#SBATCH --partition=gpu
#SBATCH --nodes=8
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=60G
#SBATCH --job-name=vit-l-longviclip
#SBATCH --output=log/%x-%j/%x-%j.out
#SBATCH --error=log/%x-%j/%x-%j.err
set -euo pipefail

REPO="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "$REPO"
# shellcheck disable=SC1091
source scripts/env.sh

CFG="pretrain/vit_l/longviclip/config.py"     # the config in this folder
TASK="${TASK:-pretrain}"
RUN_NAME="${RUN_NAME:-${SLURM_JOB_NAME}-${SLURM_JOB_ID}}"

# Global batch: ViT-L/14 does not fit at 256 clips per GPU on 40 GB A100s (out of memory); 128 per GPU peaks at ~25 GB, so
# 8 nodes x 4 GPUs x 128 = 4096, the same global batch as the other launchers. The batch size is set in the config.
OUT="${OUT:-$VL_EXP_DIR/pretrain/vit_l/$RUN_NAME}"
NODES="${SLURM_JOB_NUM_NODES:-1}"
GPUS_PER_NODE="${SLURM_GPUS_ON_NODE:-$(nvidia-smi -L | wc -l)}"
CPUS_PER_TASK=$(( GPUS_PER_NODE * ${SLURM_CPUS_PER_GPU:-8} ))

# multi-node rendezvous: first node in the allocation, deterministic port
MASTER_ADDR="$(scontrol show hostnames "${SLURM_JOB_NODELIST:-}" 2>/dev/null | head -n1)"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT=$(( 20000 + (${SLURM_JOB_ID:-0} % 20000) ))

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# wandb: off by default; enable with `wandb.enable True wandb.entity <entity>` in OVERRIDES. Online logging needs outbound HTTPS from the
# compute nodes and a one-time `wandb login` on a login node (writes ~/.netrc). The local wandb
# run cache is kept with the run, not in a small home quota.
export WANDB_DIR="$OUT"
mkdir -p "$WANDB_DIR"

echo "=================================================================="
echo " job         : ${SLURM_JOB_ID:-<none>}  (${SLURM_JOB_NAME:-vit-l-longviclip})"
echo " repo        : $REPO"
echo " task/config : tasks/${TASK}.py  ${CFG}"
echo " nodes x gpu : ${NODES} x ${GPUS_PER_NODE}  ->  effective batch = batch_size x $(( NODES * GPUS_PER_NODE ))"
echo " master      : ${MASTER_ADDR}:${MASTER_PORT}"
echo " output_dir  : $OUT"
echo " overrides   : ${OVERRIDES:-<none>}"
echo " nvidia-smi  :"; nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader | sed 's/^/   /'
echo "=================================================================="

# one torchrun per node; c10d joins them into a single ${NODES}x${GPUS_PER_NODE} group
# shellcheck disable=SC2086
srun --kill-on-bad-exit=1 --cpu-bind=none \
    --nodes="$NODES" --ntasks="$NODES" --ntasks-per-node=1 \
    --gpus-per-node="$GPUS_PER_NODE" --cpus-per-task="$CPUS_PER_TASK" \
    torchrun \
        --nnodes="$NODES" \
        --nproc_per_node="$GPUS_PER_NODE" \
        --rdzv_backend=c10d \
        --rdzv_endpoint="${MASTER_ADDR}:${MASTER_PORT}" \
        "tasks/${TASK}.py" "$CFG" \
        output_dir "$OUT" \
        ${OVERRIDES:-}

echo "=== finished: $(date -Is) ==="
