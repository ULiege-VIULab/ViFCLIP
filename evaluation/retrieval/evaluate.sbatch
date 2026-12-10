#!/usr/bin/env bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-gpu=8
#SBATCH --mem-per-gpu=60G
#SBATCH --time=00:40:00

set -euo pipefail
EVALUATION_ROOT="${EVALUATION_DIR:-}"
if [[ ! -f "$EVALUATION_ROOT/env_mteb.sh" ]]; then
    SUBMIT_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"
    candidate="$SUBMIT_ROOT/evaluation"
    if [[ -f "$candidate/env_mteb.sh" ]]; then
        EVALUATION_ROOT="$candidate"
    fi
fi
if [[ ! -f "$EVALUATION_ROOT/env_mteb.sh" ]]; then
    echo "Cannot locate env_mteb.sh; set EVALUATION_DIR when submitting this job." >&2
    exit 1
fi
EVALUATION_ROOT="$(cd "$EVALUATION_ROOT" && pwd)"
EVALUATION_PACKAGE="$(basename "$EVALUATION_ROOT")"
source "$EVALUATION_ROOT/env_mteb.sh"
exec "${MTEB_PYTHON:-python}" -m "${EVALUATION_PACKAGE}.retrieval.evaluate_mteb_task" --num-workers "${RETRIEVAL_NUM_WORKERS:-${SLURM_CPUS_PER_GPU:-8}}" "$@"
