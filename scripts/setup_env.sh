#!/usr/bin/env bash
# One-time environment setup (needs internet).
#
#   bash scripts/setup_env.sh [train|eval]        # default: train
#
#   train : pretraining + fine-tuning  <- environment.yml (+ requirements.txt)                   -> envs/vifclip
#   eval  : UVRB retrieval evaluation  <- evaluation/environment_mteb.yml + requirements_mteb.txt -> envs/mteb
#
# Uses micromamba, mamba or conda (first found on PATH, or $VIFCLIP_MICROMAMBA_BIN). With none of them it creates a
# virtual environment from the requirements file only: <repo>/.venv (train) or <repo>/.venv-eval (eval); for `eval`
# the video decoder then needs ffmpeg installed on the system (the conda environment ships it).
# Where the environment goes: $VIFCLIP_ENV_PREFIX (train) / $MTEB_ENV_PREFIX (eval), default
# ${VIFCLIP_MAMBA_ROOT:-~/micromamba}/envs/<name>. Site-specific values belong in scripts/env.local.sh.
# Afterwards: `source scripts/env.sh` (train) or `source evaluation/env_mteb.sh` (eval).
set -euo pipefail

MODE="${1:-train}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${REPO_ROOT}/scripts/env.local.sh" ]]; then
  # shellcheck disable=SC1091
  source "${REPO_ROOT}/scripts/env.local.sh"
fi
ROOT="${VIFCLIP_MAMBA_ROOT:-${VICLIP_MAMBA_ROOT:-${HOME}/micromamba}}"

case "${MODE}" in
  train)
    ENV_FILE="${REPO_ROOT}/environment.yml"
    REQ_FILE="${REPO_ROOT}/requirements.txt"
    PREFIX="${VIFCLIP_ENV_PREFIX:-${VICLIP_ENV_PREFIX:-${ROOT}/envs/vifclip}}"
    VENV="${REPO_ROOT}/.venv"
    CHECK_ARGS=() ;;
  eval)
    ENV_FILE="${REPO_ROOT}/evaluation/environment_mteb.yml"
    REQ_FILE="${REPO_ROOT}/evaluation/requirements_mteb.txt"
    PREFIX="${MTEB_ENV_PREFIX:-${ROOT}/envs/mteb}"
    VENV="${REPO_ROOT}/.venv-eval"
    CHECK_ARGS=(--eval) ;;
  *) echo "usage: bash scripts/setup_env.sh [train|eval]" >&2; exit 1 ;;
esac

# --- which tool creates the environment? ---
TOOL=""
MAMBA_BIN="${VIFCLIP_MICROMAMBA_BIN:-${VICLIP_MICROMAMBA_BIN:-}}"
if [[ -x "${MAMBA_BIN}" ]]; then TOOL="${MAMBA_BIN}"
elif command -v mamba >/dev/null 2>&1; then TOOL="$(command -v mamba)"
elif command -v micromamba >/dev/null 2>&1; then TOOL="$(command -v micromamba)"
elif command -v conda >/dev/null 2>&1; then TOOL="$(command -v conda)"
fi

cd "${REPO_ROOT}"
if [[ -n "${TOOL}" ]]; then
  export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-${ROOT}}"
  case "$(basename "${TOOL}")" in
    micromamba) CREATE=("${TOOL}" create -y -p "${PREFIX}" -f "${ENV_FILE}") ;;
    mamba|conda) CREATE=("${TOOL}" env create -p "${PREFIX}" -f "${ENV_FILE}") ;;
    *) CREATE=("${TOOL}" env create -p "${PREFIX}" -f "${ENV_FILE}") ;;
  esac
  echo "[setup_env] ${MODE}: $(basename "${TOOL}") -> ${PREFIX}  (from $(basename "${ENV_FILE}"))"
  if [[ -d "${PREFIX}" ]]; then
    echo "[setup_env] ${PREFIX} already exists: remove it first to rebuild it" >&2; exit 1
  fi
  "${CREATE[@]}"
  if [[ "${MODE}" == "eval" ]]; then   # the evaluation yml holds only the native libraries; the pip packages come separately
    "${PREFIX}/bin/python" -m pip install -r "${REQ_FILE}"
  fi
  PYTHON="${PREFIX}/bin/python"
else
  echo "[setup_env] ${MODE}: no conda / mamba / micromamba found -> virtual environment ${VENV} (from $(basename "${REQ_FILE}"))"
  python3 -m venv "${VENV}"
  "${VENV}/bin/python" -m pip install --upgrade pip
  "${VENV}/bin/python" -m pip install -r "${REQ_FILE}"
  PYTHON="${VENV}/bin/python"
fi

# log/ must exist before Slurm starts: a missing --output directory fails the job.
mkdir -p "${REPO_ROOT}/log"

echo "[setup_env] install check:"
PYTHONPATH="${REPO_ROOT}" "${PYTHON}" "${REPO_ROOT}/scripts/verify_env.py" ${CHECK_ARGS[@]+"${CHECK_ARGS[@]}"}
if [[ "${MODE}" == "train" ]]; then
  echo "[setup_env] done. Activate with:  source scripts/env.sh"
else
  echo "[setup_env] done. Activate with:  source evaluation/env_mteb.sh   (set MTEB_ENV_PREFIX=${PREFIX} if it is not found)"
fi
