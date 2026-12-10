#!/usr/bin/env bash
# Source this to activate the ViFCLIP environment and export the project variables.
#   source scripts/env.sh
#
# Python environment, first match wins:
#   1. the micromamba / conda environment at $VIFCLIP_ENV_PREFIX (default ~/micromamba/envs/vifclip),
#      created by `bash scripts/setup_env.sh`
#   2. a virtual environment at <repo>/.venv (created by setup_env.sh when no conda is installed)
#   3. otherwise the Python already on PATH is used: activate your own environment before sourcing this file.
# It then exports the project variables used by the config system (dataset/paths.py) and the launchers.
# Site-specific values (paths, micromamba location) belong in scripts/env.local.sh (git-ignored),
# which is sourced first; every variable below can also be set in the shell.
_VIFCLIP_REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -f "${_VIFCLIP_REPO}/scripts/env.local.sh" ]]; then
    # shellcheck disable=SC1091
    source "${_VIFCLIP_REPO}/scripts/env.local.sh"
fi

# --- micromamba ---
export VIFCLIP_MAMBA_ROOT="${VIFCLIP_MAMBA_ROOT:-${VICLIP_MAMBA_ROOT:-${HOME}/micromamba}}"
export VIFCLIP_MICROMAMBA_BIN="${VIFCLIP_MICROMAMBA_BIN:-${VICLIP_MICROMAMBA_BIN:-$(command -v micromamba || echo "${HOME}/.local/bin/micromamba")}}"
export VIFCLIP_ENV_PREFIX="${VIFCLIP_ENV_PREFIX:-${VICLIP_ENV_PREFIX:-${VIFCLIP_MAMBA_ROOT}/envs/vifclip}}"


export MAMBA_ROOT_PREFIX="${MAMBA_ROOT_PREFIX:-${VIFCLIP_MAMBA_ROOT}}"

# The CUDA activation hook reads optional variables directly. Initialize them
# so this file also works when sourced by a launcher using `set -u`.
export CFLAGS="${CFLAGS:-}"
export CPPFLAGS="${CPPFLAGS:-}"
export CXXFLAGS="${CXXFLAGS:-}"
export LDFLAGS="${LDFLAGS:-}"
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}"
export NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"

if [[ -d "${VIFCLIP_ENV_PREFIX}" && -x "${VIFCLIP_MICROMAMBA_BIN}" ]]; then
    eval "$("${VIFCLIP_MICROMAMBA_BIN}" shell hook --shell bash)"
    micromamba activate "${VIFCLIP_ENV_PREFIX}"
    _VIFCLIP_LIB_PREFIX="${VIFCLIP_ENV_PREFIX}"
elif [[ -d "${VIFCLIP_ENV_PREFIX}" ]] && command -v conda >/dev/null 2>&1; then
    eval "$(conda shell.bash hook)"
    conda activate "${VIFCLIP_ENV_PREFIX}"
    _VIFCLIP_LIB_PREFIX="${VIFCLIP_ENV_PREFIX}"
elif [[ -f "${_VIFCLIP_REPO}/.venv/bin/activate" ]]; then
    # shellcheck disable=SC1091
    source "${_VIFCLIP_REPO}/.venv/bin/activate"
else
    echo "[env.sh] no environment at ${VIFCLIP_ENV_PREFIX} or ${_VIFCLIP_REPO}/.venv: using the Python on PATH" >&2
    echo "[env.sh] (create one with: bash scripts/setup_env.sh)" >&2
fi

# Prefer the conda env's own C++ runtime libraries for newly launched processes, including torchrun workers.
if [[ -n "${_VIFCLIP_LIB_PREFIX:-}" ]]; then
    export LD_LIBRARY_PATH="${_VIFCLIP_LIB_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

# --- project roots ---
# writable space: checkpoints, built annotations, pretrained weights
# (defaults are inside the repository: ./data, ./runs, ./pretrained; override them in scripts/env.local.sh or the shell)
export VL_DATA_DIR="${VL_DATA_DIR:-${_VIFCLIP_REPO}/data}"
export VL_EXP_DIR="${VL_EXP_DIR:-${_VIFCLIP_REPO}/runs}"
export VL_PRETRAINED_DIR="${VL_PRETRAINED_DIR:-${_VIFCLIP_REPO}/pretrained}"
# built pretraining annotations
export VL_ANNO_DIR="${VL_ANNO_DIR:-${VL_DATA_DIR}/anno_pretrain}"
# training logs (train.log per run); Slurm launchers may provide explicit paths
export VL_LOG_DIR="${VL_LOG_DIR:-${_VIFCLIP_REPO}/log}"
# shared dataset store (InternVid clips and captions, retrieval benchmarks) -- read only
export VL_DATASET_STORE="${VL_DATASET_STORE:-${VL_DATA_DIR}/datasets}"
# evaluation results of the UVRB / MTEB suite
export VL_RESULT_DIR="${VL_RESULT_DIR:-${VL_EXP_DIR}}"

# HuggingFace cache (defaults to ~/.cache/huggingface when unset)
export TOKENIZERS_PARALLELISM=false

# make the repo importable; tolerate `set -u`
export PYTHONPATH="${_VIFCLIP_REPO}${PYTHONPATH:+:${PYTHONPATH}}"

# threading: keep dataloader workers from oversubscribing
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

# host-RAM: cap glibc malloc arenas and force freed pages back to the OS.
# The video dataloader (decord decode across many fork'd workers) otherwise grows
# RSS ~linearly -- with the default 8 arenas/proc x tens of workers, freed heap is
# never trimmed and the job runs out of host memory mid-epoch.
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-0}"

echo "[env.sh] MALLOC_ARENA_MAX=${MALLOC_ARENA_MAX}  MALLOC_TRIM_THRESHOLD_=${MALLOC_TRIM_THRESHOLD_}"
echo "[env.sh] python: $(which python)"
echo "[env.sh] VL_DATA_DIR=${VL_DATA_DIR}"
echo "[env.sh] VL_EXP_DIR=${VL_EXP_DIR}"
echo "[env.sh] VL_PRETRAINED_DIR=${VL_PRETRAINED_DIR}"
echo "[env.sh] VL_ANNO_DIR=${VL_ANNO_DIR}"
echo "[env.sh] VL_LOG_DIR=${VL_LOG_DIR}"
echo "[env.sh] VL_DATASET_STORE=${VL_DATASET_STORE}  (read-only)"
echo "[env.sh] VL_RESULT_DIR=${VL_RESULT_DIR}"
