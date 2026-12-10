#!/usr/bin/env bash
# Activate the evaluation environment:  source evaluation/env_mteb.sh
# Which environment, first match wins: $MTEB_ENV_PREFIX; an environment that is already active (conda base excepted);
# the one created by `bash scripts/setup_env.sh eval` (<micromamba root>/envs/mteb, or <repo>/.venv-eval without conda);
# otherwise `micromamba activate` / `conda activate` $MTEB_ENV_NAME (default: mteb).
MTEB_ENV_NAME="${MTEB_ENV_NAME:-mteb}"
_MTEB_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ -z "${MTEB_ENV_PREFIX:-}" && -z "${VIRTUAL_ENV:-}" && ( -z "${CONDA_PREFIX:-}" || "${CONDA_DEFAULT_ENV:-}" == "base" ) ]]; then
    _MTEB_SETUP_PREFIX="${VIFCLIP_MAMBA_ROOT:-${VICLIP_MAMBA_ROOT:-${HOME}/micromamba}}/envs/mteb"  # as in scripts/setup_env.sh
    if [[ -d "${_MTEB_SETUP_PREFIX}" ]]; then
        MTEB_ENV_PREFIX="${_MTEB_SETUP_PREFIX}"
    elif [[ -f "${_MTEB_ROOT}/.venv-eval/pyvenv.cfg" ]]; then
        MTEB_ENV_PREFIX="${_MTEB_ROOT}/.venv-eval"
    fi
fi
# The micromamba / conda activation code reads variables that may be unset: allow it for callers using `set -u`.
_MTEB_NOUNSET=0
if [[ $- == *u* ]]; then _MTEB_NOUNSET=1; set +u; fi
if [[ -n "${MTEB_ENV_PREFIX:-}" ]]; then
    if [[ -f "${MTEB_ENV_PREFIX}/pyvenv.cfg" ]]; then
        source "${MTEB_ENV_PREFIX}/bin/activate"
    elif command -v micromamba >/dev/null 2>&1; then
        eval "$(micromamba shell hook --shell bash)"
        micromamba activate "${MTEB_ENV_PREFIX}"
    elif command -v conda >/dev/null 2>&1; then
        _MTEB_CONDA_BASE="$(conda info --base)"
        source "${_MTEB_CONDA_BASE}/etc/profile.d/conda.sh"
        conda activate "${MTEB_ENV_PREFIX}"
    else
        echo "Set MTEB_ENV_PREFIX or activate the MTEB environment before sourcing this file." >&2
        if [[ ${_MTEB_NOUNSET} == 1 ]]; then set -u; fi
        return 1
    fi
elif [[ -z "${CONDA_PREFIX:-}" && -z "${VIRTUAL_ENV:-}" ]]; then
    if command -v micromamba >/dev/null 2>&1; then
        eval "$(micromamba shell hook --shell bash)"
        micromamba activate "${MTEB_ENV_NAME}"
    elif command -v conda >/dev/null 2>&1; then
        _MTEB_CONDA_BASE="$(conda info --base)"
        source "${_MTEB_CONDA_BASE}/etc/profile.d/conda.sh"
        conda activate "${MTEB_ENV_NAME}"
    else
        echo "Activate the MTEB environment, or install conda/micromamba and create it from environment_mteb.yml." >&2
        if [[ ${_MTEB_NOUNSET} == 1 ]]; then set -u; fi
        return 1
    fi
fi
if [[ ${_MTEB_NOUNSET} == 1 ]]; then set -u; fi

# Optional variables read by the environment's CUDA activation hook.
export CFLAGS="${CFLAGS:-}" CPPFLAGS="${CPPFLAGS:-}" CXXFLAGS="${CXXFLAGS:-}"
export LDFLAGS="${LDFLAGS:-}"
export NVCC_PREPEND_FLAGS="${NVCC_PREPEND_FLAGS:-}" NVCC_APPEND_FLAGS="${NVCC_APPEND_FLAGS:-}"
if [[ -n "${VIRTUAL_ENV:-}" ]]; then
    _MTEB_LIB_PREFIX="$("$VIRTUAL_ENV/bin/python" -c 'import sys; print(sys.base_prefix)')"
elif [[ -n "${CONDA_PREFIX:-}" ]]; then
    _MTEB_LIB_PREFIX="${CONDA_PREFIX}"
fi
if [[ -n "${_MTEB_LIB_PREFIX:-}" && -d "${_MTEB_LIB_PREFIX}/lib" ]]; then
    export LD_LIBRARY_PATH="${_MTEB_LIB_PREFIX}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

export PYTHONPATH="${_MTEB_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export HF_HOME="${HF_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/huggingface}"
export MTEB_CACHE="${MTEB_CACHE:-${HF_HOME}/mteb}"
export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export MALLOC_TRIM_THRESHOLD_="${MALLOC_TRIM_THRESHOLD_:-0}"
