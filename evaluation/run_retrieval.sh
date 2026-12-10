#!/usr/bin/env bash
# Submit UVRB text-to-video retrieval evaluations. Preview with DRY_RUN=1.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EVALUATION_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO"

MODEL_ROOT="${MODEL_ROOT:-$EVALUATION_DIR/models}"
RELEASED_MODELS_DIR="${RELEASED_MODELS_DIR:-$MODEL_ROOT}"

all_tasks="CMRB CRB-G CRB-S CRB-T DREAM-E DiDeMo LoVR-TH LoVR-V MSRVTT PEV-K VDC-D VDC-O"
all_models="viclip_l videoclip_xl languagebind clip4clip internvideo2 gve gme unite vlm2vec bge_vl umt longviclip vifclip"
read -ra tasks <<< "${TASKS:-$all_tasks}"
read -ra models <<< "${MODELS:-$all_models}"
for task in "${tasks[@]}"; do
    [[ " $all_tasks " == *" $task "* ]] || { echo "Expected a UVRB text-to-video task, got: $task" >&2; exit 1; }
done
for model in "${models[@]}"; do
    [[ " $all_models " == *" $model "* ]] || { echo "Unknown model: $model" >&2; exit 1; }
done
RETRIEVAL_SCORING="${RETRIEVAL_SCORING:-}"
if [[ -n "$RETRIEVAL_SCORING" && "$RETRIEVAL_SCORING" != cls && "$RETRIEVAL_SCORING" != cls_frame_mean ]]; then
    echo "Expected RETRIEVAL_SCORING=cls or cls_frame_mean." >&2
    exit 1
fi
# Wall limits in minutes. Based on release elapsed times, timeout progress and
# historical completions, including the 32-frame UNITE reruns. Allow 15% or two minutes extra, whichever is larger.
declare -A wall_minutes
{
    read -r -a columns
    while read -r -a row; do
        for ((i=1; i<${#columns[@]}; i++)); do
            wall_minutes["${row[0]},${columns[i]}"]="${row[i]}"
        done
    done
} <<'WALL_TIMES'
Task     viclip_l  videoclip_xl  languagebind  clip4clip  internvideo2  gve  gme  unite  vlm2vec  bge_vl  umt  longviclip  vifclip
CMRB     7         7             8             8          7             9    60   12      35       65      6    7           7
CRB-G    7         7             7             6          6             8    45   11      12       60      6    6           6
CRB-S    7         6             7             7          6             8    45   10      12       60      6    6           6
CRB-T    7         6             6             7          6             8    45   10      12       60      6    6           6
DREAM-E  6         5             7             7          6             10   60   12      30       65      6    7           6
DiDeMo   5         4             4             5          6             7    20   9      6        45      4    4           4
LoVR-TH  25        20            25            30         25            40   360  70     110      360     15   25          25
LoVR-V   6         5             6             6          6             6    25   10      9        40      5    15          5
MSRVTT   4         3             4             4          5             6    11   8      5        35      4    4           4
PEV-K    20        14            25            25         40            65   250  100     50       515     12   20          20
VDC-D    5         4             9             9          6             8    60   12      25       55      6    20          8
VDC-O    5         5             9             9          6             7    60   12      25       55      6    20          8
WALL_TIMES

for model in "${models[@]}"; do
    adapter=()
    case "$model" in
        viclip_l) name=OpenGVLab/ViCLIP-L-14-hf ;;
        languagebind)
            name=LanguageBind/LanguageBind_Video_Huge_V1.5_FT
            adapter=(--adapter languagebind --model-path "${LANGUAGEBIND_PATH:-$MODEL_ROOT/LanguageBind_Video_Huge_V1.5_FT}")
            ;;
        clip4clip)
            name=Searchium-ai/clip4clip-webvid150k
            adapter=(--adapter clip4clip --model-path "${CLIP4CLIP_PATH:-$MODEL_ROOT/CLIP4Clip-Searchium-WebVid150k}")
            ;;
        videoclip_xl)
            name=alibaba-pai/VideoCLIP-XL
            adapter=(--adapter videoclip_xl --model-path "${VIDEOCLIP_XL_PATH:-$MODEL_ROOT/VideoCLIP-XL}")
            ;;
        internvideo2)
            name=OpenGVLab/InternVideo2-Stage2_1B-224p-f4
            adapter=(--adapter internvideo2 --model-path "${INTERNVIDEO2_PATH:-$MODEL_ROOT/InternVideo2-Stage2_1B-224p-f4}")
            ;;
        unite)
            name=friedrichor/Unite-Base-Qwen2-VL-2B
            adapter=(--adapter unite --model-path "${UNITE_PATH:-$MODEL_ROOT/UNITE-2B}")
            ;;
        vlm2vec)
            name=VLM2Vec/VLM2Vec-V2.0
            adapter=(--adapter vlm2vec --model-path "${VLM2VEC_PATH:-$MODEL_ROOT/VLM2Vec-V2}")
            ;;
        bge_vl)
            name=BAAI/BGE-VL-v1.5-mmeb
            adapter=(--adapter bge_vl --model-path "${BGE_VL_PATH:-$MODEL_ROOT/BGE-VL-v1.5-mmeb}")
            ;;
        gme)
            name=Alibaba-NLP/gme-Qwen2-VL-2B-Instruct
            adapter=(--adapter gme --model-path "${GME_PATH:-$MODEL_ROOT/GME-2B}")
            ;;
        gve)
            name=Alibaba-NLP/GVE-3B
            adapter=(--adapter gve --model-path "${GVE_PATH:-$MODEL_ROOT/GVE-3B}")
            ;;
        umt)
            name=local/umt-l-17m
            adapter=(--adapter umt --model-path "${UMT_PATH:-$MODEL_ROOT/UMT-L-17M}")
            ;;
        longviclip)
            name=LongViCLIP/LongViCLIP
            adapter=(--adapter longviclip --model-path "${LONGVICLIP_CKPT:-$RELEASED_MODELS_DIR/longviclip_large.pth}")
            ;;
        vifclip)
            name=ViFCLIP
            adapter=(--adapter vifclip --model-path "${VIFCLIP_PATH:-$RELEASED_MODELS_DIR/vifclip_large.pth}")
            ;;
    esac
    retrieval_scoring=cls
    if [[ "$model" == vifclip ]]; then
        retrieval_scoring="${RETRIEVAL_SCORING:-cls_frame_mean}"
    fi
    run_label=retrieval
    model_export="ALL,EVALUATION_DIR=$EVALUATION_DIR"
    if [[ "$model" == bge_vl ]]; then
        bge_env="${BGE_ENV_PREFIX:-$MODEL_ROOT/BGE-VL-v1.5-mmeb/environment}"
        model_export+=",MTEB_ENV_PREFIX=$bge_env,MTEB_PYTHON=$bge_env/bin/python"
    fi
    batch_size="${BATCH_SIZE:-32}"
    if [[ "$model" == internvideo2 ]]; then
        batch_size="${BATCH_SIZE:-16}"
    elif [[ "$model" == gve || "$model" == gme || "$model" == unite || "$model" == vlm2vec || "$model" == bge_vl ]]; then
        batch_size="${BATCH_SIZE:-1}"
    fi
    for task in "${tasks[@]}"; do
        job_export="$model_export"
        case "$model/$task" in
            longviclip/LoVR-V|longviclip/VDC-D|longviclip/VDC-O)
                # Decode in the main process to avoid sharing full-resolution video batches via /dev/shm.
                job_export+=",RETRIEVAL_NUM_WORKERS=${RETRIEVAL_NUM_WORKERS:-0}"
                ;;
        esac
        command=(sbatch --parsable --chdir="$REPO"
            --export="$job_export"
            --job-name="${run_label}_${model}_${task}"
            --output="logs/evaluation/$run_label/$task/${model}_%j.log"
            --time="${wall_minutes[$task,$model]}"
            "$@" "$EVALUATION_DIR/retrieval/evaluate.sbatch"
            --model "$name" --task "$task" "${adapter[@]}"
            --batch-size "$batch_size" --retrieval-scoring "$retrieval_scoring")
        if [[ "${DRY_RUN:-0}" == 1 ]]; then
            printf '%q ' "${command[@]}"; printf '\n'
        else
            mkdir -p "logs/evaluation/$run_label/$task"
            job_id="$("${command[@]}")"
            echo "$model / $task: submitted Slurm job $job_id"
        fi
    done
done
