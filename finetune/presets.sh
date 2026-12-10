#!/usr/bin/env bash
# Checkpoint and model flags per preset, sourced by run.sh and eval.sh:  ft_preset longviclip|vifclip  ->  CKPT, MODEL_ARGS
# max_txt_l = 20 + stretch_factor * (77 - 20) is the context of the checkpoint (models/clip/pe_stretch.py).
CKPT_DIR="${CKPT_DIR:-${VL_PRETRAINED_DIR:-.}/checkpoints}"

ft_preset() {
    case "$1" in
        longviclip)
            CKPT="${CKPT_LONGVICLIP:-$CKPT_DIR/longviclip.ckpt}"
            MODEL_ARGS="max_txt_l 134 model.text_encoder.pe_stretch.stretch_factor 2"
            ;;
        vifclip)
            # frame tokens and registers shape the [CLS], so they must be built
            CKPT="${CKPT_VIFCLIP:-$CKPT_DIR/vifclip.ckpt}"
            MODEL_ARGS="max_txt_l 248 model.text_encoder.pe_stretch.stretch_factor 4 \
model.vision_encoder.use_frame_tokens True model.vision_encoder.num_frame_tokens 1 \
model.vision_encoder.frame_token_attention bidirectional model.vision_encoder.num_register_tokens 2 \
model.vision_encoder.stratified_masking True"
            ;;
        *)
            echo "unknown MODEL='$1' (longviclip | vifclip)" >&2
            return 1
            ;;
    esac
    CKPT="${CKPT_OVERRIDE:-$CKPT}"
}
