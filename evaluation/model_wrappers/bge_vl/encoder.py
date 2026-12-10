"""Retain MTEB's BGE-VL image/text encoder and use its video adapter."""

from mteb.models.model_implementations.bge_vl_models import bge_vl_v1_5_mmeb as META

from ..registered_encoder import load_registered


def BGEVLEncoder(model_dir=None, model_name=META.name, device="cuda"):
    return load_registered(META, model_dir, model_name, device, pool_video_frames=True)
