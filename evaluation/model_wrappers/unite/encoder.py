"""Retain MTEB's UNITE encoder with 32 sampled video frames."""

from mteb.models.model_implementations.unite_models import unite_base_qwen2vl_2b as META

from ..registered_encoder import load_registered


def UniteEncoder(model_dir=None, model_name=META.name, device="cuda"):
    meta = META.model_copy(update={"loader_kwargs": {**META.loader_kwargs, "num_frames": 32}})
    return load_registered(meta, model_dir, model_name, device)
