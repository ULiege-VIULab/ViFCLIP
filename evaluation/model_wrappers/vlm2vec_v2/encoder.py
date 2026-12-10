"""Retain MTEB's VLM2Vec-V2 prompts, adapter merge and eight-frame default."""

from functools import wraps

from mteb.models.model_implementations.vlm2vec_models import vlm2vec2 as META

from ..registered_encoder import load_registered


def VLM2VecEncoder(model_dir=None, model_name=META.name, device="cuda"):
    encoder = load_registered(META, model_dir, model_name, device)
    # UVRB changes the task name; restore known names for MTEB's prompt lookup.
    aliases = {
        "UVRBMSRVTTT2V": "MSRVTTT2V",
        "UVRBDiDeMoT2V": "DiDeMoT2VRetrieval",
    }
    original = encoder.encode

    @wraps(original)
    def encode(inputs, *, task_metadata, **kwargs):
        if task_metadata.name in aliases:
            task_metadata = task_metadata.model_copy(update={"name": aliases[task_metadata.name]})
        return original(inputs, task_metadata=task_metadata, **kwargs)

    encoder.encode = encode
    return encoder
