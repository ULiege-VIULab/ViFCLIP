"""Load LongViCLIP and ViFCLIP release weights with strict architecture checks."""

from collections import OrderedDict

import torch


def load_release_model(path, model_class):
    # Original LUMI containers include an EasyDict. Its contents are unused.
    with torch.serialization.safe_globals([(OrderedDict, "easydict.EasyDict")]):
        checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    state = checkpoint.get("model", checkpoint)
    projection_shape = tuple(state["vision_encoder.proj"].shape)
    if projection_shape not in {(768, 512), (1024, 768)}:
        raise ValueError(f"Unsupported ViCLIP vision projection shape: {projection_shape}")
    model = model_class(embed_dim=projection_shape[1])
    model.load_state_dict(state, strict=True)
    return model
