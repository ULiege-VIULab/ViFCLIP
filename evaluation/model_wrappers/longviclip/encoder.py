"""LongViCLIP checkpoint adapter using the shared ViCLIP retrieval forward."""

from ..vifclip.encoder import ViFCLIPEncoder
from .model import LongViCLIP


MTEB_MODEL_NAME = "LongViCLIP/LongViCLIP"


class LongViCLIPEncoder(ViFCLIPEncoder):
    model_class = LongViCLIP

    def __init__(self, checkpoint=None, device="cuda"):
        if checkpoint is None:
            raise ValueError("LongViCLIP requires the path to its checkpoint")
        super().__init__(checkpoint, MTEB_MODEL_NAME, device)
        self.model_name = MTEB_MODEL_NAME
        self.tokenizer = self.model.text_encoder._tokenizer
