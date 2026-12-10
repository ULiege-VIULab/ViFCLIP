"""LongViCLIP release preset for the shared ViCLIP towers."""

from ..vifclip.model import ViFCLIP


class LongViCLIP(ViFCLIP):
    def __init__(self, embed_dim):
        super().__init__(embed_dim, frame_tokens=False)
