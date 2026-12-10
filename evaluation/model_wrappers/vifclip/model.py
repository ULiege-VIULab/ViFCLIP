"""Build the original ViCLIP backbones for the released base and large weights."""

import torch
import torch.nn.functional as F

from .backbones.clip_text import CLIP_TEXT
from .backbones.clip_vision import clip_joint_b16, clip_joint_l14
from .backbones.temporal_attention import InterFrameAttention


class ViFCLIP(torch.nn.Module):
    """Original backbones, without pretrained initialization or training losses."""

    def __init__(self, embed_dim, *, frame_tokens=True):
        super().__init__()
        self.embed_dim = embed_dim
        self.context_length = 248 if frame_tokens else 134
        self.num_frames = 8
        self.image_size = 224
        large = embed_dim == 768
        factory = clip_joint_l14 if large else clip_joint_b16
        self.vision_encoder = factory(
            input_resolution=self.image_size, kernel_size=1,
            num_frames=self.num_frames, use_frame_tokens=frame_tokens, num_frame_tokens=1,
            frame_token_attention="bidirectional", num_register_tokens=2 if frame_tokens else 0,
        )
        self.vision_encoder.frame_tokens_attend_registers = False
        if frame_tokens:
            width = 1024 if large else 768
            self.inter_frame_attention = InterFrameAttention(width, layers=2, heads=width // 64)
        self.text_encoder = CLIP_TEXT(
            embed_dim=embed_dim, context_length=self.context_length, vocab_size=49408,
            transformer_width=embed_dim, transformer_heads=embed_dim // 64,
            transformer_layers=12, checkpoint_num=0,
            pe_stretch={"keep_len": 20},
        )
        self.temp = torch.nn.Parameter(torch.tensor(0.01))

    def encode_text(self, texts):
        tokens = self.text_encoder.tokenize(texts, context_length=self.context_length)
        return self.text_encoder(tokens.to(self.temp.device))

    def encode_vision(self, videos):
        # ViCLIP.encode_vision(..., test=True): no masking at inference.
        return self.vision_encoder(videos.permute(0, 2, 1, 3, 4).contiguous())

    def get_vid_features(self, videos):
        """Feature API expected by MTEB's ViCLIP wrapper."""
        return F.normalize(self.encode_vision(videos).float(), dim=-1)

    def get_retrieval_features(self, videos):
        """Normalized CLS and frame candidates; registers are excluded."""
        cls, frames = self.vision_encoder(
            videos.permute(0, 2, 1, 3, 4).contiguous(), return_frame_tokens=True,
        )
        if hasattr(self, "inter_frame_attention"):
            frames = self.inter_frame_attention(frames)
        frames = frames @ self.vision_encoder.proj
        return torch.cat([
            F.normalize(cls.float(), dim=-1).unsqueeze(1),
            F.normalize(frames.float(), dim=-1),
        ], dim=1)

