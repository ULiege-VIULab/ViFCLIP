"""Frozen UMT contrastive branches, without the training/fusion-only modules."""

import os

from torch import nn
import torch.nn.functional as F
from transformers import BertConfig, BertModel

from .upstream.vit import PretrainVisionTransformer


class UMTEmbeddings(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = PretrainVisionTransformer(
            img_size=224, patch_size=16, encoder_embed_dim=1024,
            encoder_depth=24, encoder_num_heads=16, drop_path_rate=.2,
            num_frames=4, tubelet_size=1, clip_decoder_embed_dim=1024,
            clip_output_dim=768, clip_return_layer=0, use_checkpoint=False,
        )
        config = BertConfig.from_json_file(os.path.join(os.path.dirname(__file__), "bert_config.json"))
        # UMT's mode="text" runs layers [0, fusion_layer), not all 24 BERT layers.
        config.num_hidden_layers = config.fusion_layer
        config._attn_implementation = "eager"
        self.text_encoder = BertModel(config, add_pooling_layer=False)
        self.vision_proj = nn.Linear(1024, 768)
        self.text_proj = nn.Linear(1024, 768)

    def load_checkpoint(self, state):
        selected = {}
        used = set()
        for name in self.state_dict():
            source = name.replace("text_encoder.", "text_encoder.bert.", 1) if name.startswith("text_encoder.") else name
            selected[name] = state[source]
            used.add(source)
        self.load_state_dict(selected, strict=True)
        return {"loaded_keys": len(selected), "excluded_keys": sorted(set(state) - used)}

    def encode_text(self, tokens):
        output = self.text_encoder(**tokens, return_dict=True)
        return F.normalize(self.text_proj(output.last_hidden_state[:, 0]).float(), dim=-1)

    def encode_video(self, pixels):
        _, pooled, _ = self.vision_encoder(
            pixels.permute(0, 2, 1, 3, 4), use_image=pixels.shape[1] == 1, keep_temporal=True,
        )
        # q dot mean(normalize(v_t)) equals UMT's mean frame/text cosine score.
        return F.normalize(self.vision_proj(pooled).float(), dim=-1).mean(dim=1)
