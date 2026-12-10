"""MTEB adapter for the BERT-based InternVideo2 Stage 2 1B model."""

import os
from pathlib import Path

import numpy as np
import torch
from torch import nn
from transformers import BertTokenizer

from ..clip_video_encoder import ClipVideoEncoder, prepare_model
from .upstream.pos_embed import interpolate_pos_embed_internvideo2_new
from .upstream.vision import pretrain_internvideo2_1b_patch14_224
from .upstream.xbert import BertConfig, BertModel


MODEL_REVISION = "4362e1f88a992e7edbfd7696f7f78b7f79426dfd"
WEIGHTS_SHA256 = "df8cdbe9c3c9f65fbba777afc9ee6fbf58e6d68c4aec2827cac8e2a98d0a8446"
WEIGHTS_NAME = "InternVideo2-stage2_1b-224p-f4.pt"


class Config(dict):
    __getattr__ = dict.__getitem__


class InternVideo2Tokenizer(BertTokenizer):
    """Match InternVideo2's BERT tokenizer for single-caption inputs."""

    def build_inputs_with_special_tokens(self, token_ids_0, token_ids_1=None):
        if token_ids_1 is None:
            return [self.cls_token_id] + token_ids_0
        return super().build_inputs_with_special_tokens(token_ids_0, token_ids_1)

    def create_token_type_ids_from_sequences(self, token_ids_0, token_ids_1=None):
        if token_ids_1 is None:
            return [0] * (1 + len(token_ids_0))
        return super().create_token_type_ids_from_sequences(token_ids_0, token_ids_1)

    def get_special_tokens_mask(self, token_ids_0, token_ids_1=None, already_has_special_tokens=False):
        if token_ids_1 is None and not already_has_special_tokens:
            return [1] + [0] * len(token_ids_0)
        return super().get_special_tokens_mask(token_ids_0, token_ids_1, already_has_special_tokens)


class Stage2Model(nn.Module):
    def __init__(self, model_dir, num_frames):
        super().__init__()
        vision = Config(
            clip_embed_dim=768, num_frames=num_frames, tubelet_size=1,
            sep_image_video_pos_embed=True, use_checkpoint=False, checkpoint_num=0,
            use_flash_attn=False, use_fused_rmsnorm=False, use_fused_mlp=False,
        )
        self.vision_encoder = pretrain_internvideo2_1b_patch14_224(Config(vision_encoder=vision))
        bert_config = BertConfig.from_json_file(os.path.join(model_dir, "tokenizer", "config.json"))
        bert_config.encoder_width = 1408
        bert_config.fusion_layer = 19
        bert_config.cross_module = "ca"
        bert_config.gradient_checkpointing = False
        bert_config.num_hidden_layers = bert_config.fusion_layer
        # Preserve the checkpoint's text_encoder.bert prefix.
        self.text_encoder = nn.Module()
        self.text_encoder.bert = BertModel(bert_config, add_pooling_layer=False)
        self.vision_proj = nn.Linear(768, 512)
        self.text_proj = nn.Linear(1024, 512)


def is_required_key(key):
    """Only require parameters used for independent text/image/video embeddings."""
    if key.startswith(("vision_proj.", "text_proj.")):
        return True
    if key.startswith("vision_encoder."):
        return not key.startswith((
            "vision_encoder.clip_decoder.", "vision_encoder.final_clip_decoder.",
            "vision_encoder.clip_pos_embed", "vision_encoder.clip_img_pos_embed",
        ))
    if key.startswith("text_encoder.bert.embeddings."):
        return not key.endswith("position_ids")
    prefix = "text_encoder.bert.encoder.layer."
    return key.startswith(prefix) and int(key[len(prefix):].split(".", 1)[0]) < 19


class InternVideo2Encoder(ClipVideoEncoder):
    def __init__(self, model_dir, model_name, device="cuda", revision=None):
        if revision and revision != MODEL_REVISION:
            raise ValueError(f"The official checkpoint uses revision {MODEL_REVISION}")
        checkpoint_path = Path(os.path.join(model_dir, WEIGHTS_NAME))
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Missing {checkpoint_path}. Request access at "
                "https://huggingface.co/OpenGVLab/InternVideo2-Stage2_1B-224p-f4"
            )
        prepare_model(model_dir, WEIGHTS_NAME, WEIGHTS_SHA256)
        import cv2

        self.cv2, self.device = cv2, device
        self.tokenizer = InternVideo2Tokenizer.from_pretrained(os.path.join(model_dir, "tokenizer"), local_files_only=True)
        self.model = Stage2Model(model_dir, self.num_frames)
        with torch.serialization.safe_globals([set]):
            checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state = checkpoint.get("model", checkpoint.get("module", checkpoint))
        if state and all(key.startswith("module.") for key in state):
            state = {key.removeprefix("module."): value for key, value in state.items()}
        interpolate_pos_embed_internvideo2_new(state, self.model.vision_encoder, orig_t_size=4)
        missing, _ = self.model.load_state_dict(state, strict=False)
        required_missing = [key for key in missing if is_required_key(key)]
        if required_missing:
            raise RuntimeError(f"Checkpoint is missing embedding parameters: {required_missing}")
        self.model.to(device).eval()
        self.weights_sha256 = WEIGHTS_SHA256
        self.set_metadata(model_name, MODEL_REVISION, 40, 512, "apache-2.0")

    def encode_text(self, texts):
        tokens = self.tokenizer(texts, padding="max_length", truncation=True, max_length=40, return_tensors="pt")
        tokens = tokens.to(self.device)
        output = self.model.text_encoder.bert(
            tokens.input_ids, attention_mask=tokens.attention_mask, return_dict=True, mode="text",
        )
        return self.model.text_proj(output.last_hidden_state[:, 0])

    def encode_video(self, videos):
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        clips = []
        for frames in videos:
            images = [self.cv2.resize(frame, (224, 224)) for frame in frames.permute(0, 2, 3, 1).cpu().numpy()]
            pixels = (np.stack(images).astype(np.float32) / 255 - mean) / std
            clips.append(torch.from_numpy(pixels).permute(0, 3, 1, 2))
        video = torch.stack(clips).to(self.device).permute(0, 2, 1, 3, 4)
        use_image = video.shape[2] == 1
        features = self.model.vision_encoder(video, use_image=use_image)
        return self.model.vision_proj(self.model.vision_encoder.clip_projector(features))
