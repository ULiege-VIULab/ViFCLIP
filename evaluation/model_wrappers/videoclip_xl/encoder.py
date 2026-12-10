"""Standalone MTEB adapter for Alibaba's VideoCLIP-XL checkpoint."""

import hashlib
from pathlib import Path

import numpy as np
import torch
from ..clip_video_encoder import ClipVideoEncoder


MODEL_ID = "alibaba-pai/VideoCLIP-XL"
MODEL_REVISION = "1622f6bb5ae49dabec829091833121f1dfeef24a"
WEIGHTS_FILENAME = "VideoCLIP-XL.bin"
TOKENIZER_FILENAME = "utils/text_encoder/bpe_simple_vocab_16e6.txt.gz"
WEIGHTS_SHA256 = "413b6adfd78dd4c0e602df1b5aaa21f3ff35d8f00993069fd51f0c924e0a0113"
TEXT_CONTEXT_LENGTH = 248
NUM_FRAMES = 8


def _download_asset(filename):
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(
        repo_id=MODEL_ID,
        filename=filename,
        revision=MODEL_REVISION,
    ))


def _resolve_assets(model_dir):
    if model_dir is None:
        checkpoint = _download_asset(WEIGHTS_FILENAME)
        tokenizer_path = _download_asset(TOKENIZER_FILENAME)
    else:
        root = Path(model_dir).expanduser()
        if root.is_file():
            checkpoint = root
            asset_root = root.parent
        else:
            checkpoint = root / WEIGHTS_FILENAME
            asset_root = root
        if not checkpoint.is_file():
            raise FileNotFoundError(f"VideoCLIP-XL checkpoint not found: {checkpoint}")
        tokenizer_path = asset_root / TOKENIZER_FILENAME
        if not tokenizer_path.is_file():
            tokenizer_path = _download_asset(TOKENIZER_FILENAME)

    with checkpoint.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != WEIGHTS_SHA256:
        raise ValueError(f"Unexpected VideoCLIP-XL checkpoint checksum: {checkpoint}")
    return checkpoint, tokenizer_path


class VideoCLIPXLEncoder(ClipVideoEncoder):
    """Encode with the paper wrapper and resolve the public release assets."""

    def __init__(self, model_dir=None, model_name=MODEL_ID, device="cuda", revision=None):
        if model_name != MODEL_ID:
            raise ValueError(f"Use --model {MODEL_ID} with the videoclip_xl adapter")
        if revision and revision != MODEL_REVISION:
            raise ValueError(f"This adapter is pinned to Hugging Face revision {MODEL_REVISION}")

        checkpoint, tokenizer_path = _resolve_assets(model_dir)
        import cv2
        from .upstream.modeling import VideoCLIP_XL
        from .upstream.utils.text_encoder import text_encoder
        from .upstream.utils.text_encoder.simple_tokenizer import SimpleTokenizer

        self.model_name = MODEL_ID
        self.model_revision = MODEL_REVISION
        self.device = torch.device(device)
        self.num_frames = NUM_FRAMES
        self.cv2 = cv2
        self.text_encoder = text_encoder
        self.text_encoder._tokenizer = SimpleTokenizer(str(tokenizer_path))
        self.tokenizer = self.text_encoder._tokenizer

        self.model = VideoCLIP_XL()
        state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.model.load_state_dict(state_dict, strict=True)
        # Activation checkpointing has no purpose for inference.
        self.model.vision_model.vision_encoder.transformer.checkpoint_num = 0
        self.model.to(self.device).eval().requires_grad_(False)

        self.weights_sha256 = WEIGHTS_SHA256
        self.frame_sampling = "MTEB FramesCollator(num_frames=8)"
        self.set_metadata(model_name, MODEL_REVISION, TEXT_CONTEXT_LENGTH, 768, "cc-by-nc-sa-4.0")

    def encode_text(self, texts):
        tokens = self.text_encoder.tokenize(texts, truncate=True).to(self.device)
        return self.model.text_model.encode_text(tokens)

    def encode_video(self, videos):
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        clips = []
        for frames in videos:
            images = [self.cv2.resize(frame, (224, 224)) for frame in frames.permute(0, 2, 3, 1).cpu().numpy()]
            pixels = (np.stack(images).astype(np.float32) / 255 - mean) / std
            clips.append(torch.from_numpy(pixels).permute(0, 3, 1, 2))
        return self.model.vision_model.get_vid_features(torch.stack(clips).to(self.device))
