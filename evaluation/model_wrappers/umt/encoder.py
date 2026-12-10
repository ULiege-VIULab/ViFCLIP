"""MTEB adapter for the official UMT-L/16 17M checkpoint."""

import os
import re

import numpy as np
import torch
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.model_meta import ModelMeta, ScoringFunction
from mteb.models.modality_collators import FramesCollator
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm.auto import tqdm

from ..clip_video_encoder import collate_rows, prepare_model
from .model import UMTEmbeddings
from .tokenizer import UMTTokenizer

CHECKPOINT_SHA256 = "17d1964db90f3c537c94fcd7a0ac06007b17bb858590ceed897f73557231e2ac"


def clean_text(text):
    """The official dataset's pre_text, without optional word truncation."""
    text = re.sub(r"([,.'!?\"()*#:;~])", "", text.lower())
    text = text.replace("-", " ").replace("/", " ").replace("<person>", "person")
    return re.sub(r"\s{2,}", " ", text).rstrip("\n").strip(" ")


class UMTEncoder(AbsEncoder):
    num_frames = 4
    normalize_embeddings = False  # Preserve native temporal-mean magnitudes for dot-product scoring.

    def __init__(self, model_dir=None, model_name="local/umt-l-17m", device="cuda"):
        if model_dir is None:
            raise ValueError("UMT requires a checkpoint and tokenizer directory")
        model_dir = str(model_dir)
        path = prepare_model(model_dir, os.path.join("multi_modality", "l16_17m.pth"), CHECKPOINT_SHA256)
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        state = state.get("model", state)
        self.device = device
        self.frame_sampling = f"MTEB FramesCollator(num_frames={self.num_frames})"
        self.model = UMTEmbeddings()
        self.checkpoint_info = self.model.load_checkpoint(state)
        del state
        self.model.to(device).eval().requires_grad_(False)
        self.tokenizer = UMTTokenizer.from_pretrained(os.path.join(model_dir, "bert-large-uncased"))
        self.transform = transforms.Compose([
            transforms.Resize((224, 224), interpolation=InterpolationMode.BICUBIC),
            transforms.Lambda(lambda pixels: pixels.float().div(255)),
            transforms.Normalize((.485, .456, .406), (.229, .224, .225)),
        ])
        self.weights_sha256 = self.model_revision = CHECKPOINT_SHA256
        self.mteb_model_meta = ModelMeta(
            loader=None, name=model_name, revision=self.model_revision, release_date="2023-07-19",
            languages=["eng-Latn"], n_parameters=sum(p.numel() for p in self.model.parameters()),
            memory_usage_mb=None, max_tokens=32, embed_dim=768, license="mit", open_weights=True,
            public_training_code="https://github.com/OpenGVLab/unmasked_teacher",
            public_training_data=None, framework=["PyTorch", "Transformers"],
            similarity_fn_name=ScoringFunction.DOT_PRODUCT, use_instructions=False,
            training_datasets=None, modalities=["text", "video"], model_type=["dense"],
        )

    @torch.inference_mode()
    def encode(self, inputs, *, task_metadata, hf_split, hf_subset, prompt_type=None, **kwargs):
        features = inputs.dataset.features
        inputs.collate_fn = FramesCollator(num_frames=self.num_frames) if "video" in features else collate_rows
        embeddings = []
        for batch in tqdm(inputs, desc="Encoding", disable=not kwargs.get("show_progress_bar", True)):
            if "video" in features:
                pixels = torch.stack([self.transform(video) for video in batch["video"]]).to(self.device)
                output = self.model.encode_video(pixels)
            else:
                tokens = self.tokenizer([clean_text(text) for text in batch["text"]],
                                        padding="max_length", truncation=True, max_length=32,
                                        return_tensors="pt").to(self.device)
                output = self.model.encode_text(tokens)
            embeddings.append(output.cpu().numpy())
        return np.concatenate(embeddings)
