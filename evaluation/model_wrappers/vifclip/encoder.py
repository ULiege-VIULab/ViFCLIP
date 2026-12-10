"""MTEB video/text adapter for ViFCLIP release weights."""

import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
from mteb.models import ModelMeta
from mteb.models.model_meta import ScoringFunction
from mteb.models.model_implementations.viclip_models import ViCLIPWrapper
from torchvision import transforms
from torchvision.transforms import InterpolationMode
from tqdm.auto import tqdm

from ..release_checkpoint import load_release_model
from .model import ViFCLIP


class ViFCLIPEncoder(ViCLIPWrapper):
    model_class = ViFCLIP
    RETRIEVAL_SCORING = ("cls", "cls_frame_mean")

    def __init__(self, checkpoint, model_name="ViFCLIP", device="cuda"):
        self.checkpoint = Path(checkpoint).expanduser().resolve(strict=True)
        self.device = torch.device(device)
        with self.checkpoint.open("rb") as file:
            self.weights_sha256 = hashlib.file_digest(file, "sha256").hexdigest()
        self.model_revision = self.weights_sha256
        self.model = load_release_model(self.checkpoint, self.model_class)
        self.model.to(self.device).eval().requires_grad_(False)
        self.num_frames = self.model.num_frames
        # Identical order and uint8 resize to dataset/__init__.py test_transform.
        self.transform = transforms.Compose([
            transforms.Resize((self.model.image_size, self.model.image_size),
                              interpolation=InterpolationMode.BICUBIC),
            transforms.Lambda(lambda x: x.float().div(255.0)),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        # MTEB requires an organization/model identifier during evaluation.
        mteb_name = f"local/{model_name}" if model_name == "ViFCLIP" else model_name
        self.mteb_model_meta = ModelMeta(
            loader=None, name=mteb_name, revision=self.model_revision,
            release_date=None, languages=None,
            n_parameters=sum(p.numel() for p in self.model.parameters()),
            memory_usage_mb=None, max_tokens=self.model.context_length,
            embed_dim=self.model.embed_dim, license=None,
            open_weights=False, public_training_code=None, public_training_data=None,
            framework=["PyTorch"], similarity_fn_name="cosine", use_instructions=False,
            training_datasets=None, modalities=["text", "video"], model_type=["dense"],
        )

    def _preprocess_frames(self, frames):
        return self.transform(frames)

    def set_retrieval_scoring(self, scoring):
        if scoring not in self.RETRIEVAL_SCORING:
            raise ValueError(f"Unknown retrieval scoring: {scoring}")
        if scoring != "cls" and not self.model.vision_encoder.use_frame_tokens:
            raise ValueError("Frame retrieval requires trained frame tokens")
        self.retrieval_scoring = scoring
        # Packed video vectors contain separately normalized CLS/frame vectors.
        # The precision policy must not normalize the concatenation again.
        self.normalize_embeddings = scoring == "cls"
        self.mteb_model_meta.similarity_fn_name = ScoringFunction.COSINE if scoring == "cls" else None

    @torch.inference_mode()
    def get_video_embeddings(self, videos, show_progress_bar=True, **kwargs):
        if getattr(self, "retrieval_scoring", "cls") == "cls":
            return super().get_video_embeddings(videos, show_progress_bar=show_progress_bar, **kwargs)
        batches = []
        for batch in tqdm(videos, desc="Video Encoding", disable=not show_progress_bar):
            frames = torch.stack([self._preprocess_frames(v) for v in batch["video"]]).to(self.device)
            # Dense packing keeps MTEB's normal batching/chunking/search path.
            features = self.model.get_retrieval_features(frames)
            batches.append(features.flatten(1).cpu())
        return torch.cat(batches)

    def similarity(self, embeddings1, embeddings2):
        scoring = getattr(self, "retrieval_scoring", "cls")
        if scoring == "cls":
            return super().similarity(embeddings1, embeddings2)
        queries = torch.as_tensor(embeddings1).float()
        packed = torch.as_tensor(embeddings2).float().to(queries.device)
        dim = self.model.embed_dim
        count = self.num_frames * self.model.vision_encoder.num_frame_tokens
        if queries.ndim != 2 or queries.shape[1] != dim or packed.ndim != 2 or packed.shape[1] != (count + 1) * dim:
            raise ValueError("Frame scoring expects single-vector queries and packed video candidates")
        vectors = packed.reshape(len(packed), count + 1, dim)
        cls = queries @ vectors[:, 0].T
        # Compute the maximum without allocating [queries, videos, frames].
        frames = torch.full_like(cls, -float("inf"))
        for token in vectors[:, 1:].unbind(1):
            frames = torch.maximum(frames, queries @ token.T)
        return (cls + frames) / 2

    @torch.inference_mode()
    def get_text_embeddings(self, texts, show_progress_bar=True, **kwargs):
        batches = []
        for batch in tqdm(texts, desc="Text Encoding", disable=not show_progress_bar):
            features = self.model.encode_text(batch["text"])
            batches.append(F.normalize(features.float(), dim=-1).cpu())
        return torch.cat(batches)
