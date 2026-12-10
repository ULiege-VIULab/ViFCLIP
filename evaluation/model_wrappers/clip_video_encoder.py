"""Common MTEB input handling for the two local CLIP-style video models."""

import hashlib
import os
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F
from mteb.models import ModelMeta
from mteb.models.abs_encoder import AbsEncoder
from mteb.models.modality_collators import FramesCollator
from tqdm.auto import tqdm


def prepare_model(model_dir, filename, expected_sha256):
    path = Path(os.path.join(model_dir, filename))
    with path.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if digest != expected_sha256:
        raise ValueError(f"Unexpected checkpoint checksum: {path}")
    dependencies = Path(os.path.join(model_dir, "dependencies"))
    if dependencies.is_dir():
        sys.path.insert(0, str(dependencies))
    return path


class ClipVideoEncoder(AbsEncoder):
    num_frames = 8

    def set_metadata(self, name, revision, max_tokens, embed_dim, license):
        self.model_revision = revision
        self.mteb_model_meta = ModelMeta(
            loader=None, name=name, revision=revision, release_date=None, languages=None,
            n_parameters=sum(p.numel() for p in self.model.parameters()),
            memory_usage_mb=None, max_tokens=max_tokens, embed_dim=embed_dim,
            license=license, open_weights=True, public_training_code=None,
            public_training_data=None, framework=["PyTorch"], similarity_fn_name="cosine",
            use_instructions=False, training_datasets=None,
            modalities=["text", "video"], model_type=["dense"],
        )

    @torch.inference_mode()
    def encode(self, inputs, *, task_metadata, hf_split, hf_subset, prompt_type=None, **kwargs):
        features = inputs.dataset.features
        if "video" in features:
            inputs.collate_fn = FramesCollator(num_frames=self.num_frames)
        else:
            inputs.collate_fn = collate_rows
        batches = []
        for batch in tqdm(inputs, desc="Encoding", disable=not kwargs.get("show_progress_bar", True)):
            if "video" in features:
                embeddings = self.encode_video(list(batch["video"]))
            else:
                embeddings = self.encode_text(list(batch["text"]))
            batches.append(F.normalize(embeddings.float(), dim=-1).cpu().numpy())
        return np.vstack(batches)


def collate_rows(rows):
    return {key: [row[key] for row in rows] for key in rows[0]}
