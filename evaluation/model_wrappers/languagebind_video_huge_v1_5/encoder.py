"""Load the paper's LanguageBind checkpoint through MTEB's video wrapper."""

import hashlib
import os
from pathlib import Path
import sys

from mteb.models import ModelMeta
from mteb.models.model_implementations.language_bind_models import LanguageBindVideoWrapper



MODEL_REVISION = "dd4bbe0203f36ca9818ba54c82b6323052a6c598"
WEIGHTS_SHA256 = "13369050742cc12217fef9e78573d8e4d5ea5a2a11e1859edd7d89e135411c93"


class LanguageBindHugeEncoder(LanguageBindVideoWrapper):
    def __init__(self, model_dir=None, model_name="LanguageBind/LanguageBind_Video_Huge_V1.5_FT", device="cuda", revision=None):
        if revision and revision != MODEL_REVISION:
            raise ValueError(f"The downloaded checkpoint uses revision {MODEL_REVISION}")
        if model_dir is None:
            from huggingface_hub import snapshot_download

            model_dir = snapshot_download("LanguageBind/LanguageBind_Video_Huge_V1.5_FT", revision=MODEL_REVISION)
        with open(os.path.join(model_dir, "pytorch_model.bin"), "rb") as weights:
            weights_sha256 = hashlib.file_digest(weights, "sha256").hexdigest()
        if weights_sha256 != WEIGHTS_SHA256:
            raise ValueError("LanguageBind weights do not match the expected Huge V1.5 checkpoint")

        # Optional dependencies are kept with this model, outside the shared env.
        dependencies = Path(os.path.join(model_dir, "dependencies"))
        if dependencies.is_dir():
            sys.path.insert(0, str(dependencies))

        super().__init__(str(model_dir), device=device, num_frames=8)
        # Newer Transformers CLIPAttention requires an explicit implementation;
        # the LanguageBind configs predate that setting.
        from transformers.models.clip.modeling_clip import CLIPAttention

        for module in self.model.modules():
            if isinstance(module, CLIPAttention) and module.config._attn_implementation is None:
                module.config._attn_implementation = "eager"
        self.model_revision = MODEL_REVISION
        self.weights_sha256 = weights_sha256
        self.mteb_model_meta = ModelMeta(
            loader=None, name=model_name, revision=self.model_revision,
            release_date=None, languages=None,
            n_parameters=sum(p.numel() for p in self.model.parameters()),
            memory_usage_mb=None, max_tokens=77,
            embed_dim=self.model.config.projection_dim, license="mit",
            open_weights=True, public_training_code=None, public_training_data=None,
            framework=["PyTorch"], similarity_fn_name="cosine",
            use_instructions=False, training_datasets=None,
            modalities=["text", "video"], model_type=["dense"],
        )
