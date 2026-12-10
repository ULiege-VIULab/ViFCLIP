"""Use MTEB 2.26.33's GME encoder and standard image-to-video wrapper."""

from functools import partial

from torch import nn
from mteb.models.model_implementations.gme_v_models import gme_qwen2vl_2b
from mteb.types import OutputDType

from mteb.models import Video2ImagesWrapper

MODEL_NAME = gme_qwen2vl_2b.name
MODEL_REVISION = gme_qwen2vl_2b.revision


def _align_visual_dtype(module, inputs, output, *, token_embedding):
    """MTEB inserts visual outputs into the token-embedding tensor in place."""
    return output.to(dtype=token_embedding.weight.dtype)


class _LegacyQwen2Layout(nn.Module):
    """Expose the Qwen2-VL layout expected by MTEB with Transformers 4.57."""

    def __init__(self, base):
        super().__init__()
        self.model = base.model.language_model
        self.visual = base.visual
        self.config = base.config


class GMEEncoder(Video2ImagesWrapper):
    def __init__(self, model_dir=None, model_name=MODEL_NAME, device="cuda"):
        options = {"model_path": str(model_dir)} if model_dir is not None else {}
        # The registered extra pins Transformers <4.52. The layout adapter below
        # supports our shared 4.57 environment without downgrading other models.
        meta = gme_qwen2vl_2b.model_copy(update={"extra_requirements_groups": []})
        encoder = meta.load_model(
            device=device, dtype="float32",
            attn_implementation="sdpa", **options,
        )
        # MTEB's pooling/forward code expects the pre-4.57 module layout.
        # Keep its forward, prompt handling and processor unchanged.
        base = encoder.model.base
        if hasattr(base.model, "language_model"):
            encoder.model.base = _LegacyQwen2Layout(base)
        base = encoder.model.base
        # Autocast makes visual outputs BF16 while native token embeddings stay
        # FP32. Match their dtypes before MTEB's indexed assignment, preserving
        # BF16 computation inside the vision encoder and FP32 checkpoint weights.
        base.visual.register_forward_hook(partial(
            _align_visual_dtype, token_embedding=base.model.embed_tokens,
        ))
        super().__init__(encoder, num_frames=8)
        # Expose the PyTorch root to the shared native-weights/BF16 policy.
        self.backbone = encoder.model
        self.model_revision = MODEL_REVISION
        self.frame_sampling = "MTEB Video2ImagesWrapper(num_frames=8), mean image embeddings"
        self.mteb_model_meta = self.mteb_model_meta.model_copy(update={
            "name": model_name, "output_dtypes": OutputDType.FLOAT32,
        })
