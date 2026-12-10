"""BF16 encoding with optional weight conversion for MTEB PyTorch encoders."""

from collections import Counter
from functools import wraps

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F


class BF16Policy:
    """Apply BF16 weights/autocast to encoding, preserving the scoring API.

    With weight conversion, norm parameters stay FP32 for CLIP compatibility.
    With convert_weights=False, all native parameter dtypes remain untouched.
    Embeddings returned to MTEB are FP32; encoders can preserve native dot-product magnitudes.
    This changes only the in-memory encoder, never checkpoint files.
    """

    def __init__(self, encoder, device="cuda", *, convert_weights=True):
        self.convert_weights = convert_weights
        self.normalize_embeddings = getattr(encoder, "normalize_embeddings", True)
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("BF16 encoding requires a CUDA device")
        with torch.cuda.device(self.device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise RuntimeError("This CUDA device does not support native BF16")
        if getattr(encoder, "is_loaded_in_4bit", False) or getattr(encoder, "is_loaded_in_8bit", False):
            raise ValueError("Quantized encoders are unsupported by this BF16 encoding policy")
        candidates = ([encoder] if isinstance(encoder, nn.Module) else
                      [value for value in vars(encoder).values() if isinstance(value, nn.Module)])
        seen = set()
        self.roots = []
        for model in candidates:
            if id(model) in seen:
                continue
            self.roots.append(model)
            seen.update(id(module) for module in model.modules())
        if not self.roots:
            raise TypeError("BF16 requires a local PyTorch encoder exposing nn.Module model weights")
        self.initial_parameter_dtypes = {id(p): p.dtype for p in self._parameters()}
        self.forward_outputs = Counter()
        self.handles = []
        self.norm_parameters = set()
        for model in self.roots:
            if getattr(model, "is_quantized", False):
                raise ValueError("Quantized weights are unsupported by this BF16 policy")
            if self.convert_weights:
                model.to(dtype=torch.bfloat16)
            for module in model.modules():
                if (isinstance(module, (nn.LayerNorm, nn.GroupNorm, nn.modules.batchnorm._BatchNorm))
                        or type(module).__name__.endswith("RMSNorm")):
                    if self.convert_weights:
                        module.float()
                    self.norm_parameters.update(id(p) for p in module.parameters())
                if isinstance(module, (nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d)):
                    self.handles.append(module.register_forward_hook(self._record_output))
            model.eval()
        self.encode_calls = 0
        original_encode = encoder.encode

        @wraps(original_encode)
        def encode(*args, **kwargs):
            before = self.forward_outputs["torch.bfloat16"]
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                output = original_encode(*args, **kwargs)
            # The model may use its own inner autocast/disabled-autocast scope.
            if self.forward_outputs["torch.bfloat16"] == before and self._nonempty(output):
                raise RuntimeError("No BF16 Linear/Conv outputs observed during encode; wrapper may override precision")
            self.encode_calls += 1
            return self._normalize(output, normalize=self.normalize_embeddings)

        encoder.encode = encode
        self.encoder = encoder
        self._check_parameters()

    def _record_output(self, module, inputs, output):
        if isinstance(output, torch.Tensor) and output.is_floating_point():
            self.forward_outputs[str(output.dtype)] += 1
            if output.dtype == torch.float16:
                raise RuntimeError("Wrapper ran an FP16 operation inside the BF16 policy")

    @staticmethod
    def _nonempty(output):
        return isinstance(output, (np.ndarray, torch.Tensor)) and output.shape[0] > 0

    @staticmethod
    def _normalize(output, *, normalize=True):
        if isinstance(output, torch.Tensor):
            with torch.autocast("cuda", enabled=False):
                value = output.float()
                if normalize:
                    value = F.normalize(value, dim=-1)
            if not torch.isfinite(value).all():
                raise RuntimeError("BF16 encoder returned non-finite embeddings")
            return value
        if isinstance(output, np.ndarray):
            value = np.asarray(output, dtype=np.float32)
            if normalize:
                value = value / np.maximum(np.linalg.norm(value, axis=-1, keepdims=True), 1e-12)
            if not np.isfinite(value).all():
                raise RuntimeError("BF16 encoder returned non-finite embeddings")
            return value
        raise TypeError(f"Unsupported embedding output {type(output).__name__}; expected a dense tensor or ndarray")

    def _parameters(self):
        seen = set()
        for model in self.roots:
            for parameter in model.parameters():
                if id(parameter) not in seen:
                    seen.add(id(parameter))
                    yield parameter

    def _check_parameters(self):
        for parameter in self._parameters():
            if not self.convert_weights:
                if parameter.dtype != self.initial_parameter_dtypes.get(id(parameter)):
                    raise RuntimeError("Native parameter dtypes changed during autocast-only evaluation")
                continue
            if parameter.is_floating_point() and id(parameter) not in self.norm_parameters:
                if parameter.dtype != torch.bfloat16:
                    raise RuntimeError(f"Non-normalization weights remain {parameter.dtype}, expected BF16")

    def metadata(self):
        self._check_parameters()
        counts = Counter()
        for parameter in self._parameters():
            counts[str(parameter.dtype)] += parameter.numel()
        return {
            "policy": (
                "bf16 weights and CUDA BF16 autocast; FP32 normalization parameters and output embeddings"
                if self.convert_weights else
                "native weights (no dtype conversion) and CUDA BF16 autocast; FP32 output embeddings"
            ),
            "weight_conversion": "bf16 except normalization parameters" if self.convert_weights else "none",
            "parameter_elements_by_dtype": dict(counts),
            "observed_linear_conv_outputs_by_dtype": dict(self.forward_outputs),
            "encode_calls": self.encode_calls,
            "embedding_normalization": "L2 in float32" if self.normalize_embeddings else "encoder-defined; FP32 output without renormalization",
            "scoring": "MTEB cosine similarity outside BF16 autocast" if self.normalize_embeddings else "MTEB encoder-defined similarity outside BF16 autocast",
        }


def apply_precision(encoder, mode="autocast", device="cuda"):
    """Configure the selected policy; native preserves the wrapper's behavior."""
    if mode == "native":
        return None
    if mode not in {"autocast", "bf16"}:
        raise ValueError(f"Unknown precision mode: {mode}")
    return BF16Policy(encoder, device, convert_weights=mode == "bf16")
