import logging
import os

import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


def load_clip_state_dict(path):
    """torch.load of a CLIP init-weights file, with the command that creates it when it is missing."""
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"CLIP init weights not found: {path}\n"
            "Create them once (needs internet and the open_clip_torch package) with\n"
            "  python preprocess/extract_clip.py --arch ViT-B-16 --pretrained openai --out $VL_PRETRAINED_DIR/clip\n"
            "and --arch ViT-L-14 for the ViT-L/14 models; VL_PRETRAINED_DIR is set by scripts/env.sh "
            "(default <repo>/pretrained)."
        )
    return torch.load(path, map_location="cpu")


class _QuickGELUFn(torch.autograd.Function):
    """x * sigmoid(1.702 x) that keeps only `x` for the backward pass and recomputes the sigmoid there.

    The plain expression makes autograd save both `x` and `sigmoid(1.702 x)` (two [B, L, 4h] tensors per MLP, 1.5 GiB
    each for ViT-L/14 x 12 frames x 64 clips). Same math, one saved tensor fewer -> lower peak memory inside every
    checkpointed block (measured -1.5 GiB steady-state peak). Opt-in (see
    set_memory_efficient_gelu): only the fine-tuning model switches it on.
    """

    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return x * torch.sigmoid(1.702 * x)

    @staticmethod
    def backward(ctx, grad_out):
        (x,) = ctx.saved_tensors
        # grad * (s + 1.702 x s (1 - s)), s = sigmoid(1.702 x), built in place: only s and t are alive at once. The
        # straightforward expression keeps ~5 full-size temporaries and ends up using MORE memory than the plain version
        # (measured: +1.5 GiB peak at 64 clips x 12 frames); this one saves 1.5 GiB.
        s = torch.sigmoid(x * 1.702)
        t = 1 - s
        t.mul_(s).mul_(x).mul_(1.702).add_(s).mul_(grad_out)
        return t


_MEMORY_EFFICIENT_GELU = False


def set_memory_efficient_gelu(enable: bool):
    global _MEMORY_EFFICIENT_GELU
    _MEMORY_EFFICIENT_GELU = bool(enable)


def quick_gelu(x):
    """QuickGELU used by the CLIP towers (default: the plain expression, as before)."""
    if _MEMORY_EFFICIENT_GELU and x.requires_grad:
        return _QuickGELUFn.apply(x)
    return x * torch.sigmoid(1.702 * x)


def load_temp_embed_with_mismatch(temp_embed_old, temp_embed_new, add_zero=True):
    """
    Add/Remove extra temporal_embeddings as needed.
    https://arxiv.org/abs/2104.00650 shows adding zero paddings works.

    temp_embed_old: (1, num_frames_old, 1, d)
    temp_embed_new: (1, num_frames_new, 1, d)
    add_zero: bool, if True, add zero, else, interpolate trained embeddings.
    """
    # TODO zero pad
    num_frms_new = temp_embed_new.shape[1]
    num_frms_old = temp_embed_old.shape[1]
    logger.info(f"Load temporal_embeddings, lengths: {num_frms_old}-->{num_frms_new}")
    if num_frms_new > num_frms_old:
        if add_zero:
            temp_embed_new[
                :, :num_frms_old
            ] = temp_embed_old  # untrained embeddings are zeros.
        else:
            temp_embed_new = interpolate_temporal_pos_embed(temp_embed_old, num_frms_new)
    elif num_frms_new < num_frms_old:
        temp_embed_new = temp_embed_old[:, :num_frms_new]
    else:  # =
        temp_embed_new = temp_embed_old
    return temp_embed_new


def interpolate_temporal_pos_embed(temp_embed_old, num_frames_new):
    """
    temp_embed_old: (1, num_frames_old, 1, d)
    Returns:
        temp_embed_new: (1, num_frames_new, 1, d)
    """
    temp_embed_old = temp_embed_old.squeeze(2).permute(
        0, 2, 1
    )  # (1, d, num_frames_old)
    temp_embed_new = F.interpolate(
        temp_embed_old, num_frames_new, mode="linear"
    )  # (1, d, num_frames_new)
    temp_embed_new = temp_embed_new.permute(0, 2, 1).unsqueeze(
        2
    )  # (1, num_frames_new, 1, d)
    return temp_embed_new
