"""Positional-embedding stretching for the CLIP text encoder, following
Long-CLIP's knowledge-preserving stretching (beichenzbc/Long-CLIP,
model/longclip.py::load_from_clip).

The first `keep_len` positions are copied unchanged and meant to stay frozen.
The rest are linearly interpolated (`stretch_factor`x) with the final segment
linearly extrapolated, and returned as a second, trainable copy.
"""
import torch


def compute_stretched_length(old_length, keep_len=20, stretch_factor=4):
    return stretch_factor * (old_length - keep_len) + keep_len


def stretch_positional_embedding(pe_old, keep_len=20, stretch_factor=4):
    """pe_old: [L_old, D]. Returns (pe_base, pe_residual), each
    [compute_stretched_length(L_old, keep_len, stretch_factor), D].
    """
    length, dim = pe_old.shape
    assert 0 < keep_len < length, "keep_len must be in (0, L_old)"
    assert stretch_factor >= 1

    new_length = compute_stretched_length(length, keep_len, stretch_factor)
    new = pe_old.new_zeros(new_length, dim)
    new[:keep_len] = pe_old[:keep_len] # copy the frozen part

    for i in range(length - 1 - keep_len):
        a, b = pe_old[i + keep_len], pe_old[i + 1 + keep_len] # 2 positions successive in the old embedding (e.g 20 and 21)
        out = stretch_factor * i + keep_len
        new[out] = a
        for k in range(1, stretch_factor):
            new[out + k] = (stretch_factor - k) * a / stretch_factor + k * b / stretch_factor

    last, delta = pe_old[length - 1], pe_old[length - 1] - pe_old[length - 2]
    tail = new_length - stretch_factor
    for k in range(stretch_factor):
        new[tail + k] = last + k * delta / stretch_factor

    return new, new.clone()


def make_masks(new_length, keep_len):
    """mask1 selects the frozen first keep_len positions, mask2 the rest."""
    mask1 = torch.zeros(new_length, 1)
    mask1[:keep_len] = 1
    return mask1, 1 - mask1
