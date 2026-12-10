"""Select the base and residual learned text positions."""

import torch


def make_masks(new_length, keep_len):
    """mask1 selects the frozen first keep_len positions, mask2 the rest."""
    mask1 = torch.zeros(new_length, 1)
    mask1[:keep_len] = 1
    return mask1, 1 - mask1
