import logging

import torch
import torch.nn.functional as F
from torch import nn

from utils.distributed import (
    gather_tensor_along_batch,
    gather_tensor_along_batch_with_backward,
    get_rank,
    get_world_size,
)

logger = logging.getLogger(__name__)


def get_sim(
    vision_proj: torch.Tensor,
    text_proj: torch.Tensor,
    temp=1.0,
    agg_method="mean",
):
    """calculate pair-wise video-text similarity.

    Args:
        vision_proj (torch.Tensor): The vision representation. Shape: [B,T,C].
        text_proj (torch.Tensor): The text representation. Shape: [B,C].
        temp (torch.Tensor): The temperature. Shape: [].

    Returns: The similarity between video and text. Shape: [B,B].

    """
    vision_proj = F.normalize(vision_proj, dim=-1)
    text_proj = F.normalize(text_proj, dim=-1)
    if vision_proj.ndim == 3:
        sim_v2t = torch.einsum("mld,nd->mln", vision_proj, text_proj) / temp  # [B, L, B]
        sim_t2v = torch.einsum("nd,mld->nlm", text_proj, vision_proj) / temp  # [B, L, B]
        if agg_method == "mean":
            sim_v2t = sim_v2t.mean(1)
            sim_t2v = sim_t2v.mean(1)
        elif agg_method == "max":
            sim_v2t = sim_v2t.max(1)[0]
            sim_t2v = sim_t2v.max(1)[0]
    elif text_proj.ndim == 3:
        sim_v2t = torch.einsum("nd,mld->nlm", vision_proj, text_proj) / temp  # [B, L, B]
        sim_t2v = torch.einsum("nld,md->nlm", text_proj, vision_proj) / temp  # [B, L, B]
        if agg_method == "mean":
            sim_v2t = sim_v2t.mean(1)
            sim_t2v = sim_t2v.mean(1)
        elif agg_method == "max":
            sim_v2t = sim_v2t.max(1)[0]
            sim_t2v = sim_t2v.max(1)[0]
    else:
        sim_v2t = vision_proj @ text_proj.T / temp
        sim_t2v = sim_v2t.T
    return sim_v2t, sim_t2v


class VTC_VTM_Loss(nn.Module):
    """video-text contrastive and matching losses."""

    def __init__(self, vtm_hard_neg):
        super().__init__()
        self.vtm_hard_neg = vtm_hard_neg

    def vtc_loss(
        self,
        vision_proj: torch.Tensor,
        text_proj: torch.Tensor,
        idx: torch.Tensor,
        temp=1.0,
        all_gather=True,
        agg_method="mean",
        local_loss=False,
    ):
        """forward to calculate the loss

        Args:
            vision_proj (torch.Tensor): The vision representation. Shape: [B,T,C].
            text_proj (torch.Tensor): The text representation. Shape: [B,C].
            idx (torch.Tensor): The index for each example. Shape: [B,].
            temp (torch.Tensor): The temperature. Shape: [].
            all_gather (bool): If true, will gather samples across all the GPUs and calculate loss across the gathered samples.
            local_loss (bool): If true, compute only local anchor rows against the
                globally gathered candidates. With gradient-aware gathers this is
                mathematically equivalent to the full global loss while using
                O(B*N), instead of O(N*N), logits per rank.

        Returns: loss_vtc (torch.Tensor): The video-text contrastive loss. Shape: [].

        """
        if all_gather and local_loss:
            return self._vtc_loss_local_rows(
                vision_proj,
                text_proj,
                idx,
                temp,
                agg_method=agg_method,
            )

        if all_gather:
            vision_proj = self._gather_vtc_features(vision_proj)
            text_proj = self._gather_vtc_features(text_proj)
            if idx is not None:
                idx = gather_tensor_along_batch(idx)

        sim_v2t, sim_t2v = get_sim(vision_proj, text_proj, temp, agg_method=agg_method)

        with torch.no_grad():
            sim_v2t_targets = self.get_mask(sim_v2t, idx=idx, normalize=True)
            sim_t2v_targets = sim_v2t_targets

        loss_i2t = -torch.sum(F.log_softmax(sim_v2t, dim=1) * sim_v2t_targets, dim=1).mean()
        loss_t2i = -torch.sum(F.log_softmax(sim_t2v, dim=1) * sim_t2v_targets, dim=1).mean()

        loss_vtc = (loss_i2t + loss_t2i) / 2
        return loss_vtc

    def _gather_vtc_features(self, features):
        """Gather features while preserving gradients when they are needed."""
        if get_world_size() == 1:
            return features
        if not features.requires_grad:
            return gather_tensor_along_batch(features)
        return gather_tensor_along_batch_with_backward(features)

    def _vtc_loss_local_rows(
        self,
        vision_proj: torch.Tensor,
        text_proj: torch.Tensor,
        idx: torch.Tensor,
        temp=1.0,
        agg_method="mean",
    ):
        """Compute symmetric global-negative InfoNCE from local anchor rows.

        Each rank owns B anchors and gathers N candidate features. The local
        losses are averaged over B rows; DDP's parameter-gradient averaging
        then produces the same global-batch gradient as the full N x N loss.
        The gradient-aware gather is important because local features are also
        candidates in losses whose anchor rows live on other ranks.
        """
        local_vision = vision_proj
        local_text = text_proj

        global_vision = self._gather_vtc_features(local_vision)
        global_text = self._gather_vtc_features(local_text)
        global_idx = (
            gather_tensor_along_batch(idx) if idx is not None else None
        )

        # Keep only local anchor rows in each direction. For the supported
        # ViCLIP tensors, these calls produce [B, N] logits in both cases:
        #   local vision -> global text
        #   local text   -> global vision
        sim_v2t, _ = get_sim(
            local_vision,
            global_text,
            temp,
            agg_method=agg_method,
        )
        _, sim_t2v = get_sim(
            global_vision,
            local_text,
            temp,
            agg_method=agg_method,
        )

        with torch.no_grad():
            if idx is not None:
                sim_v2t_targets = self.get_mask(
                    sim_v2t,
                    idx=idx,
                    col_idx=global_idx,
                    normalize=True,
                )
                sim_t2v_targets = self.get_mask(
                    sim_t2v,
                    idx=idx,
                    col_idx=global_idx,
                    normalize=True,
                )
            else:
                sim_v2t_targets = self._get_local_diagonal_mask(sim_v2t)
                sim_t2v_targets = self._get_local_diagonal_mask(sim_t2v)

        loss_i2t = -torch.sum(
            F.log_softmax(sim_v2t, dim=1) * sim_v2t_targets,
            dim=1,
        ).mean()
        loss_t2i = -torch.sum(
            F.log_softmax(sim_t2v, dim=1) * sim_t2v_targets,
            dim=1,
        ).mean()
        return (loss_i2t + loss_t2i) / 2

    def filip_loss(self, frame_tokens, text_embeds, owner_idx, idx, temp, num_rows):
        """Frame-token / global-subcaption InfoNCE with global negatives.

        frame_tokens [B,F,D]; text_embeds [N,D] = one global embedding per subcaption;
        owner_idx [N] = idx of the video each subcaption belongs to; idx [B];
        num_rows = fixed number of subcaption rows per rank (padding keeps gathers static).
        sim(video, subcaption) = max over the video's frame tokens of cos(frame token, subcaption).
        Local anchor rows vs gathered candidates; the t2v term is normalised by the global
        row count so the DDP-averaged gradient equals the single-process loss.
        """
        neg = -1e4
        frame_tokens = F.normalize(frame_tokens.float(), dim=-1)
        text_embeds = F.normalize(text_embeds.float(), dim=-1)
        pad = num_rows - text_embeds.shape[0]
        text_embeds = F.pad(text_embeds, (0, 0, 0, pad))
        owner_idx = F.pad(owner_idx, (0, pad), value=-1)

        g_frame = self._gather_vtc_features(frame_tokens)
        g_text = self._gather_vtc_features(text_embeds)
        g_owner = gather_tensor_along_batch(owner_idx)
        g_idx = gather_tensor_along_batch(idx)
        row_valid, g_row_valid = owner_idx >= 0, g_owner >= 0

        sim_v2t = torch.einsum("bfd,nd->bnf", frame_tokens, g_text).amax(-1) / temp  # [B, N_global]
        sim_t2v = torch.einsum("nd,bfd->nbf", text_embeds, g_frame).amax(-1) / temp  # [rows, B_global]

        def soft_ce(logits, target):
            logp = F.log_softmax(logits, dim=1)
            return -torch.where(target > 0, logp * target, torch.zeros_like(logp)).sum(1)

        with torch.no_grad():
            tgt_v2t = (idx[:, None] == g_owner[None, :]).float()
            tgt_v2t = tgt_v2t / tgt_v2t.sum(1, keepdim=True).clamp(min=1)
            tgt_t2v = ((owner_idx[:, None] == g_idx[None, :]) & row_valid[:, None]).float()
            tgt_t2v = tgt_t2v / tgt_t2v.sum(1, keepdim=True).clamp(min=1)

        loss_v2t = soft_ce(sim_v2t.masked_fill(~g_row_valid[None, :], neg * 100), tgt_v2t).mean()
        t2v_rows = soft_ce(sim_t2v, tgt_t2v) * row_valid
        loss_t2v = t2v_rows.sum() * get_world_size() / g_row_valid.sum().clamp(min=1)
        return (loss_v2t + loss_t2v) / 2

    @torch.no_grad()
    def get_mask(self, sim, idx=None, normalize=False, col_idx=None):
        """
        Args:
            sim (torch.Tensor): The similarity between videos and texts. shape: (B, N).
            idx (torch.Tensor): The index for each anchor. Shape: [B].
            col_idx (torch.Tensor): The index for each candidate. Shape: [N].
            normalize (bool): If true, make row sum equal to 1
        """
        if idx is not None:
            row_idx = idx.view(-1, 1)
            if col_idx is None:
                col_idx = idx
            col_idx = col_idx.view(1, -1)
            mask = torch.eq(row_idx, col_idx).to(sim.dtype)
            if normalize:
                mask = mask / mask.sum(1, keepdim=True)
        else:
            mask = torch.zeros_like(sim)
            mask.fill_diagonal_(1)
        return mask  # `1` mark valid/matched location

    @torch.no_grad()
    def _get_local_diagonal_mask(self, sim):
        """Create local-to-global diagonal targets when no sample IDs exist."""
        local_batch = sim.shape[0]
        global_batch = sim.shape[1]
        start = get_rank() * local_batch
        end = start + local_batch
        if end > global_batch:
            raise ValueError(
                "Local VTC targets require equal per-rank batch sizes when idx "
                "is not provided."
            )

        mask = torch.zeros_like(sim)
        rows = torch.arange(local_batch, device=sim.device)
        mask[rows, start + rows] = 1
        return mask
