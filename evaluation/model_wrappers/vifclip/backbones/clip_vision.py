#!/usr/bin/env python
from collections import OrderedDict

import torch
from torch import nn
from einops import rearrange
# timm >= 0.9 exposes these at `timm.layers` / `timm.models`; the old
# `timm.models.layers` / `timm.models.registry` paths were removed in timm 1.0.
# These paths resolve in both env stacks (0.9.16 and 1.0.28) -> one source tree.
from timm.layers import DropPath

import torch.utils.checkpoint as checkpoint

class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class ResidualAttentionBlock(nn.Module):
    def __init__(self, d_model, n_head, drop_path=0., attn_mask=None, dropout=0.):
        super().__init__()

        self.drop_path1 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.drop_path2 = DropPath(drop_path) if drop_path > 0. else nn.Identity()
        self.attn = nn.MultiheadAttention(d_model, n_head, dropout=dropout)
        self.ln_1 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(OrderedDict([
            ("c_fc", nn.Linear(d_model, d_model * 4)),
            ("gelu", QuickGELU()),
            ("drop1", nn.Dropout(dropout)),
            ("c_proj", nn.Linear(d_model * 4, d_model)),
            ("drop2", nn.Dropout(dropout)),
        ]))
        self.ln_2 = nn.LayerNorm(d_model)
        self.attn_mask = attn_mask

    def attention(self, x, attn_mask=None):
        mask = attn_mask if attn_mask is not None else self.attn_mask
        mask = mask.to(dtype=x.dtype, device=x.device) if mask is not None else None
        return self.attn(x, x, x, need_weights=False, attn_mask=mask)[0]

    def forward(self, x, attn_mask=None):
        attn_kwargs = {} if attn_mask is None else {"attn_mask": attn_mask}  # keeps the old call signature for patched `attention`
        x = x + self.drop_path1(self.attention(self.ln_1(x), **attn_kwargs))
        x = x + self.drop_path2(self.mlp(self.ln_2(x)))
        return x


class Transformer(nn.Module):
    def __init__(self, width, layers, heads, drop_path=0., checkpoint_num=0, dropout=0.):
        super().__init__()
        dpr = [x.item() for x in torch.linspace(0, drop_path, layers)]
        self.resblocks = nn.ModuleList()
        for idx in range(layers):
            self.resblocks.append(ResidualAttentionBlock(width, heads, drop_path=dpr[idx], dropout=dropout))
        self.checkpoint_num = checkpoint_num

    def forward(self, x, attn_mask=None):
        for idx, blk in enumerate(self.resblocks):
            if idx < self.checkpoint_num:
                x = checkpoint.checkpoint(blk, x, attn_mask, use_reentrant=False)
            else:
                x = blk(x, attn_mask=attn_mask)
        return x


class VisionTransformer(nn.Module):
    def __init__(
        self, input_resolution, patch_size, width, layers, heads, output_dim=None,
        kernel_size=1, num_frames=8, drop_path=0, checkpoint_num=0, dropout=0.,
        temp_embed=True, use_frame_tokens=False, num_frame_tokens=1,
        frame_token_attention="bidirectional", num_register_tokens=0,
    ):
        super().__init__()
        self.output_dim = output_dim
        self.conv1 = nn.Conv3d(
            3, width,
            (kernel_size, patch_size, patch_size),
            (kernel_size, patch_size, patch_size),
            (0, 0, 0), bias=False
        )

        scale = width ** -0.5
        self.class_embedding = nn.Parameter(scale * torch.randn(width))
        self.positional_embedding = nn.Parameter(scale * torch.randn((input_resolution // patch_size) ** 2 + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        if temp_embed:
            self.temporal_positional_embedding = nn.Parameter(torch.zeros(1, num_frames, width))

        self.use_frame_tokens = use_frame_tokens
        if use_frame_tokens:
            assert temp_embed, "use_frame_tokens requires temp_embed=True"
            assert frame_token_attention in ("bidirectional", "unidirectional"), \
                f"frame_token_attention must be 'bidirectional' or 'unidirectional', got {frame_token_attention!r}"
            self.num_frame_tokens = num_frame_tokens
            self.frame_token_attention = frame_token_attention
            self.frame_token_embedding = nn.Parameter(scale * torch.randn(num_frame_tokens, width))

        # Registers (Darcet et al., "Vision Transformers Need Registers"): num_register_tokens extra learnable tokens at no spatial/temporal
        # position. A register attends to every token (patches, CLS, frame tokens) and itself but not to the other registers; every token
        # can read the registers. Their projected outputs are extra MaxSim candidates (forward(return_registers=True)).
        self.num_register_tokens = num_register_tokens
        self.frame_tokens_attend_registers = True
        if num_register_tokens:
            assert use_frame_tokens, "num_register_tokens needs frame tokens (the register isolation lives in the frame-token attention mask)"
            self.register_embedding = nn.Parameter(scale * torch.randn(num_register_tokens, width))

        self.transformer = Transformer(
            width, layers, heads, drop_path=drop_path, checkpoint_num=checkpoint_num,
            dropout=dropout)

        self.ln_post = nn.LayerNorm(width)
        if output_dim is not None:
            self.proj = nn.Parameter(torch.empty(width, output_dim))
        else:
            self.proj = None
        
        self.dropout = nn.Dropout(dropout)
        self.dual_cls = False  # see enable_dual_cls

    def enable_dual_cls(self):
        """Second [CLS] token (TIPS-style: one extra token in the same sequence, plain attention): sequence [CLS_short, CLS_long, patches, ...]; initialised as a copy of the pretrained [CLS], so call it after the CLIP weights are loaded."""
        assert not self.num_register_tokens, "registers are defined for a single [CLS]"
        self.dual_cls = True
        self.class_embedding_long = nn.Parameter(self.class_embedding.detach().clone())

    def get_num_layers(self):
        return len(self.transformer.resblocks)

    @torch.jit.ignore
    def no_weight_decay(self):
        return {'positional_embedding', 'class_embedding', 'class_embedding_long', 'temporal_positional_embedding', 'frame_token_embedding', 'register_embedding'}

    def _build_frame_token_mask(self, patches_per_frame, T, num_frame_tokens, device):
        # Frame-tokens attend only to {itself, own-frame patches}; patches attend back
        # to their own frame-token(s) only if bidirectional. CLS stays fully connected.

        P, K = patches_per_frame, num_frame_tokens # num_frame_tokens = number of frame-tokens per frame (1, 2, 4, etc.)
        n_cls, R = (2 if self.dual_cls else 1), self.num_register_tokens
        L = n_cls + P * T + K * T + R # [CLS] (x2 with dual_cls) + total_patches + total_frame_tokens + registers
        kind = torch.cat([
            torch.zeros(n_cls, dtype=torch.long),
            torch.ones(P * T, dtype=torch.long),
            torch.full((K * T,), 2, dtype=torch.long), # kind = tensor.([0, 1, 1, 1, 2, 2, 2, ...]) where 0 = CLS, 1 = patch, 2 = frame-token, 3 = register
                                                       # vecteur d'étiquettes (CLS, patch, frame-token) qui indique la famille de chaque position dans la séquence 
            torch.full((R,), 3, dtype=torch.long),
        ])
        frame_id = torch.cat([
            torch.full((n_cls,), -1, dtype=torch.long), # give -1 to the CLS tokens because no frame is associated with it
            torch.arange(P * T, dtype=torch.long) % T, # vector [1, 2, 3, ..., T, 1, 2, 3, ..., T] where T = number of frames
            torch.arange(K * T, dtype=torch.long) % T, # vector [1, 2, 3, ..., T, 1, 2, 3, ..., T] where T = number of frames
            torch.full((R,), -2, dtype=torch.long), # registers belong to no frame
        ])
        kind_i, kind_j = kind.unsqueeze(1), kind.unsqueeze(0) # kind_i is query - (L, 1), kind_j is key (1, L)
        same_frame = frame_id.unsqueeze(1) == frame_id.unsqueeze(0) # (L,L) boolean matrix with True if same frame, False otherwise

        allowed = (kind_i == 0).expand(L, L).clone()
        allowed |= (kind_i == 1) & (kind_j != 2) # allowed = allowed OR (kind_i == 1) AND (kind_j != 2) -> patches can attend to CLS and other patches, but not frame-tokens
        if self.frame_token_attention == "bidirectional":
            allowed |= (kind_i == 1) & (kind_j == 2) & same_frame # si bidirectional, patches can attend to frame-tokens but ONLY same frame
        allowed |= (kind_i == 2) & torch.eye(L, dtype=torch.bool)
        allowed |= (kind_i == 2) & (kind_j == 1) & same_frame
        if R: # registers read everything except each other; patches and CLS can read registers
            allowed |= (kind_i == 3) & ((kind_j != 3) | torch.eye(L, dtype=torch.bool))
            if self.frame_tokens_attend_registers:
                allowed |= (kind_i == 2) & (kind_j == 3)

        mask = torch.zeros(L, L, device=device)
        mask.masked_fill_(~allowed.to(device), float("-inf")) # additive mask for attention (softmax will ignore -inf)
        return mask

    def mask_tokens(self, inputs, masking_prob=0.0, stratify_frames=None):
        B, L, C = inputs.shape

        if stratify_frames is not None:
            patches = L // stratify_frames
            x = inputs.reshape(B, patches, stratify_frames, C)
            Lm = int(masking_prob * patches)
            rand = torch.rand(B, patches, stratify_frames, device=inputs.device)
            order = torch.argsort(rand, dim=1)
            keep_idx, _ = torch.sort(order[:, Lm:, :], dim=1)
            kept = torch.gather(x, 1, keep_idx.unsqueeze(-1).expand(-1, -1, -1, C))
            return kept.reshape(B, -1, C)

        # This is different from text as we are masking a fix number of tokens
        Lm = int(masking_prob * L)
        masked_indices = torch.zeros(B, L)
        indices = torch.argsort(torch.rand_like(masked_indices), dim=-1)[:, :Lm]
        batch_indices = (
            torch.arange(masked_indices.shape[0]).unsqueeze(-1).expand_as(indices)
        )
        masked_indices[batch_indices, indices] = 1

        masked_indices = masked_indices.bool()

        return inputs[~masked_indices].reshape(B, -1, inputs.shape[-1])

    def forward(self, x, masking_prob=0.0, return_embed=False, stratified_masking=False, return_frame_tokens=False, cls_type=0, return_dual=False,
                return_registers=False):
        assert not return_dual or self.dual_cls, "return_dual needs enable_dual_cls()"
        x = self.conv1(x)  # shape = [*, width, grid, grid]
        B, C, T, H, W = x.shape
        x = x.permute(0, 2, 3, 4, 1).reshape(B * T, H * W, C) # [Batch*Temps, 196, 768]

        x = torch.cat([self.class_embedding.to(x.dtype) + torch.zeros(x.shape[0], 1, x.shape[-1], dtype=x.dtype, device=x.device), x], dim=1)  # shape = [*, grid ** 2 + 1, width]
        # on obtient un [CLS] par image et on conactène les features de toutes les images dans le batch (B*T, 197, 768)
        x = x + self.positional_embedding.to(x.dtype)


        # temporal pos
        cls_tokens = x[:B, :1, :] # take the CLS tokens of the first frame of each video in the batch
        if self.dual_cls:  # second [CLS]: own class embedding, same position embedding; placed right after the first one
            cls_tokens = torch.cat((cls_tokens, (self.class_embedding_long.to(x.dtype) + self.positional_embedding[:1].to(x.dtype)).expand(B, 1, -1)), dim=1)
        x = x[:, 1:] # suppress the CLS tokens for the rest of the frames
        x = rearrange(x, '(b t) n m -> (b n) t m', b=B, t=T)
        if hasattr(self, 'temporal_positional_embedding'):
            if x.size(1) == 1:
                # This is a workaround for unused parameter issue
                x = x + self.temporal_positional_embedding.mean(1)
            else:
                x = x + self.temporal_positional_embedding
        x = rearrange(x, '(b n) t m -> b (n t) m', b=B, t=T)

        if masking_prob > 0.0:
            # A static attn mask needs a fixed per-frame patch count (stratified masking).
            assert not self.use_frame_tokens or stratified_masking, \
                "use_frame_tokens requires stratified_masking=True when masking_prob>0"
            x = self.mask_tokens(x, masking_prob, stratify_frames=T if stratified_masking else None)

        attn_mask = None
        if self.use_frame_tokens:
            P = x.shape[1] // T # nb de patches par frames
            frame_tokens = self.frame_token_embedding.to(x.dtype)[None, :, None, :].expand(B, self.num_frame_tokens, T, C) # [None, :, None, :] -> (1, num_frame_tokens,1, C )
            frame_tokens = frame_tokens + self.temporal_positional_embedding.to(x.dtype).unsqueeze(1)
            x = torch.cat((x, frame_tokens.reshape(B, self.num_frame_tokens * T, C)), dim=1) # [B, K*T, C]
            if self.num_register_tokens:
                x = torch.cat((x, self.register_embedding.to(x.dtype)[None].expand(B, -1, -1)), dim=1) # [B, K*T + R, C] tail
            attn_mask = self._build_frame_token_mask(P, T, self.num_frame_tokens, x.device)

        assert not return_frame_tokens or (self.use_frame_tokens and not return_embed)
        ft_start = cls_tokens.shape[1] + x.shape[1] - self.num_register_tokens - self.num_frame_tokens * T if self.use_frame_tokens else None
        assert not return_registers or (self.num_register_tokens and not return_embed), "return_registers needs num_register_tokens > 0"

        x = torch.cat((cls_tokens, x), dim=1)

        x = self.ln_pre(x)

        x = x.permute(1, 0, 2)  #BND -> NBD
        x = self.transformer(x, attn_mask=attn_mask)

        x = self.ln_post(x)

        if return_embed:
            return x.permute(1, 0, 2)# @ self.proj, self.dropout(x[0]) @ self.proj
        else:
            frame_tokens = x[ft_start:ft_start + self.num_frame_tokens * T].permute(1, 0, 2) if return_frame_tokens else None  # [B, K*T, width]
            registers = x[x.shape[0] - self.num_register_tokens:].permute(1, 0, 2) if return_registers else None  # [B, R, width]
            if self.proj is not None:
                x = self.dropout(x[:2].permute(1, 0, 2) if return_dual else (x[cls_type] if self.dual_cls else x[0])) @ self.proj  # dual_cls: return_dual -> [B, 2, D] (short, long); else the [CLS] chosen by cls_type
            else:
                x = x.permute(1, 0, 2)  #NBD -> BND
            if return_registers:
                return x, frame_tokens, registers
            return (x, frame_tokens) if return_frame_tokens else x


def clip_joint_b16(
    input_resolution=224, kernel_size=1,
    num_frames=8, drop_path=0., checkpoint_num=0,
    dropout=0., use_frame_tokens=False, num_frame_tokens=1,
    frame_token_attention="bidirectional", num_register_tokens=0,
):
    model = VisionTransformer(
        input_resolution=input_resolution, patch_size=16,
        width=768, layers=12, heads=12, output_dim=512,
        kernel_size=kernel_size, num_frames=num_frames,
        drop_path=drop_path, checkpoint_num=checkpoint_num,
        dropout=dropout, use_frame_tokens=use_frame_tokens,
        num_frame_tokens=num_frame_tokens, frame_token_attention=frame_token_attention,
        num_register_tokens=num_register_tokens,
    )
    return model.eval()


def clip_joint_l14(
    input_resolution=224, kernel_size=1,
    num_frames=8, drop_path=0., checkpoint_num=0,
    dropout=0., use_frame_tokens=False, num_frame_tokens=1,
    frame_token_attention="bidirectional", num_register_tokens=0,
):
    model = VisionTransformer(
        input_resolution=input_resolution, patch_size=14,
        width=1024, layers=24, heads=16, output_dim=768,
        kernel_size=kernel_size, num_frames=num_frames,
        drop_path=drop_path, checkpoint_num=checkpoint_num,
        dropout=dropout, use_frame_tokens=use_frame_tokens,
        num_frame_tokens=num_frame_tokens, frame_token_attention=frame_token_attention,
        num_register_tokens=num_register_tokens,
    )
    return model.eval()
