from torch import nn

from .clip_vision import ResidualAttentionBlock


class InterFrameAttention(nn.Module):
    """Residual self-attention over a video's frame tokens only (all K*T tokens attend to each other).

    Input/output: [B, K*T, width]. The output projections of every block are zero-initialised, so the
    module is the identity at init and learns to add temporal context on top of the frame tokens.
    """

    def __init__(self, width, layers=2, heads=12):
        super().__init__()
        self.blocks = nn.ModuleList([ResidualAttentionBlock(width, heads) for _ in range(layers)])
        for blk in self.blocks:
            for layer in (blk.attn.out_proj, blk.mlp.c_proj):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, frame_tokens):
        x = frame_tokens.permute(1, 0, 2)  # [K*T, B, width] for nn.MultiheadAttention
        for blk in self.blocks:
            x = blk(x)
        return x.permute(1, 0, 2)
