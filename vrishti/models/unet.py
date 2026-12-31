"""U-Net backbone (plan §5.4): channels 64-128-256-256, 2 residual blocks per level, attention at 17x17.

136 -> 68 -> 34 -> 17. Used directly as the Stage 1 regressor and, with `emb_dim`, as the Stage 2 denoiser.
"""

from __future__ import annotations

import torch
from torch import nn

from vrishti.models.context_encoder import ContextEncoder
from vrishti.models.layers import Attention, Down, ResBlock, Up, norm


class UNet(nn.Module):
    def __init__(self, cin: int, cout: int = 1, chans=(64, 128, 256, 256), n_res: int = 2,
                 attn_levels=(3,), emb_dim: int | None = None, dropout: float = 0.1):
        super().__init__()
        self.inp = nn.Conv2d(cin, chans[0], 3, padding=1)
        self.down_blocks = nn.ModuleList()
        self.down_attn = nn.ModuleList()
        self.downs = nn.ModuleList()
        skip_ch = [chans[0]]
        ch = chans[0]
        for lvl, c in enumerate(chans):
            for _ in range(n_res):
                self.down_blocks.append(ResBlock(ch, c, emb_dim, dropout))
                self.down_attn.append(Attention(c) if lvl in attn_levels else nn.Identity())
                ch = c
                skip_ch.append(ch)
            if lvl < len(chans) - 1:
                self.downs.append(Down(ch))
                skip_ch.append(ch)
        self.mid1, self.mid_attn, self.mid2 = ResBlock(ch, ch, emb_dim, dropout), Attention(ch), ResBlock(ch, ch, emb_dim, dropout)
        self.up_blocks = nn.ModuleList()
        self.up_attn = nn.ModuleList()
        self.ups = nn.ModuleList()
        for lvl, c in reversed(list(enumerate(chans))):
            for _ in range(n_res + 1):
                self.up_blocks.append(ResBlock(ch + skip_ch.pop(), c, emb_dim, dropout))
                self.up_attn.append(Attention(c) if lvl in attn_levels else nn.Identity())
                ch = c
            if lvl > 0:
                self.ups.append(Up(ch))
        self.out = nn.Sequential(norm(ch), nn.SiLU(), nn.Conv2d(ch, cout, 3, padding=1))
        self.n_res, self.n_levels = n_res, len(chans)

    def forward(self, x: torch.Tensor, emb: torch.Tensor | None = None) -> torch.Tensor:
        h = self.inp(x)
        hs = [h]
        i = 0
        for lvl in range(self.n_levels):
            for _ in range(self.n_res):
                h = self.down_attn[i](self.down_blocks[i](h, emb))
                hs.append(h)
                i += 1
            if lvl < self.n_levels - 1:
                h = self.downs[lvl](h)
                hs.append(h)
        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)
        i = 0
        for k, lvl in enumerate(reversed(range(self.n_levels))):
            for _ in range(self.n_res + 1):
                h = self.up_attn[i](self.up_blocks[i](torch.cat([h, hs.pop()], dim=1), emb))
                i += 1
            if lvl > 0:
                h = self.ups[k](h, hs[-1].shape[-2:])
        return self.out(h)


class Regressor(nn.Module):
    """Stage 1: ERA5 context + statics -> transformed rain mu(x) on the 136x136 grid."""

    def __init__(self, n_inputs: int = 32, n_static: int = 6, ctx_ch: int = 64, dropout: float = 0.1, **unet_kw):
        super().__init__()
        self.ctx = ContextEncoder(n_inputs, cout=ctx_ch, dropout=dropout)
        self.unet = UNet(ctx_ch + n_static, 1, dropout=dropout, **unet_kw)

    def forward(self, inputs: torch.Tensor, statics: torch.Tensor) -> torch.Tensor:
        return self.unet(torch.cat([self.ctx(inputs), statics], dim=1))[:, 0]


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
