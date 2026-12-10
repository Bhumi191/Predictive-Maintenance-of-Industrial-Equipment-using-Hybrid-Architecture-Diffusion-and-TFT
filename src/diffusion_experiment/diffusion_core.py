"""
diffusion_core.py -- upgraded diffusion building blocks (torch).

Your basic version had: linear beta schedule, q_sample, nothing else.
This keeps the same function names (make_schedule, q_sample) and adds:

  * cosine schedule (default)           -- linear schedule destroys the signal too early on short,
                                           low-dimensional sequences; cosine spreads SNR more evenly
  * v-prediction                        -- the network predicts v = sqrt(ab)*eps - sqrt(1-ab)*x0;
                                           well-behaved at both very low and very high noise
  * min-SNR loss weighting (Hang 2023)  -- balances the gradient across noise levels (with a floor)
  * DiT1D with adaLN-Zero conditioning  -- one token per time step; ConvFFN (depthwise conv in the
                                           MLP) so the model also captures sharp LOCAL changes
  * two conditions: RUL and regime g    -- each with its own learned "null" embedding, so the same
                                           network works conditional, partially conditional or
                                           fully UNCONDITIONAL (needed to denoise test windows,
                                           where the RUL is unknown)
  * classifier-free guidance, DDIM sampler, partial reverse pass (denoising), EMA
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------------------------
# Schedule + forward noising (same API as your basic version)
# ----------------------------------------------------------------------------------------
def make_schedule(T=1000, kind="cosine", b0=1e-4, b1=0.02, s=0.008):
    if kind == "linear":
        betas = torch.linspace(b0, b1, T)
    else:
        steps = torch.arange(T + 1, dtype=torch.float64)
        f = torch.cos((steps / T + s) / (1 + s) * math.pi / 2) ** 2
        ac = f / f[0]
        betas = (1 - ac[1:] / ac[:-1]).clamp(max=0.999).float()
    alpha_bar = torch.cumprod(1 - betas, 0)
    return betas, alpha_bar


def q_sample(x0, t, alpha_bar, eps=None):
    """x_t = sqrt(ab_t) * x0 + sqrt(1 - ab_t) * eps.  x0: (B, L, C), t: (B,)"""
    if eps is None:
        eps = torch.randn_like(x0)
    a = alpha_bar[t][:, None, None]
    return a.sqrt() * x0 + (1 - a).sqrt() * eps, eps


# ----------------------------------------------------------------------------------------
# Network
# ----------------------------------------------------------------------------------------
def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class ScalarEmbed(nn.Module):
    """Embeds a scalar in [0,1] with Fourier features; `drop` swaps in a learned null embedding."""

    def __init__(self, d, n_freq=8):
        super().__init__()
        self.register_buffer("freqs", (2.0 ** torch.arange(n_freq)) * math.pi, persistent=False)
        self.mlp = nn.Sequential(nn.Linear(2 * n_freq + 1, d), nn.SiLU(), nn.Linear(d, d))
        self.null = nn.Parameter(torch.zeros(d))

    def forward(self, c, drop=None):
        c = c[:, None].float()
        a = c * self.freqs[None]
        h = self.mlp(torch.cat([c, a.sin(), a.cos()], dim=-1))
        if drop is not None:
            h = torch.where(drop[:, None], self.null.expand_as(h), h)
        return h


class ConvFFN(nn.Module):
    """MLP with a depthwise temporal convolution in the middle (local mixing between time steps)."""

    def __init__(self, d, ratio=4):
        super().__init__()
        h = d * ratio
        self.fc1 = nn.Linear(d, h)
        self.dw = nn.Conv1d(h, h, kernel_size=3, padding=1, groups=h)
        self.fc2 = nn.Linear(h, d)

    def forward(self, x):                                   # (B, L, d)
        x = F.gelu(self.fc1(x), approximate="tanh")
        x = self.dw(x.transpose(1, 2)).transpose(1, 2)
        return self.fc2(F.gelu(x, approximate="tanh"))


class DiTBlock(nn.Module):
    def __init__(self, d, heads, mlp_ratio=4, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.mlp = ConvFFN(d, mlp_ratio)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))      # shift/scale/gate x2

    def forward(self, x, c):
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + sc1[:, None]) + sh1[:, None]
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + g1[:, None] * a
        h = self.norm2(x) * (1 + sc2[:, None]) + sh2[:, None]
        return x + g2[:, None] * self.mlp(h)


class DiT1D(nn.Module):
    """x: (B, L, F) noisy window -> v-prediction of the same shape."""

    def __init__(self, n_feat, seq_len, d=128, depth=6, heads=4, mlp_ratio=4, drop=0.0):
        super().__init__()
        assert d % 2 == 0 and d % heads == 0
        self.d = d
        self.inp = nn.Linear(n_feat, d)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.rul_emb = ScalarEmbed(d)
        self.reg_emb = ScalarEmbed(d)
        self.blocks = nn.ModuleList([DiTBlock(d, heads, mlp_ratio, drop) for _ in range(depth)])
        self.final_norm = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.final_ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 2 * d))
        self.out = nn.Linear(d, n_feat)

        def _init(m):
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
        self.apply(_init)
        for b in self.blocks:                                        # adaLN-Zero
            nn.init.zeros_(b.ada[-1].weight)
            nn.init.zeros_(b.ada[-1].bias)
        for lin in (self.final_ada[-1], self.out):
            nn.init.zeros_(lin.weight)
            nn.init.zeros_(lin.bias)

    def forward(self, x, t, rul, reg, drop_rul=None, drop_reg=None):
        """rul: (B,) RUL/cap in [0,1]; reg: (B,) regime score g in [0,1];
        drop_*: (B,) bool, True = use the learned null embedding (condition unknown)."""
        c = self.t_mlp(timestep_embedding(t, self.d)) + self.rul_emb(rul, drop_rul) + self.reg_emb(reg, drop_reg)
        h = self.inp(x) + self.pos
        for blk in self.blocks:
            h = blk(h, c)
        sh, sc = self.final_ada(c).chunk(2, dim=-1)
        h = self.final_norm(h) * (1 + sc[:, None]) + sh[:, None]
        return self.out(h)


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = decay
        self.shadow = copy.deepcopy(model).eval()
        for p in self.shadow.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        for e, p in zip(self.shadow.parameters(), model.parameters()):
            e.mul_(self.decay).add_(p.detach(), alpha=1 - self.decay)


# ----------------------------------------------------------------------------------------
# Diffusion process: v-prediction training, DDIM sampling, CFG, partial reverse (denoising)
# ----------------------------------------------------------------------------------------
class Diffusion:
    def __init__(self, T=1000, kind="cosine", device="cpu", min_snr=5.0):
        _, ab = make_schedule(T, kind)
        self.T, self.ab, self.min_snr = T, ab.to(device), min_snr

    def loss(self, model, x0, rul, reg, reg_valid, p_drop=0.1):
        """Condition dropout (single uniform draw u per sample):
             u < p            : drop BOTH   (fully unconditional)
             p <= u < 2p      : drop RUL only
             2p <= u < 3p     : drop regime only
           reg_valid=False (regime undefined for that window) always drops the regime."""
        B = x0.size(0)
        t = torch.randint(0, self.T, (B,), device=x0.device)
        eps = torch.randn_like(x0)
        a = self.ab[t]
        a3 = a.view(-1, 1, 1)
        xt = a3.sqrt() * x0 + (1 - a3).sqrt() * eps
        v = a3.sqrt() * eps - (1 - a3).sqrt() * x0
        u = torch.rand(B, device=x0.device)
        d_rul = u < 2 * p_drop
        d_reg = (u < p_drop) | ((u >= 2 * p_drop) & (u < 3 * p_drop)) | (~reg_valid)
        per = ((model(xt, t, rul, reg, d_rul, d_reg) - v) ** 2).mean(dim=(1, 2))
        if self.min_snr > 0:
            snr = a / (1 - a)
            w = (torch.clamp(snr, max=self.min_snr) / (snr + 1)).clamp(min=0.05)
            per = per * w
        return per.mean()

    @torch.no_grad()
    def sample(self, model, rul, reg, shape=None, steps=50, guidance=1.0, x_init=None,
               t_start=None, clip=1.0, use_rul=True, use_reg=True):
        """Deterministic DDIM.
        use_rul / use_reg = False -> that condition is replaced by the null embedding (unknown).
        guidance > 1 -> classifier-free guidance between (given conditions) and (fully null).
        x_init + t_start -> start from a partially noised window (used for denoising)."""
        dev = rul.device
        B = rul.size(0)
        t_start = self.T - 1 if t_start is None else t_start
        x = torch.randn(shape, device=dev) if x_init is None else x_init
        ts = torch.unique_consecutive(torch.linspace(t_start, 0, steps, device=dev).round().long())
        no_r = torch.full((B,), not use_rul, dtype=torch.bool, device=dev)
        no_g = torch.full((B,), not use_reg, dtype=torch.bool, device=dev)
        for i, t in enumerate(ts):
            tb = torch.full((B,), int(t), device=dev, dtype=torch.long)
            if guidance == 1.0:
                v = model(x, tb, rul, reg, no_r, no_g)
            else:
                ones = torch.ones(B, dtype=torch.bool, device=dev)
                out = model(torch.cat([x, x]), torch.cat([tb, tb]), torch.cat([rul, rul]),
                            torch.cat([reg, reg]), torch.cat([no_r, ones]), torch.cat([no_g, ones]))
                v_c, v_u = out.chunk(2)
                v = v_u + guidance * (v_c - v_u)
            a_t = self.ab[t]
            x0 = (a_t.sqrt() * x - (1 - a_t).sqrt() * v).clamp(-clip, clip)
            if i == len(ts) - 1:
                return x0
            a_prev = self.ab[ts[i + 1]]
            eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        return x

    @torch.no_grad()
    def denoise(self, model, x, rul=None, reg=None, t_star=100, steps=10, use_rul=False, use_reg=False):
        """Noise the real window up to step t_star, then reverse back to 0.
        Default is UNCONDITIONAL (use_rul=use_reg=False) so it also works on test windows."""
        B = x.size(0)
        rul = torch.zeros(B, device=x.device) if rul is None else rul
        reg = torch.zeros(B, device=x.device) if reg is None else reg
        t = torch.full((B,), t_star, device=x.device, dtype=torch.long)
        xt, _ = q_sample(x, t, self.ab)
        return self.sample(model, rul, reg, steps=steps, guidance=1.0, x_init=xt, t_start=t_star,
                           use_rul=use_rul, use_reg=use_reg)