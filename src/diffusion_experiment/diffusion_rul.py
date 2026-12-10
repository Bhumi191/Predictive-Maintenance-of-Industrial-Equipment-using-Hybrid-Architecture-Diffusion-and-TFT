"""
diffusion_rul.py  --  Conditional Diffusion Transformer (DiT) for C-MAPSS sensor windows
=========================================================================================
Part of: Predictive Maintenance with Diffusion Models + Temporal Fusion Transformers.

What this script does (in order)
  1. Loads C-MAPSS (raw train_FDxxx.txt) OR your friend's preprocessed windows (.npz).
  2. Splits by ENGINE into train / val  (no leakage between windows of the same engine).
  3. Scales features to [-1, 1] using TRAIN statistics only.
  4. Trains a DiT (adaLN-Zero) that predicts the noise, conditioned on RUL (DDPM, cosine
     schedule, EMA weights, classifier-free-guidance dropout, minority oversampling).
  5. Generates synthetic near-failure windows with DDIM + classifier-free guidance.
  6. Validates the synthetic data (statistics, correlations, drift, PCA plot, trajectories).
  7. (optional) Downstream check: GRU RUL regressor trained on real vs real+synthetic.
  8. (optional) Denoises real windows with a partial forward-reverse diffusion pass.

Examples
  python diffusion_rul.py --train_file CMAPSSData/train_FD001.txt --out_dir out_fd001 --downstream
  python diffusion_rul.py --npz my_windows.npz --epochs 150 --out_dir out_npz
  python diffusion_rul.py --train_file train_FD001.txt --ckpt out_fd001/dit_ema.pt --synth_ratio 1.5

npz format (if you use your friend's preprocessed data):
  X    : float array (N, window_len, n_features)
  y    : float array (N,)   RUL of the LAST step of each window (capped, e.g. 125)
  unit : int array   (N,)   engine id of each window
"""
import argparse
import copy
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

COLS = ["unit", "cycle", "set1", "set2", "set3"] + [f"s{i}" for i in range(1, 22)]


# ----------------------------------------------------------------------------------------
# 1. Data
# ----------------------------------------------------------------------------------------
def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def make_windows(df, feat_cols, L, cap, stride=1):
    """Sliding windows per engine. Label = piecewise-linear RUL (capped) at the last step."""
    X, y, unit = [], [], []
    for u, g in df.groupby("unit"):
        g = g.sort_values("cycle")
        n = len(g)
        if n < L:
            continue
        vals = g[feat_cols].to_numpy(dtype=np.float32)            # (n, F)
        rul = np.minimum(n - g["cycle"].to_numpy(), cap).astype(np.float32)  # last cycle -> 0
        w = np.lib.stride_tricks.sliding_window_view(vals, L, axis=0)[::stride]  # (m, F, L)
        X.append(np.ascontiguousarray(w.transpose(0, 2, 1)))     # (m, L, F)
        y.append(rul[L - 1:][::stride])
        unit.append(np.full(len(w), u))
    return np.concatenate(X), np.concatenate(y), np.concatenate(unit)


class MinMax:
    """Per-feature min-max scaling to [-1, 1]; fit on TRAIN only."""

    def __init__(self, lo=None, hi=None):
        self.lo, self.hi = lo, hi

    def fit(self, X):
        f = X.reshape(-1, X.shape[-1])
        self.lo, self.hi = f.min(0), f.max(0)
        return self

    def transform(self, X):
        return (2 * (X - self.lo) / (self.hi - self.lo + 1e-8) - 1).astype(np.float32)

    def inverse(self, Z):
        return ((Z + 1) / 2 * (self.hi - self.lo + 1e-8) + self.lo).astype(np.float32)


def prepare_data(args):
    if args.npz:
        d = np.load(args.npz)
        X, y, unit = d["X"].astype(np.float32), d["y"].astype(np.float32), d["unit"]
        feat_names = [f"f{i}" for i in range(X.shape[2])]
    else:
        import pandas as pd
        df = pd.read_csv(args.train_file, sep=r"\s+", header=None, names=COLS)
        drop = {f"s{i}" for i in args.drop_sensors}
        feat_names = [c for c in COLS[5:] if c not in drop]
        if args.use_settings:
            feat_names = ["set1", "set2", "set3"] + feat_names
        print("Per-feature std (check for near-constant columns you may want to drop):")
        print(df[feat_names].std().round(4).to_string())
        X, y, unit = make_windows(df, feat_names, args.window, args.rul_cap, args.stride)

    rng = np.random.RandomState(args.seed)
    units = np.unique(unit)
    rng.shuffle(units)
    n_val = max(1, int(round(args.val_frac * len(units))))
    is_val = np.isin(unit, units[:n_val])
    data = dict(Xtr=X[~is_val], ytr=y[~is_val], Xva=X[is_val], yva=y[is_val],
                feat_names=feat_names)
    n_min = int((data["ytr"] < args.thr).sum())
    print(f"windows: train={len(data['Xtr'])} val={len(data['Xva'])} | "
          f"window={X.shape[1]} features={X.shape[2]} | "
          f"near-failure (RUL<{args.thr}) in train: {n_min} "
          f"({100 * n_min / len(data['Xtr']):.1f}%)")
    return data


# ----------------------------------------------------------------------------------------
# 2. Model: 1-D Diffusion Transformer with adaLN-Zero conditioning (Peebles & Xie, 2023)
# ----------------------------------------------------------------------------------------
def timestep_embedding(t, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class DiTBlock(nn.Module):
    def __init__(self, d, heads, mlp_ratio=4, drop=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(d, heads, dropout=drop, batch_first=True)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False, eps=1e-6)
        self.mlp = nn.Sequential(nn.Linear(d, d * mlp_ratio), nn.GELU(approximate="tanh"),
                                 nn.Linear(d * mlp_ratio, d))
        # produces shift/scale/gate for the attention and MLP branches
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(d, 6 * d))

    def forward(self, x, c):
        sh1, sc1, g1, sh2, sc2, g2 = self.ada(c).chunk(6, dim=-1)
        h = self.norm1(x) * (1 + sc1[:, None]) + sh1[:, None]
        a, _ = self.attn(h, h, h, need_weights=False)
        x = x + g1[:, None] * a
        h = self.norm2(x) * (1 + sc2[:, None]) + sh2[:, None]
        return x + g2[:, None] * self.mlp(h)


class DiT1D(nn.Module):
    """Each time step of the window is one token. Predicts the noise epsilon."""

    def __init__(self, n_feat, seq_len, d=128, depth=6, heads=4, mlp_ratio=4, drop=0.0):
        super().__init__()
        assert d % 2 == 0 and d % heads == 0
        self.d = d
        self.inp = nn.Linear(n_feat, d)
        self.pos = nn.Parameter(torch.randn(1, seq_len, d) * 0.02)
        self.t_mlp = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.y_mlp = nn.Sequential(nn.Linear(1, d), nn.SiLU(), nn.Linear(d, d))
        self.null = nn.Parameter(torch.zeros(d))          # "no condition" embedding for CFG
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
        for b in self.blocks:                              # adaLN-Zero: blocks start as identity
            nn.init.zeros_(b.ada[-1].weight)
            nn.init.zeros_(b.ada[-1].bias)
        nn.init.zeros_(self.final_ada[-1].weight)
        nn.init.zeros_(self.final_ada[-1].bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, t, cond, drop_mask=None):
        """x: (B,L,F) noisy window | t: (B,) long | cond: (B,) RUL/cap in [0,1]
        drop_mask: (B,) bool, True = replace the condition by the learned null embedding."""
        c_t = self.t_mlp(timestep_embedding(t, self.d))
        c_y = self.y_mlp(cond[:, None].float())
        if drop_mask is not None:
            c_y = torch.where(drop_mask[:, None], self.null.expand_as(c_y), c_y)
        c = c_t + c_y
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
# 3. Gaussian diffusion (DDPM training, DDIM sampling, classifier-free guidance)
# ----------------------------------------------------------------------------------------
def cosine_alphas_cumprod(T, s=0.008):
    steps = torch.arange(T + 1, dtype=torch.float64)
    f = torch.cos((steps / T + s) / (1 + s) * math.pi / 2) ** 2
    ac = f / f[0]
    betas = (1 - ac[1:] / ac[:-1]).clamp(max=0.999)
    return torch.cumprod(1 - betas, dim=0).float()


class GaussianDiffusion:
    def __init__(self, T=1000, device="cpu"):
        self.T = T
        self.ac = cosine_alphas_cumprod(T).to(device)

    def q_sample(self, x0, t, noise):
        a = self.ac[t].view(-1, 1, 1)
        return a.sqrt() * x0 + (1 - a).sqrt() * noise

    def loss(self, model, x0, cond, p_uncond=0.1):
        B = x0.size(0)
        t = torch.randint(0, self.T, (B,), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)
        drop = torch.rand(B, device=x0.device) < p_uncond
        return F.mse_loss(model(xt, t, cond, drop), noise)

    @torch.no_grad()
    def ddim_sample(self, model, cond, shape=None, steps=50, guidance=1.0,
                    x_init=None, t_start=None, clip=1.0):
        """Deterministic DDIM. guidance=1 -> plain conditional; >1 -> classifier-free guidance.
        x_init + t_start allow partial reverse passes (used for denoising real data)."""
        dev = cond.device
        B = cond.size(0)
        t_start = self.T - 1 if t_start is None else t_start
        x = torch.randn(shape, device=dev) if x_init is None else x_init
        ts = torch.unique_consecutive(torch.linspace(t_start, 0, steps, device=dev).round().long())
        for i, t in enumerate(ts):
            tb = torch.full((B,), int(t), device=dev, dtype=torch.long)
            if guidance == 1.0:
                eps = model(x, tb, cond, None)
            else:
                dm = torch.cat([torch.zeros(B, dtype=torch.bool, device=dev),
                                torch.ones(B, dtype=torch.bool, device=dev)])
                e = model(torch.cat([x, x]), torch.cat([tb, tb]), torch.cat([cond, cond]), dm)
                e_c, e_u = e.chunk(2)
                eps = e_u + guidance * (e_c - e_u)
            a_t = self.ac[t]
            x0 = ((x - (1 - a_t).sqrt() * eps) / a_t.sqrt()).clamp(-clip, clip)
            if i == len(ts) - 1:
                return x0
            a_prev = self.ac[ts[i + 1]]
            eps = (x - a_t.sqrt() * x0) / (1 - a_t).sqrt()
            x = a_prev.sqrt() * x0 + (1 - a_prev).sqrt() * eps
        return x


# ----------------------------------------------------------------------------------------
# 4. Training
# ----------------------------------------------------------------------------------------
@torch.no_grad()
def val_loss(diff, model, loader, device):
    model.eval()
    tot, n = 0.0, 0
    with torch.random.fork_rng():
        torch.manual_seed(123)                       # same t / noise every time -> comparable
        for xb, cb in loader:
            xb, cb = xb.to(device), cb.to(device)
            tot += diff.loss(model, xb, cb, p_uncond=0.0).item() * len(xb)
            n += len(xb)
    return tot / n


def build_model(cfg, device):
    return DiT1D(cfg["n_feat"], cfg["seq_len"], cfg["d_model"], cfg["depth"], cfg["heads"]).to(device)


def train_model(args, Xtr, ytr, Xva, yva, device, cfg, feat_names, scaler):
    model = build_model(cfg, device)
    ema = EMA(model, args.ema)
    diff = GaussianDiffusion(args.T, device)
    print(f"DiT parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

    ctr = (ytr / args.rul_cap).astype(np.float32)
    cva = (yva / args.rul_cap).astype(np.float32)
    w = np.where(ytr < args.thr, args.minority_weight, 1.0)       # oversample near-failure windows
    sampler = WeightedRandomSampler(torch.from_numpy(w).double(), num_samples=len(w), replacement=True)
    dl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ctr)),
                    batch_size=args.batch, sampler=sampler, drop_last=True)
    dl_va = DataLoader(TensorDataset(torch.from_numpy(Xva), torch.from_numpy(cva)),
                       batch_size=512)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    total = args.epochs * len(dl)
    warm = max(1, min(500, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))

    ckpt_path = os.path.join(args.out_dir, "dit_ema.pt")
    best, log = float("inf"), []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        for xb, cb in dl:
            xb, cb = xb.to(device), cb.to(device)
            loss = diff.loss(model, xb, cb, args.p_uncond)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(model)
            run += loss.item()
        if ep % args.eval_every == 0 or ep == args.epochs:
            vl = val_loss(diff, ema.shadow, dl_va, device)
            log.append(dict(epoch=ep, train=run / len(dl), val_ema=vl))
            print(f"epoch {ep:4d}/{args.epochs} | train {run / len(dl):.4f} | "
                  f"val(EMA) {vl:.4f} | {time.time() - t0:.0f}s")
            if vl < best:
                best = vl
                save_ckpt(ckpt_path, ema.shadow, cfg, feat_names, scaler, args)
    with open(os.path.join(args.out_dir, "train_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    return load_ckpt(ckpt_path, device)[0]


def save_ckpt(path, model, cfg, feat_names, scaler, args):
    torch.save(dict(state=model.state_dict(), cfg=cfg, feat=feat_names,
                    lo=scaler.lo.tolist(), hi=scaler.hi.tolist(), T=args.T,
                    rul_cap=args.rul_cap), path)


def load_ckpt(path, device):
    ck = torch.load(path, map_location=device)
    model = build_model(ck["cfg"], device)
    model.load_state_dict(ck["state"])
    model.eval()
    scaler = MinMax(np.array(ck["lo"], dtype=np.float32), np.array(ck["hi"], dtype=np.float32))
    return model, scaler, ck


# ----------------------------------------------------------------------------------------
# 5. Generation and denoising
# ----------------------------------------------------------------------------------------
@torch.no_grad()
def generate(diff, model, n, L, Fdim, cap, thr, device, steps, guidance, bs=512, seed=0):
    g = torch.Generator().manual_seed(seed)
    rul = torch.rand(n, generator=g) * thr                      # target RUL in [0, thr)
    torch.manual_seed(seed)
    out = []
    for i in range(0, n, bs):
        cond = (rul[i:i + bs] / cap).to(device)
        out.append(diff.ddim_sample(model, cond, (len(cond), L, Fdim), steps, guidance).cpu())
    return torch.cat(out).numpy().astype(np.float32), rul.numpy().astype(np.float32)


@torch.no_grad()
def denoise_array(diff, model, X, y, cap, device, t_star=100, steps=10, bs=512, seed=0):
    """Add noise up to step t_star, then run the reverse process back to 0 (conditional)."""
    torch.manual_seed(seed)
    out = []
    for i in range(0, len(X), bs):
        x0 = torch.from_numpy(X[i:i + bs]).to(device)
        cond = torch.from_numpy((y[i:i + bs] / cap).astype(np.float32)).to(device)
        t = torch.full((len(x0),), t_star, device=device, dtype=torch.long)
        xt = diff.q_sample(x0, t, torch.randn_like(x0))
        out.append(diff.ddim_sample(model, cond, steps=steps, guidance=1.0,
                                    x_init=xt, t_start=t_star).cpu())
    return torch.cat(out).numpy().astype(np.float32)


# ----------------------------------------------------------------------------------------
# 6. Validation of synthetic data (all arrays in the scaled [-1,1] space)
# ----------------------------------------------------------------------------------------
def validate_synthetic(real, synth, feat_names, out_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(out_dir, exist_ok=True)
    Fdim = real.shape[2]
    rf, sf = real.reshape(-1, Fdim), synth.reshape(-1, Fdim)

    d_mean = np.abs(rf.mean(0) - sf.mean(0))
    std_ratio = sf.std(0) / (rf.std(0) + 1e-8)
    corr_gap = float(np.nan_to_num(np.abs(np.corrcoef(rf.T) - np.corrcoef(sf.T))).mean())
    rough_real = float(np.abs(np.diff(real, axis=1)).mean())
    rough_syn = float(np.abs(np.diff(synth, axis=1)).mean())
    tr_r, tr_s = (real[:, -1] - real[:, 0]).mean(0), (synth[:, -1] - synth[:, 0]).mean(0)
    trend_corr = float(np.corrcoef(tr_r, tr_s)[0, 1]) if Fdim > 1 else float("nan")

    print("\n=== Synthetic vs real (near-failure train windows, scaled space) ===")
    print(f"mean |delta mean| per feature : {d_mean.mean():.4f}   (want ~0)")
    print(f"std ratio synth/real          : min {std_ratio.min():.2f}  max {std_ratio.max():.2f}   (want ~1)")
    print(f"feature-correlation gap (MAE) : {corr_gap:.4f}   (want small)")
    print(f"roughness synth / real        : {rough_syn:.4f} / {rough_real:.4f}   (synth >> real = noisy)")
    print(f"drift-direction correlation   : {trend_corr:.3f}   (want close to 1)")

    # PCA of flattened windows
    rng = np.random.RandomState(0)
    r = real[rng.choice(len(real), min(2000, len(real)), replace=False)].reshape(-1, real.shape[1] * Fdim)
    s = synth[rng.choice(len(synth), min(2000, len(synth)), replace=False)].reshape(-1, real.shape[1] * Fdim)
    Z = np.concatenate([r, s])
    Z = Z - Z.mean(0)
    _, _, Vt = np.linalg.svd(Z, full_matrices=False)
    P = Z @ Vt[:2].T
    plt.figure(figsize=(5.5, 5))
    plt.scatter(P[:len(r), 0], P[:len(r), 1], s=5, alpha=0.4, label="real")
    plt.scatter(P[len(r):, 0], P[len(r):, 1], s=5, alpha=0.4, label="synthetic")
    plt.legend()
    plt.title("PCA of near-failure windows")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "pca_real_vs_synth.png"), dpi=140)
    plt.close()

    # sensor trajectories
    k = min(4, Fdim)
    fig, ax = plt.subplots(k, 2, figsize=(8, 2 * k), sharex=True)
    ax = np.atleast_2d(ax)
    for j in range(k):
        for i in range(3):
            ax[j, 0].plot(real[rng.randint(len(real)), :, j], alpha=0.8)
            ax[j, 1].plot(synth[rng.randint(len(synth)), :, j], alpha=0.8)
        ax[j, 0].set_ylabel(feat_names[j])
    ax[0, 0].set_title("real")
    ax[0, 1].set_title("synthetic")
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "trajectories_real_vs_synth.png"), dpi=140)
    plt.close()

    return dict(mean_abs_delta_mean=float(d_mean.mean()), std_ratio_min=float(std_ratio.min()),
                std_ratio_max=float(std_ratio.max()), corr_gap=corr_gap,
                roughness_real=rough_real, roughness_synth=rough_syn, trend_corr=trend_corr)


# ----------------------------------------------------------------------------------------
# 7. Downstream sanity check: does synthetic data help a RUL regressor?
# ----------------------------------------------------------------------------------------
class GRUReg(nn.Module):
    def __init__(self, n_feat, h=64):
        super().__init__()
        self.gru = nn.GRU(n_feat, h, num_layers=2, batch_first=True)
        self.fc = nn.Linear(h, 1)

    def forward(self, x):
        o, _ = self.gru(x)
        return self.fc(o[:, -1]).squeeze(-1)


def fit_regressor(X, y, cap, epochs, device, seed, bs=256, lr=1e-3):
    set_seed(seed)
    m = GRUReg(X.shape[2]).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    dl = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy((y / cap).astype(np.float32))),
                    batch_size=bs, shuffle=True)
    for _ in range(epochs):
        m.train()
        for xb, yb in dl:
            xb, yb = xb.to(device), yb.to(device)
            loss = F.mse_loss(m(xb), yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return m


@torch.no_grad()
def predict(m, X, cap, device, bs=2048):
    m.eval()
    return np.concatenate([m(torch.from_numpy(X[i:i + bs]).to(device)).cpu().numpy()
                           for i in range(0, len(X), bs)]) * cap


def downstream_ablation(args, Xtr, ytr, Xva, yva, Xs, ys, device):
    ratios = [0.0, 0.5, 1.0, 2.0]
    n_min = int((ytr < args.thr).sum())
    near = yva < args.thr
    res, first_model = {}, None
    print("\n=== Downstream GRU check (val engines are real & unseen) ===")
    for r in ratios:
        k = int(r * n_min)
        X = np.concatenate([Xtr, Xs[:k]]).astype(np.float32)
        y = np.concatenate([ytr, ys[:k]]).astype(np.float32)
        a, b = [], []
        for sd in range(args.ds_seeds):
            m = fit_regressor(X, y, args.rul_cap, args.ds_epochs, device, seed=sd)
            if r == 0.0 and sd == 0:
                first_model = m
            p = predict(m, Xva, args.rul_cap, device)
            a.append(float(np.sqrt(np.mean((p - yva) ** 2))))
            b.append(float(np.sqrt(np.mean((p[near] - yva[near]) ** 2))))
        res[str(r)] = dict(rmse_all=(float(np.mean(a)), float(np.std(a))),
                           rmse_near_failure=(float(np.mean(b)), float(np.std(b))))
        print(f"synth ratio {r:>3}x | RMSE all {np.mean(a):6.2f} +- {np.std(a):.2f} | "
              f"RMSE near-failure {np.mean(b):6.2f} +- {np.std(b):.2f}")
    # label-consistency: does a model trained on REAL data agree with the conditioning RUL?
    p = predict(first_model, Xs, args.rul_cap, device)
    mae = float(np.mean(np.abs(p - ys)))
    print(f"label consistency: real-trained GRU vs conditioning RUL on synthetic windows, MAE = {mae:.2f} cycles")
    res["label_consistency_mae"] = mae
    return res


# ----------------------------------------------------------------------------------------
# 8. Main
# ----------------------------------------------------------------------------------------
def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--train_file", help="raw C-MAPSS train_FDxxx.txt")
    p.add_argument("--npz", help="preprocessed windows: X (N,L,F), y (N,), unit (N,)")
    p.add_argument("--out_dir", default="diffusion_out")
    p.add_argument("--ckpt", help="skip training and load this checkpoint")
    p.add_argument("--drop_sensors", type=int, nargs="*", default=[1, 5, 6, 10, 16, 18, 19])
    p.add_argument("--use_settings", action="store_true")
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--rul_cap", type=float, default=125.0)
    p.add_argument("--thr", type=float, default=30.0, help="RUL below this = near-failure (minority)")
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--p_uncond", type=float, default=0.1)
    p.add_argument("--minority_weight", type=float, default=3.0)
    p.add_argument("--eval_every", type=int, default=5)
    p.add_argument("--ddim_steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=2.0)
    p.add_argument("--synth_ratio", type=float, default=1.0, help="n_synth = ratio * n_real_minority")
    p.add_argument("--downstream", action="store_true")
    p.add_argument("--ds_epochs", type=int, default=20)
    p.add_argument("--ds_seeds", type=int, default=3)
    p.add_argument("--denoise", action="store_true")
    p.add_argument("--denoise_t", type=int, default=100)
    a = p.parse_args()
    if not a.train_file and not a.npz:
        p.error("give --train_file or --npz")
    return a


def main():
    args = parse()
    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    if device.type == "cpu":
        print("WARNING: CPU only -- training will be slow. Use a GPU (e.g. free Colab/Kaggle T4).")

    data = prepare_data(args)
    scaler = MinMax().fit(data["Xtr"])                          # TRAIN statistics only
    Xtr, Xva = scaler.transform(data["Xtr"]), scaler.transform(data["Xva"])
    ytr, yva = data["ytr"], data["yva"]
    L, Fdim = Xtr.shape[1], Xtr.shape[2]
    cfg = dict(n_feat=Fdim, seq_len=L, d_model=args.d_model, depth=args.depth, heads=args.heads)

    if args.ckpt:
        model, scaler, ck = load_ckpt(args.ckpt, device)
        Xtr, Xva = scaler.transform(data["Xtr"]), scaler.transform(data["Xva"])
        print("loaded checkpoint", args.ckpt)
    else:
        model = train_model(args, Xtr, ytr, Xva, yva, device, cfg, data["feat_names"], scaler)
    diff = GaussianDiffusion(args.T, device)

    # ---- generate synthetic near-failure windows
    n_min = int((ytr < args.thr).sum())
    ratio = 2.0 if args.downstream else args.synth_ratio
    n_gen = int(ratio * n_min)
    print(f"\ngenerating {n_gen} synthetic windows (RUL in [0,{args.thr}), "
          f"DDIM {args.ddim_steps} steps, guidance {args.guidance}) ...")
    Xs, ys = generate(diff, model, n_gen, L, Fdim, args.rul_cap, args.thr, device,
                      args.ddim_steps, args.guidance)
    np.savez(os.path.join(args.out_dir, "synthetic_windows.npz"),
             X=scaler.inverse(Xs), y=ys, X_scaled=Xs,
             lo=scaler.lo, hi=scaler.hi, feat_names=np.array(data["feat_names"]))
    print("saved", os.path.join(args.out_dir, "synthetic_windows.npz"),
          "(X is in the ORIGINAL feature scale; X_scaled is in [-1,1])")

    # ---- validate
    real_min = Xtr[ytr < args.thr]
    report = validate_synthetic(real_min, Xs, data["feat_names"], args.out_dir)

    # ---- downstream
    if args.downstream:
        report["downstream"] = downstream_ablation(args, Xtr, ytr, Xva, yva, Xs, ys, device)

    # ---- denoise real windows (train + val). Apply the SAME step to test inputs if you use it!
    if args.denoise:
        print(f"\ndenoising real windows with t*={args.denoise_t} ...")
        Xtr_d = denoise_array(diff, model, Xtr, ytr, args.rul_cap, device, args.denoise_t)
        Xva_d = denoise_array(diff, model, Xva, yva, args.rul_cap, device, args.denoise_t)
        np.savez(os.path.join(args.out_dir, "denoised_windows.npz"),
                 Xtr=scaler.inverse(Xtr_d), ytr=ytr, Xva=scaler.inverse(Xva_d), yva=yva)
        print("mean abs change after denoising (scaled space):",
              float(np.abs(Xtr_d - Xtr).mean()))

    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("\nDone. Outputs in", args.out_dir)


if __name__ == "__main__":
    main()