"""
train_diffusion.py -- Diffusion Transformer stage of the project (v2).

Pipeline (run it once PER DATASET: C-MAPSS and the Industrial IoT dataset):
  1. load + window the data (window = the LONGEST window you will ever need, default 64;
     the short-window branch just uses the LAST `short_window` steps of each window)
  2. split by engine/run, scale with TRAIN statistics only
  3. cheap regime score g0 (moving-average smoothing) -> used as a CONDITION for the generator
  4. train the conditional DiT (conditions: RUL and regime g; both can be dropped -> unconditional)
  5. DENOISE all real windows with the trained model (unconditional, so it also works on test
     windows where RUL is unknown) and recompute the regime score g on the denoised windows
  6. ROUTER: thresholds on g -> each window goes to the short branch, long branch, or both
  7. GENERATE synthetic near-failure windows with a target (RUL, regime); measure the regime of
     what was actually generated and route it with the same thresholds
  8. validate everything, export branch_short.npz / branch_long.npz for the two TFT branches

Examples
  # C-MAPSS FD001, full run on GPU
  python train_diffusion.py --source cmapss --path train_FD001.txt --out_dir out_fd001 --downstream
  # smoke test with only 2 engines (no validation split possible)
  python train_diffusion.py --source cmapss --path train_FD001.txt --max_units 2 --val_frac 0 --epochs 3 --out_dir smoke
  # generic CSV with a failure flag column (Industrial IoT dataset: adapt the column names!)
  python train_diffusion.py --source csv --path iot.csv --unit_col machine_id --time_col timestamp \
         --fail_col failure --window 64 --out_dir out_iot
  # your friend's windows
  python train_diffusion.py --source npz --path my_windows.npz --out_dir out_npz
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset, WeightedRandomSampler

import pdm_utils as U
from diffusion_core import DiT1D, Diffusion, EMA
# reused from v1 (keep diffusion_rul.py in the same folder)
from diffusion_rul import MinMax, validate_synthetic, downstream_ablation, set_seed


# ----------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------
def load_windows(args):
    if args.source == "npz":
        d = np.load(args.path)
        X, y, unit = d["X"].astype(np.float32), d["y"].astype(np.float32), d["unit"]
        feats = [f"f{i}" for i in range(X.shape[2])]
    elif args.source == "cmapss":
        df = U.load_cmapss(args.path)
        drop = {f"s{i}" for i in args.drop_sensors}
        feats = [c for c in U.CMAPSS_COLS[5:] if c not in drop]
        if args.use_settings:
            feats = ["set1", "set2", "set3"] + feats
        print("Per-feature std (look for near-constant columns to drop):")
        print(df[feats].std().round(4).to_string())
        X, y, unit = U.make_windows(df, feats, args.window, args.rul_cap, args.stride, "unit", "cycle")
    else:
        import pandas as pd
        df = pd.read_csv(args.path, sep=args.sep)
        time_col = args.time_col
        if time_col is None:
            df["_t"] = np.arange(len(df))
            time_col = "_t"
        if args.fail_col:
            df = U.add_rul_from_failure(df, args.unit_col, time_col, args.fail_col)
            unit_col, rul_col = "run_id", "rul"
        else:
            unit_col, rul_col = args.unit_col, args.rul_col
            if unit_col is None:
                df["_unit"] = 0
                unit_col = "_unit"
        excl = {args.unit_col, args.time_col, args.fail_col, args.rul_col, "run_id", "rul", "_t", "_unit"}
        feats = args.feature_cols or [c for c in df.select_dtypes("number").columns if c not in excl]
        print("features used:", feats)
        X, y, unit = U.make_windows(df, feats, args.window, args.rul_cap, args.stride,
                                    unit_col, time_col, rul_col)
    if args.max_units > 0:
        keep = np.isin(unit, np.unique(unit)[:args.max_units])
        X, y, unit = X[keep], y[keep], unit[keep]
    return X, y, unit, feats


def regime_of(X, args, floor):
    """Cheap regime score: light moving-average smoothing, then polynomial-trend R^2."""
    return U.regime_score(U.smooth_ma(X, args.smooth_k), args.poly_deg, floor)


# ----------------------------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------------------------
def make_ds(X, y, g, valid, cap):
    return TensorDataset(torch.from_numpy(X), torch.from_numpy((y / cap).astype(np.float32)),
                         torch.from_numpy(np.nan_to_num(g, nan=0.5).astype(np.float32)),
                         torch.from_numpy(valid))


@torch.no_grad()
def val_loss(diff, model, loader, device, p_drop):
    model.eval()
    tot, n = 0.0, 0
    with torch.random.fork_rng():
        torch.manual_seed(123)                          # same t / noise each time -> comparable
        for batch in loader:
            xb, rb, gb, vb = [t.to(device) for t in batch]
            tot += diff.loss(model, xb, rb, gb, vb, p_drop).item() * len(xb)
            n += len(xb)
    return tot / n


def save_ckpt(path, model, cfg, feats, scaler, args):
    torch.save(dict(state=model.state_dict(), cfg=cfg, feat=feats, lo=scaler.lo.tolist(),
                    hi=scaler.hi.tolist(), T=args.T, schedule=args.schedule), path)


def load_ckpt(path, device):
    ck = torch.load(path, map_location=device)
    model = DiT1D(**ck["cfg"]).to(device)
    model.load_state_dict(ck["state"])
    model.eval()
    return model, MinMax(np.array(ck["lo"], np.float32), np.array(ck["hi"], np.float32))


def train_model(args, tr, va, device, cfg, feats, scaler):
    Xtr, ytr, g_tr, v_tr = tr
    model = DiT1D(**cfg).to(device)
    ema = EMA(model, args.ema)
    diff = Diffusion(args.T, args.schedule, device, args.min_snr)
    print(f"DiT parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f} M")

    w = np.where(ytr < args.thr, args.minority_weight, 1.0)         # oversample near-failure windows
    sampler = WeightedRandomSampler(torch.from_numpy(w).double(), num_samples=len(w), replacement=True)
    bs = min(args.batch, len(Xtr))
    dl = DataLoader(make_ds(Xtr, ytr, g_tr, v_tr, args.rul_cap), batch_size=bs, sampler=sampler, drop_last=True)
    dl_va = None
    if len(va[0]):
        dl_va = DataLoader(make_ds(*va, args.rul_cap), batch_size=512)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    total = args.epochs * len(dl)
    warm = max(1, min(500, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * (0.05 + 0.95 * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total)))))

    ckpt_path = os.path.join(args.out_dir, "dit_ema.pt")
    best, log, t0 = float("inf"), [], time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        run = 0.0
        for batch in dl:
            xb, rb, gb, vb = [t.to(device) for t in batch]
            loss = diff.loss(model, xb, rb, gb, vb, args.p_drop)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update(model)
            run += loss.item()
        if ep % args.eval_every == 0 or ep == args.epochs:
            vl = val_loss(diff, ema.shadow, dl_va, device, args.p_drop) if dl_va else float("nan")
            log.append(dict(epoch=ep, train=run / len(dl), val_ema=vl))
            print(f"epoch {ep:4d}/{args.epochs} | train {run / len(dl):.4f} | val(EMA) {vl:.4f} | {time.time() - t0:.0f}s")
            if dl_va is None or vl < best:                           # no val set -> keep the latest
                best = vl
                save_ckpt(ckpt_path, ema.shadow, cfg, feats, scaler, args)
    with open(os.path.join(args.out_dir, "train_log.json"), "w") as f:
        json.dump(log, f, indent=1)
    return load_ckpt(ckpt_path, device)[0]


# ----------------------------------------------------------------------------------------
# Denoising, generation
# ----------------------------------------------------------------------------------------
@torch.no_grad()
def denoise_all(diff, model, X, device, t_star, steps, bs=512, seed=0):
    if len(X) == 0:
        return X.copy()
    torch.manual_seed(seed)
    out = []
    for i in range(0, len(X), bs):
        x = torch.from_numpy(X[i:i + bs]).to(device)
        out.append(diff.denoise(model, x, t_star=t_star, steps=steps).cpu())
    return torch.cat(out).numpy().astype(np.float32)


def sample_conditions(rul_pool, g_pool, n, mode, rng):
    """Draw (RUL, regime) PAIRS from real near-failure windows so their joint structure is kept."""
    if mode == "balanced":                                   # half from the smoother, half from the less smooth side
        med = np.median(g_pool)
        lo_i, hi_i = np.flatnonzero(g_pool <= med), np.flatnonzero(g_pool > med)
        if len(lo_i) and len(hi_i):
            idx = np.where(rng.rand(n) < 0.5, rng.choice(lo_i, n), rng.choice(hi_i, n))
        else:
            idx = rng.randint(len(g_pool), size=n)
    else:
        idx = rng.randint(len(g_pool), size=n)
    r = np.clip(rul_pool[idx] + rng.uniform(-0.5, 0.5, n), 0, None)
    return r.astype(np.float32), g_pool[idx].astype(np.float32)


@torch.no_grad()
def generate(diff, model, rul, g, shape_LF, device, args, use_reg, bs=512, seed=0):
    torch.manual_seed(seed)
    out = []
    for i in range(0, len(rul), bs):
        r = torch.from_numpy((rul[i:i + bs] / args.rul_cap).astype(np.float32)).to(device)
        gg = torch.from_numpy(g[i:i + bs].astype(np.float32)).to(device)
        out.append(diff.sample(model, r, gg, (len(r),) + shape_LF, args.ddim_steps,
                               args.guidance, use_reg=use_reg).cpu())
    return torch.cat(out).numpy().astype(np.float32)


# ----------------------------------------------------------------------------------------
# Plot + export
# ----------------------------------------------------------------------------------------

def plot_regime(path, y_tr, g_tr, lo, hi,
                g_real_min, g_syn):

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(1, 2, figsize=(16, 7))

    rng = np.random.RandomState(0)

    i = rng.choice(
        len(y_tr),
        min(4000, len(y_tr)),
        replace=False
    )

    # GRAPH 1: Intelligent routing scatter plot

    ax[0].scatter(
        y_tr[i], g_tr[i],
        s=5, alpha=0.3,
        color="#4682B4",
        label="Real training windows"
    )

    ax[0].axhline(
        lo, color="red", ls="--",
        label=f"Short: g < {lo:.4f}"
    )

    ax[0].axhline(
        hi, color="green", ls="--",
        label=f"Long: g >= {hi:.4f}"
    )

    # Highlight routing regions
    ax[0].axhspan(0, lo, color="red", alpha=0.06)
    ax[0].axhspan(lo, hi, color="orange", alpha=0.12)
    ax[0].axhspan(hi, 1, color="green", alpha=0.06)

    ax[0].set_xlabel(
        "Remaining Useful Life (RUL) - Operating Cycles"
    )

    ax[0].set_ylabel(
        "Gradualness Score (g)"
    )

    ax[0].set_title(
        "Temporal Routing of Real Training Windows\n"
        "Each dot represents one sensor data window\n"
        "Thresholds determine the appropriate TFT branch",
        fontsize=12,
        pad=15
    )

    ax[0].legend(fontsize=9)

    ax[0].text(
        0.5, -0.22,
        "Below red: Short-window TFT (15 cycles)\n"
        "Between lines: Both TFT branches\n"
        "On or above green: Long-window TFT (30 cycles)\n"
        "Undefined scores go to both and are not plotted.",
        transform=ax[0].transAxes,
        ha="center",
        va="top",
        fontsize=10
    )

    # GRAPH 2: Real vs synthetic regime distribution

    bins = np.linspace(0, 1, 26)

    a = g_real_min[np.isfinite(g_real_min)]
    b = g_syn[np.isfinite(g_syn)]

    ax[1].hist(
        a, bins,
        alpha=0.5,
        density=True,
        color="#4682B4",
        label="Real near-failure data"
    )

    ax[1].hist(
        b, bins,
        alpha=0.5,
        density=True,
        color="#E99645",
        label="Synthetic near-failure data"
    )

    ax[1].axvline(
        lo, color="red", ls="--",
        label=f"Lower threshold: {lo:.4f}"
    )

    ax[1].axvline(
        hi, color="green", ls="--",
        label=f"Upper threshold: {hi:.4f}"
    )

    ax[1].set_xlabel("Gradualness Score (g)")
    ax[1].set_ylabel("Probability Density")

    ax[1].set_title(
        "Real vs Synthetic Regime Distribution\n"
        "Compares temporal patterns of original\n"
        "and diffusion-generated near-failure data",
        fontsize=12,
        pad=15
    )

    ax[1].legend(fontsize=9)

    ax[1].text(
        0.5, -0.22,
        "Blue: Original near-failure sensor data\n"
        "Orange: Artificial data generated by diffusion\n"
        "Overlap: Similar gradualness patterns\n"
        "Gaps: Differences in temporal characteristics",
        transform=ax[1].transAxes,
        ha="center",
        va="top",
        fontsize=10
    )

    for axis in ax:
        axis.grid(alpha=0.12)
        axis.set_axisbelow(True)
        axis.spines["top"].set_visible(False)
        axis.spines["right"].set_visible(False)

    fig.suptitle(
        "Gradualness-Based Intelligent Temporal Routing",
        fontsize=18,
        fontweight="bold"
    )

    plt.tight_layout(rect=[0, 0.13, 1, 0.92])

    plt.savefig(
        path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)



def export_branches(args, scaler, parts):
    """parts: dict with Xtr,ytr,btr,utr, Xva,yva,bva,uva, Xs,ys,bs  (all X scaled to [-1,1])."""
    for b, name, crop in ((0, "short", args.short_window), (1, "long", args.long_window)):
        keep_tr = np.ones(len(parts["Xtr"]), bool) if not args.route_real else \
            (parts["btr"] == b) | (parts["btr"] == 2)
        keep_s = (parts["bs"] == b) | (parts["bs"] == 2)
        X = np.concatenate([parts["Xtr"][keep_tr], parts["Xva"], parts["Xs"][keep_s]])
        sl = slice(-crop, None)
        np.savez(os.path.join(args.out_dir, f"branch_{name}.npz"),
                 X=scaler.inverse(X[:, sl, :]),
                 y=np.concatenate([parts["ytr"][keep_tr], parts["yva"], parts["ys"][keep_s]]),
                 is_synth=np.concatenate([np.zeros(keep_tr.sum() + len(parts["Xva"]), bool),
                                          np.ones(keep_s.sum(), bool)]),
                 split=np.concatenate([np.zeros(keep_tr.sum(), np.int8), np.ones(len(parts["Xva"]), np.int8),
                                       np.zeros(keep_s.sum(), np.int8)]),                  # 0 train, 1 val
                 route=np.concatenate([parts["btr"][keep_tr], parts["bva"], parts["bs"][keep_s]]),
                 unit=np.concatenate([parts["utr"][keep_tr], parts["uva"], np.full(keep_s.sum(), -1)]))
        print(f"exported branch_{name}.npz  (window length {min(crop, X.shape[1])}, "
              f"{int(keep_s.sum())} synthetic + {int(keep_tr.sum())} real train + {len(parts['Xva'])} val)")


# ----------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------
def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["cmapss", "csv", "npz"], required=True)
    p.add_argument("--path", required=True)
    p.add_argument("--out_dir", default="diffusion_out")
    p.add_argument("--ckpt", help="skip training, load this checkpoint")
    # csv / cmapss
    p.add_argument("--sep", default=",")
    p.add_argument("--unit_col")
    p.add_argument("--time_col")
    p.add_argument("--fail_col", help="1 = failure row; RUL is derived from it")
    p.add_argument("--rul_col", help="existing RUL column (alternative to --fail_col)")
    p.add_argument("--feature_cols", nargs="*")
    p.add_argument("--drop_sensors", type=int, nargs="*", default=[1, 5, 6, 10, 16, 18, 19])
    p.add_argument("--use_settings", action="store_true")
    p.add_argument("--max_units", type=int, default=0, help="debug: keep only the first N engines/runs")
    # windows
    p.add_argument("--window", type=int, default=64, help="generation window = longest lookback")
    p.add_argument("--short_window", type=int, default=30)
    p.add_argument("--long_window", type=int, default=0, help="0 = use the full window")
    p.add_argument("--stride", type=int, default=1)
    p.add_argument("--rul_cap", type=float, default=125.0)
    p.add_argument("--thr", type=float, default=30.0, help="RUL < thr = near-failure (minority)")
    p.add_argument("--val_frac", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=0)
    # model / diffusion
    p.add_argument("--d_model", type=int, default=128)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--T", type=int, default=1000)
    p.add_argument("--schedule", choices=["cosine", "linear"], default="cosine")
    p.add_argument("--min_snr", type=float, default=5.0, help="0 disables min-SNR weighting")
    p.add_argument("--epochs", type=int, default=150)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--p_drop", type=float, default=0.1)
    p.add_argument("--minority_weight", type=float, default=3.0)
    p.add_argument("--eval_every", type=int, default=5)
    # regime / router
    p.add_argument("--poly_deg", type=int, default=2)
    p.add_argument("--smooth_k", type=int, default=5)
    p.add_argument("--energy_q", type=float, default=0.15, help="windows below this energy quantile: g undefined")
    p.add_argument("--q_lo", type=float, default=0.35)
    p.add_argument("--q_hi", type=float, default=0.65)
    p.add_argument("--denoise_t", type=int, default=100)
    p.add_argument("--denoise_steps", type=int, default=10)
    # generation / checks / export
    p.add_argument("--ddim_steps", type=int, default=50)
    p.add_argument("--guidance", type=float, default=2.0)
    p.add_argument("--synth_ratio", type=float, default=1.0)
    p.add_argument("--regime_sampling", choices=["empirical", "balanced"], default="empirical")
    p.add_argument("--route_real", action="store_true",
                   help="also filter REAL windows by route (default: every real window goes to both branches)")
    p.add_argument("--downstream", action="store_true")
    p.add_argument("--ds_epochs", type=int, default=20)
    p.add_argument("--ds_seeds", type=int, default=3)
    a = p.parse_args()
    if a.long_window <= 0:
        a.long_window = a.window
    a.short_window = min(a.short_window, a.window)
    a.long_window = min(a.long_window, a.window)
    return a


def main():
    args = parse()
    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    if device.type == "cpu":
        print("WARNING: CPU only -- training will be slow. Use a GPU (free Colab / Kaggle T4).")

    # ---- data
    X, y, unit, feats = load_windows(args)
    tr_i, va_i = U.split_by_unit(unit, args.val_frac, args.seed)
    scaler = MinMax().fit(X[tr_i])                                  # TRAIN statistics only
    Xtr, ytr, utr = scaler.transform(X[tr_i]), y[tr_i], unit[tr_i]
    Xva, yva, uva = scaler.transform(X[va_i]), y[va_i], unit[va_i]
    L, Fd = Xtr.shape[1], Xtr.shape[2]
    n_min = int((ytr < args.thr).sum())
    print(f"windows: train={len(Xtr)} val={len(Xva)} | L={L} F={Fd} | near-failure in train: {n_min} "
          f"({100 * n_min / len(Xtr):.1f}%)")
    if n_min == 0:
        raise SystemExit("no near-failure windows in train; check --thr / --rul_cap / the data")

    # ---- cheap regime score g0 (condition for the generator)
    _, e0 = regime_of(Xtr, args, 0.0)
    floor0 = float(np.quantile(e0, args.energy_q))
    g0_tr, _ = regime_of(Xtr, args, floor0)
    g0_va, _ = regime_of(Xva, args, floor0) if len(Xva) else (np.zeros(0, np.float32), None)
    v_tr, v_va = np.isfinite(g0_tr), np.isfinite(g0_va)

    # ---- train / load
    cfg = dict(n_feat=Fd, seq_len=L, d=args.d_model, depth=args.depth, heads=args.heads)
    if args.ckpt:
        model, scaler = load_ckpt(args.ckpt, device)
        Xtr, Xva = scaler.transform(X[tr_i]), scaler.transform(X[va_i])    # scaler stored in the checkpoint
        g0_tr, _ = regime_of(Xtr, args, floor0)
        v_tr = np.isfinite(g0_tr)
        print("loaded", args.ckpt)
    else:
        model = train_model(args, (Xtr, ytr, g0_tr, v_tr), (Xva, yva, g0_va, v_va), device, cfg, feats, scaler)
    diff = Diffusion(args.T, args.schedule, device, args.min_snr)

    # ---- denoise real windows (unconditional) and compute the FINAL regime score
    print(f"\ndenoising real windows (t*={args.denoise_t}, {args.denoise_steps} DDIM steps, unconditional) ...")
    Xtr_d = denoise_all(diff, model, Xtr, device, args.denoise_t, args.denoise_steps)
    Xva_d = denoise_all(diff, model, Xva, device, args.denoise_t, args.denoise_steps)
    print(f"mean |change| from denoising (scaled units): {np.abs(Xtr_d - Xtr).mean():.4f}")
    _, e_d = U.regime_score(Xtr_d, args.poly_deg, 0.0)
    floor = float(np.quantile(e_d, args.energy_q))
    g_tr, _ = U.regime_score(Xtr_d, args.poly_deg, floor)
    g_va, _ = U.regime_score(Xva_d, args.poly_deg, floor) if len(Xva) else (np.zeros(0, np.float32), None)
    lo, hi = U.fit_thresholds(g_tr, args.q_lo, args.q_hi)
    b_tr, b_va = U.assign_branch(g_tr, lo, hi), U.assign_branch(g_va, lo, hi)

    # how much does diffusion denoising change the routing vs. plain smoothing?
    lo0, hi0 = U.fit_thresholds(g0_tr, args.q_lo, args.q_hi)
    b0_tr = U.assign_branch(g0_tr, lo0, hi0)
    flip = float((b0_tr != b_tr).mean())
    rc = U.rank_corr(g0_tr, g_tr)
    print(f"\nrouter thresholds: short if g < {lo:.3f}, long if g >= {hi:.3f}, else both")
    print(f"routing flips vs. smoothing-only score: {100 * flip:.1f}% of windows | rank corr(g0, g) = {rc:.3f}")
    print("\nTrain windows: regime / routing by RUL")
    print(U.regime_table(ytr, g_tr, b_tr))

    # ---- generate synthetic near-failure windows with target (RUL, regime)
    ratio = max(args.synth_ratio, 2.0) if (args.downstream and len(Xva)) else args.synth_ratio
    n_gen = int(ratio * n_min)
    pool = (ytr < args.thr) & v_tr
    use_reg = int(pool.sum()) >= 10
    rng = np.random.RandomState(args.seed)
    if use_reg:
        r_t, g_t = sample_conditions(ytr[pool], g0_tr[pool], n_gen, args.regime_sampling, rng)
    else:
        print("WARNING: too few near-failure windows with a defined regime; generating with RUL condition only")
        r_t = np.clip(ytr[ytr < args.thr][rng.randint(n_min, size=n_gen)] + rng.uniform(-.5, .5, n_gen), 0, None).astype(np.float32)
        g_t = np.full(n_gen, 0.5, np.float32)
    print(f"\ngenerating {n_gen} synthetic windows (DDIM {args.ddim_steps} steps, guidance {args.guidance}) ...")
    Xs = generate(diff, model, r_t, g_t, (L, Fd), device, args, use_reg)
    g_s, _ = U.regime_score(Xs, args.poly_deg, floor)
    b_s = U.assign_branch(g_s, lo, hi)
    consist = U.rank_corr(g_t, g_s)
    print(f"regime consistency: rank corr(target g0, measured g of generated window) = {consist:.3f} "
          f"({'conditioning works' if consist > 0.3 else 'weak: train longer / more data / raise guidance'})")
    print("synthetic routing: " + ", ".join(f"{U.BRANCH_NAMES[k]} {100 * (b_s == k).mean():.1f}%" for k in (0, 1, 2)))

    # ---- validation of the synthetic data
    real_min = Xtr[ytr < args.thr]
    report = validate_synthetic(real_min, Xs, feats, args.out_dir)
    report.update(regime_consistency=consist, routing_flip_vs_smoothing=flip, rank_corr_g0_g=rc,
                  denoise_mean_abs_change=float(np.abs(Xtr_d - Xtr).mean()),
                  thresholds=dict(lo=lo, hi=hi))
    plot_regime(os.path.join(args.out_dir, "regime_routing.png"), ytr, g_tr, lo, hi,
                g_tr[ytr < args.thr], g_s)
    if args.downstream and len(Xva):
        report["downstream"] = downstream_ablation(args, Xtr, ytr, Xva, yva, Xs, r_t, device)

    # ---- save everything the TFT stage needs
    router = dict(poly_deg=args.poly_deg, smooth_k=args.smooth_k, energy_floor_denoised=floor,
                  lo=lo, hi=hi, q_lo=args.q_lo, q_hi=args.q_hi, window=L,
                  short_window=args.short_window, long_window=args.long_window,
                  denoise_t=args.denoise_t, denoise_steps=args.denoise_steps,
                  branches={"0": "short", "1": "long", "2": "both"}, features=feats,
                  scaler_lo=scaler.lo.tolist(), scaler_hi=scaler.hi.tolist(),
                  usage="test window -> scale -> denoise (unconditional) -> regime_score -> assign_branch")
    with open(os.path.join(args.out_dir, "router.json"), "w") as f:
        json.dump(router, f, indent=1)
    np.savez(os.path.join(args.out_dir, "synthetic_windows.npz"), X=scaler.inverse(Xs), y=r_t,
             g_target=g_t, g_measured=g_s, branch=b_s, feat_names=np.array(feats))
    np.savez(os.path.join(args.out_dir, "denoised_real_windows.npz"), Xtr=scaler.inverse(Xtr_d), ytr=ytr,
             g_tr=g_tr, branch_tr=b_tr, Xva=scaler.inverse(Xva_d), yva=yva, g_va=g_va, branch_va=b_va)
    export_branches(args, scaler, dict(Xtr=Xtr, ytr=ytr, btr=b_tr, utr=utr, Xva=Xva, yva=yva, bva=b_va,
                                       uva=uva, Xs=Xs, ys=r_t, bs=b_s))
    with open(os.path.join(args.out_dir, "report.json"), "w") as f:
        json.dump(report, f, indent=1)
    print("\nDone. Outputs in", args.out_dir)


if __name__ == "__main__":
    main()