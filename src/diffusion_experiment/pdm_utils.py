"""
pdm_utils.py -- numpy/pandas helpers (NO torch): data loading, windowing, splitting,
and the short-window / long-window ROUTING score.

Routing idea
------------
Short-window TFT  -> windows whose (denoised) sensor curves contain abrupt / non-smooth structure.
Long-window  TFT  -> windows whose (denoised) sensor curves are a smooth, gradual drift.

"Gradualness" g of a window = pooled R^2 of a low-order (quadratic) polynomial fit over the
whole window, pooled over all sensors (weighted by each sensor's variance in the window):
    g close to 1 : curve is explained by a smooth trend            -> long-window branch
    g low        : much of the variation is NOT a smooth trend     -> short-window branch
    energy tiny  : window is flat, g is meaningless                -> 'both' (ambiguous)
Measuring g on RAW windows is unreliable because sensor noise looks like 'abrupt' structure;
that is exactly why the diffusion model denoises the windows first.
"""
import numpy as np

CMAPSS_COLS = ["unit", "cycle", "set1", "set2", "set3"] + [f"s{i}" for i in range(1, 22)]
BRANCH_NAMES = {0: "short", 1: "long", 2: "both"}


# ----------------------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------------------
def load_cmapss(path):
    import pandas as pd
    return pd.read_csv(path, sep=r"\s+", header=None, names=CMAPSS_COLS)


def add_rul_from_failure(df, unit_col, time_col, fail_col):
    """For generic CSVs that only have a failure flag (1 = failure at this row).
    RUL of a row = number of rows until the next failure row of the same machine.
    Each run between failures becomes its own 'run_id' (so windows never cross a failure).
    Rows after the last failure of a machine have no defined RUL and are dropped."""
    if unit_col is None:
        df = df.copy()
        df["_unit"] = 0
        unit_col = "_unit"
    df = df.sort_values([unit_col, time_col]).reset_index(drop=True)
    fail = (df[fail_col].to_numpy() > 0)
    rul = np.full(len(df), np.nan, dtype=np.float32)
    run = np.zeros(len(df), dtype=np.int64)
    counter = 0
    for _, idx in df.groupby(unit_col).indices.items():
        f = fail[idx]
        pos = np.arange(len(idx))
        seg = np.concatenate([[0], np.cumsum(f)[:-1]])          # new run starts AFTER a failure row
        run[idx] = counter + seg
        counter += int(f.sum()) + 1
        fi = np.flatnonzero(f)
        if len(fi) == 0:
            continue
        k = np.searchsorted(fi, pos, side="left")
        ok = k < len(fi)
        rul[idx[ok]] = fi[k[ok]] - pos[ok]
    return df.assign(run_id=run, rul=rul).dropna(subset=["rul"])


def make_windows(df, feat_cols, L, cap, stride=1, unit_col="unit", time_col="cycle", rul_col=None):
    """Sliding windows per unit. Label = RUL (capped) at the LAST step of the window.
    rul_col=None -> RUL is (rows until the unit's last row), i.e. run-to-failure data."""
    X, y, unit = [], [], []
    for u, g in df.groupby(unit_col):
        g = g.sort_values(time_col)
        n = len(g)
        if n < L:
            continue
        vals = g[feat_cols].to_numpy(dtype=np.float32)
        rul = np.arange(n)[::-1] if rul_col is None else g[rul_col].to_numpy()
        rul = np.minimum(rul, cap).astype(np.float32)
        w = np.lib.stride_tricks.sliding_window_view(vals, L, axis=0)[::stride]   # (m, F, L)
        X.append(np.ascontiguousarray(w.transpose(0, 2, 1)))                      # (m, L, F)
        y.append(rul[L - 1:][::stride])
        unit.append(np.full(len(w), u))
    if not X:
        raise ValueError(f"no unit has >= {L} rows; lower --window")
    X = np.concatenate(X)
    if not np.isfinite(X).all():
        raise ValueError("NaN/inf in features: fill or drop missing values first")
    return X, np.concatenate(y), np.concatenate(unit)


def split_by_unit(unit, val_frac, seed=0, min_units=5):
    """Split by engine / run so no engine appears in both train and val."""
    units = np.unique(unit)
    if val_frac <= 0 or len(units) < min_units:
        if val_frac > 0:
            print(f"WARNING: only {len(units)} engines/runs -> no validation split (val_frac set to 0). "
                  f"Fine for a smoke test, not for real results.")
        return np.arange(len(unit)), np.array([], dtype=np.int64)
    units = np.random.RandomState(seed).permutation(units)
    n_val = max(1, int(round(val_frac * len(units))))
    is_val = np.isin(unit, units[:n_val])
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


# ----------------------------------------------------------------------------------------
# Regime (gradualness) score and router
# ----------------------------------------------------------------------------------------
def smooth_ma(X, k=5):
    """Moving average along time (edge padded). X: (N, L, F). Cheap, non-diffusion denoiser."""
    if k <= 1:
        return X
    pad = k // 2
    Xp = np.pad(X.astype(np.float64), ((0, 0), (pad, k - 1 - pad), (0, 0)), mode="edge")
    c = np.cumsum(np.pad(Xp, ((0, 0), (1, 0), (0, 0))), axis=1)
    return ((c[:, k:] - c[:, :-k]) / k).astype(X.dtype)


def _poly_projection(L, deg):
    t = np.linspace(-1, 1, L)
    V = np.vander(t, deg + 1, increasing=True)
    return V @ np.linalg.pinv(V)                                   # (L, L) projection matrix


def regime_score(X, deg=2, energy_floor=0.0, chunk=4096):
    """Returns (g, energy). g in [0,1] (NaN where energy < energy_floor).
    energy = mean within-window variance (over time and sensors)."""
    N, L, Fd = X.shape
    H = _poly_projection(L, deg)
    g = np.empty(N, dtype=np.float32)
    energy = np.empty(N, dtype=np.float32)
    for i in range(0, N, chunk):
        x = X[i:i + chunk].astype(np.float64)
        fit = np.einsum("ij,njf->nif", H, x)
        ss_res = ((x - fit) ** 2).sum(1)                            # (n, F)
        ss_tot = ((x - x.mean(1, keepdims=True)) ** 2).sum(1)
        tot = ss_tot.sum(1)
        energy[i:i + chunk] = tot / (L * Fd)
        g[i:i + chunk] = np.clip(1 - ss_res.sum(1) / np.maximum(tot, 1e-12), 0, 1)
    g = np.where(energy < energy_floor, np.nan, g).astype(np.float32)
    return g, energy


def fit_thresholds(g, q_lo=0.35, q_hi=0.65):
    m = np.isfinite(g)
    return float(np.quantile(g[m], q_lo)), float(np.quantile(g[m], q_hi))


def assign_branch(g, lo, hi):
    """0 = short window (g < lo), 1 = long window (g >= hi), 2 = both (middle band or undefined g)."""
    b = np.full(len(g), 2, dtype=np.int8)
    ok = np.isfinite(g)
    b[ok & (g < lo)] = 0
    b[ok & (g >= hi)] = 1
    return b


def calibrate_router(g, err_short, err_long, n_grid=49):
    """DATA-DRIVEN threshold, to run once both TFT branches are trained.
    g: gradualness of VALIDATION windows; err_*: per-window squared error of each branch.
    Picks tau so that 'g < tau -> short branch, else long branch' minimises the mean error."""
    m = np.isfinite(g)
    g, es, el = g[m], err_short[m], err_long[m]
    taus = np.quantile(g, np.linspace(0.02, 0.98, n_grid))
    curve = [float(np.where(g < t, es, el).mean()) for t in taus]
    i = int(np.argmin(curve))
    return dict(tau=float(taus[i]), routed_mse=curve[i], short_only_mse=float(es.mean()),
                long_only_mse=float(el.mean()), oracle_mse=float(np.minimum(es, el).mean()))


def rank_corr(a, b):
    m = np.isfinite(a) & np.isfinite(b)
    if m.sum() < 3:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a[m])), np.argsort(np.argsort(b[m]))
    return float(np.corrcoef(ra, rb)[0, 1])


def regime_table(y, g, branch, edges=(0, 30, 60, 90, 126)):
    """Printable summary: how the score / routing varies with RUL."""
    lines = ["RUL bin     |   n    | mean g | %short | %long | %both"]
    for a, b in zip(edges[:-1], edges[1:]):
        m = (y >= a) & (y < b)
        if m.sum() == 0:
            continue
        gm = np.nanmean(g[m]) if np.isfinite(g[m]).any() else float("nan")
        br = branch[m]
        lines.append(f"{a:3d}-{b - 1:<3d}     | {m.sum():6d} | {gm:6.3f} | "
                     f"{100 * (br == 0).mean():5.1f}  | {100 * (br == 1).mean():5.1f} | {100 * (br == 2).mean():5.1f}")
    return "\n".join(lines)
