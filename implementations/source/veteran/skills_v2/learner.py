"""Array equivalent of the frozen chronological residual learner."""

import numpy as np
import pandas as pd
from veteran.validation.snapshot import require


def fit(g, cols, ref, plan, weight=None, shuffle=False):
    out = g[ref].to_numpy(float).copy()
    raw = g[cols].to_numpy(float)
    yr = g.season.to_numpy()
    cutoff = g.cutoff.to_numpy(dtype="datetime64[ns]")
    label = g.label_at.to_numpy(dtype="datetime64[ns]")
    valid = np.isfinite(raw).any(axis=1) & ~g.released.to_numpy(bool)
    end = np.full(len(g), np.datetime64("NaT"), dtype="datetime64[ns]")
    w = np.ones(len(g)) if weight is None else g[weight].to_numpy(float)
    residual = g.actual.to_numpy() - out
    for y in np.unique(yr):
        train = (yr < y) & (label < cutoff[yr == y].min()) & valid
        use = (yr == y) & valid
        keep = np.isfinite(raw[train]).sum(0) >= plan["min_train"]
        if not keep.any() or not use.any():
            continue
        a = raw[:, keep]
        sd = np.nanstd(a[train], axis=0, ddof=1)
        active = sd > 1e-10
        if not active.any():
            continue
        a = a[:, active]
        use &= np.isfinite(a).any(1)
        z = np.nan_to_num(((a - np.nanmean(a[train], axis=0)) / sd[active]).clip(-4, 4))
        x = z[train]
        if shuffle:
            rng = np.random.default_rng(plan["seed"] + int(y))
            for season in np.unique(yr[train]):
                idx = np.flatnonzero(yr[train] == season)
                x[idx] = x[rng.permutation(idx)]
        t = x.T * (w[train] / w[train].mean())
        beta = np.linalg.solve(
            t @ x + np.eye(x.shape[1]) * plan["regularization"] * len(x),
            t @ residual[train],
        )
        out[use] += z[use] @ beta
        end[use] = label[train].max()
    require(not (end >= cutoff).any(), "future label")
    return out, ~np.isnat(end), pd.Series(pd.to_datetime(end, utc=True))
