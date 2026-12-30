"""Spatial shot diagnostics and controlled reconstruction challenge."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from .base import read, save, csv, B, ROOT, L
import pickle


def weights(cost, balanced=True):
    a = np.exp(-cost.clip(0, 60))
    if balanced:
        for _ in range(60):
            a /= a.sum(1, keepdims=True)
            a /= a.sum(2, keepdims=True)
    return a / a.sum(2, keepdims=True)


def gap(x):
    return np.linalg.norm(x[:, :5, None] - x[:, None, 5:], axis=3)


def homography(x, H):
    a = np.c_[x, np.ones(len(x))] @ H.T
    if np.any(abs(a[:, 2]) < 1e-8):
        raise ValueError("singular projection")
    y = a[:, :2] / a[:, 2, None]
    jac = (H[None, :2, :2] - y[:, :, None] * H[None, 2, :2]) / a[:, 2, None, None]
    return y, jac


def track(z, robust):
    # independent constant acceleration axes, batch parallel trajectories
    n, m = z.shape
    F = np.array([[1, 0.5, 0.125], [0, 1, 0.5], [0, 0, 1]])
    Q = np.diag([0.08, 1.0, 3.0])
    v = np.zeros((m, 3))
    v[:, 0] = z[0]
    C = np.tile(np.diag([1.0, 25.0, 16.0]), (m, 1, 1))
    hist = [v]
    cov = [C]
    for obs in z[1:]:
        u = v @ F.T
        p = F @ C @ F.T + Q
        e = obs - u[:, 0]
        s = p[:, 0, 0] + 1
        if robust:
            s = s + np.maximum(0, np.nan_to_num(e) ** 2 / 6 - s)
        gain = p[:, :, 0] / s[:, None]
        gain[~np.isfinite(e)] = 0
        v = u + gain * np.nan_to_num(e)[:, None]
        C = p - gain[:, :, None] * p[:, None, 0]
        hist.append(v)
        cov.append(C)
    smooth = np.array(hist)
    for i in reversed(range(n - 1)):
        k = cov[i] @ F.T @ np.linalg.inv(F @ cov[i] @ F.T + Q)
        smooth[i] += np.einsum("nij,nj->ni", k, smooth[i + 1] - hist[i] @ F.T)
    return np.array(hist)[:, :, 0], smooth[:, :, 0]


def challenge():
    rng = np.random.default_rng(11422)
    rows = []
    for path in sorted((ROOT / "var/court/frames").glob("*.npz"))[::10]:
        with np.load(path) as f:
            x = f["xy"]
            ids = f["ids"]
            t = f["clock"]
        ok = (
            (np.diff(t[:, 1]) < 0)
            & (np.diff(t[:, 1]) >= -0.7)
            & (t[1:, 0] == t[:-1, 0])
            & (ids[1:] == ids[:-1]).all((1, 2))
        )
        ix = np.where(np.convolve(ok.astype(int), np.ones(11), "valid") == 11)[0][::15]
        if not len(ix):
            continue
        ref = x[ix[:, None] + np.arange(12)].transpose(1, 0, 2, 3).reshape(12, -1)
        z = ref + rng.normal(size=ref.shape)
        z[4:6, ::3] = np.nan
        z[8, ::5] += 15
        for k, robust in [("filter", False), ("robust", True)]:
            for label, p in zip([k, k + "RTS"], track(z, robust)):
                d = np.linalg.norm((p - ref).reshape(-1, 2), axis=1)
                rows.append(
                    [
                        path.stem,
                        label,
                        len(d),
                        np.mean(d),
                        np.sqrt(np.mean(d**2)),
                        np.quantile(d, 0.95),
                    ]
                )
    csv(
        pd.DataFrame(rows, columns="game_id model n mae rmse p95".split()),
        "reconstruction",
    )


def run():
    challenge()
    g = read("coords").dropna(subset=["distance"]).reset_index(drop=True)
    x = g[[f"x{i}" for i in range(20)]].values.reshape(-1, 10, 2)
    prev = g[[f"p{i}" for i in range(20)]].values.reshape(-1, 10, 2)
    d = gap(x)
    p = gap(prev)
    cost = d / 3 + np.abs(d - p) / g.dt.values[:, None, None] / 8
    w = weights(cost)
    r = weights(cost, False)
    h = weights(cost - np.log(weights(p / 3) + 1e-8) * 0.8)
    idx = np.arange(len(g)), g.actorix.values
    s = d[idx]
    g["nearest"] = s.min(1)
    g["uniform"] = s.mean(1)
    g["closest"] = np.partition(s, 1)[:, 1]
    g["crowd"] = (s < 6).sum(1)
    g["switch"] = (s.argmin(1) != p[idx].argmin(1)).astype(float)
    g["closing"] = ((p[idx] - s) / g.dt.values[:, None]).mean(1)
    for name, a in [("balanced", w), ("relaxed", r), ("sticky", h)]:
        u = a[idx]
        g[name] = (s * u).sum(1)
        g[name + "H"] = -(u * np.log(u.clip(1e-12))).sum(1) / np.log(5)
    g["defender"] = g[L[5:]].values[np.arange(len(g)), h[idx].argmax(1)]
    g["entropy"] = g.stickyH
    g["target"] = (g.points > 0).astype(int)
    g["distance2"] = g.distance**2
    g["distance3"] = g.distance * g.three.astype(float)
    g["shuffled"] = g.groupby("season").sticky.transform(
        lambda a: a.sample(frac=1, random_state=11401).values
    )
    saved = []
    rows = []
    ent = []
    rng = np.random.default_rng(11401)
    for arm in ["full", "strict"]:
        f = g[g.trusted] if arm == "strict" else g
        t = f[f.season == 2016]
        z = f[f.season == 2026].copy()
        base = ["distance", "distance2", "distance3", "rim", "three"]
        for k, cols in [
            ("location", []),
            ("uniform", ["uniform"]),
            ("nearest", ["nearest"]),
            ("balanced", ["balanced", "balancedH"]),
            ("relaxed", ["relaxed", "relaxedH"]),
            ("sticky", ["sticky", "stickyH"]),
            (
                "all",
                [
                    "sticky",
                    "stickyH",
                    "nearest",
                    "closest",
                    "crowd",
                    "switch",
                    "closing",
                ],
            ),
            ("shuffle", ["shuffled"]),
        ]:
            sc = StandardScaler()
            reg = LogisticRegression(C=0.1, max_iter=500).fit(
                sc.fit_transform(t[base + cols]), t.target
            )
            z[k + "P"] = reg.predict_proba(sc.transform(z[base + cols]))[:, 1]
            with open(B / f"shot_{arm}_{k}.pkl", "wb") as handle:
                pickle.dump((sc, reg), handle)
            y = z.target
            prob = z[k + "P"]
            loss = (y - prob) ** 2
            u = (
                pd.DataFrame(dict(game=z.game_id, n=1, d=loss - (y - z.locationP) ** 2))
                .groupby("game")
                .sum()
            )
            b = rng.multinomial(len(u), np.ones(len(u)) / len(u), 10000) @ u.values
            rows.append(
                [
                    arm,
                    k,
                    len(t),
                    len(z),
                    len(u),
                    loss.mean(),
                    -np.log(np.where(y, prob, 1 - prob)).mean(),
                    prob.mean() - y.mean(),
                    *np.quantile(b[:, 1] / b[:, 0], [0.025, 0.975]),
                ]
            )
        for tag, sub in [
            ("all", z),
            ("low", z[z.entropy < 0.5]),
            ("high", z[z.entropy >= 0.5]),
            ("near", z[z.nearest <= 4]),
            ("far", z[z.nearest > 4]),
        ]:
            ent.append(
                [
                    arm,
                    tag,
                    len(sub),
                    sub.entropy.mean(),
                    sub.switch.mean(),
                    sub.target.mean(),
                    ((sub.target - sub.locationP) ** 2).mean(),
                    ((sub.target - sub.allP) ** 2).mean(),
                ]
            )
        saved.append(z.assign(arm=arm))
    save(pd.concat(saved), "spatial_cases")
    csv(
        pd.DataFrame(
            rows, columns="arm model train n games brier logloss bias low high".split()
        ),
        "spatial",
    )
    csv(
        pd.DataFrame(ent, columns="arm group n entropy switch hit base score".split()),
        "entropy",
    )
    csv(
        g.groupby("season")
        .agg(
            n=("actor", "size"),
            games=("game_id", "nunique"),
            gap=("nearest", "mean"),
            lag=("lag", "mean"),
            change=("switch", "mean"),
            entropy=("entropy", "mean"),
        )
        .reset_index(),
        "geometry",
    )
    print(pd.read_csv(B / "spatial.csv"))


if __name__ == "__main__":
    run()
