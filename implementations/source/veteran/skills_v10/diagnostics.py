"""Exploratory paired cluster intervals, conditional shuffle and prespecified test power."""

from .base import B, ALL, read
import numpy as np
import pandas as pd
from scipy.stats import t, norm


def run():
    from veteran.validation.score import designs, holm

    d = read("economic").query("panel=='strict'").copy()
    d["old"] = (d.platt - d.label) ** 2
    d["candidate"] = (d.phase_logit - d.label) ** 2
    f = read("rotations").query("arm=='strict'")
    g = read("cases/net_rating__strict_subset")
    focus = []
    scores = (
        pd.read_csv(B / "screens.csv")
        .query("arm=='strict' and policy=='matched'")
        .set_index("model")
    )
    a = (
        pd.read_csv(B / "rotation_scores.csv")
        .query("arm=='strict' and cohort=='incoming'")
        .set_index("model")
    )
    e = (
        pd.read_csv(B / "events.csv")
        .query("arm=='strict'")
        .groupby("model")[["rim", "three", "line", "giveaway", "repeatshot", "setup"]]
        .mean()
        .mean(axis=1)
    )
    r = (
        pd.read_csv(B / "margins.csv")
        .query("arm=='strict'")
        .groupby("model")
        .margin.mean()
    )
    guard = {
        "4T": r.scale <= r.epv and e.both < e.league,
        "4U": a.loc["balanced", "rmse"] <= a.loc["route", "rmse"] + 0.1
        and np.allclose(
            read("units")
            .groupby(["arm", "season", "move_date", "team_id"])
            .duration.sum(),
            48,
        ),
        "4V": scores.gap.phase_logit <= scores.gap.mu
        and scores.realized.phase_logit >= scores.realized.mu,
    }
    out = []
    annual = []
    pwr = []
    rng = np.random.default_rng(10405)
    for name, z, b, a in [
        ("4U", f, "route", "balanced"),
        ("4V", d, "old", "candidate"),
        ("4T", g, "rapm", "v10_defense"),
    ]:
        m = 1 if name == "4V" else 2
        q = z.copy()
        q["b"] = q[b] if m == 1 else (q.actual - q[b]) ** 2
        q["a"] = q[a] if m == 1 else (q.actual - q[a]) ** 2
        for key in ["season", "team_id", "player_id", ["team_id", "move_date"]]:
            if isinstance(key, str) and key not in q:
                continue
            v = q.groupby(key).agg(n=("a", "size"), A=("a", "sum"), B=("b", "sum"))

            def diff(w):
                return ((w @ v.A.values) / (w @ v.n.values)) ** (1 / m) - (
                    (w @ v.B.values) / (w @ v.n.values)
                ) ** (1 / m)

            n = len(v)
            res = np.concatenate(
                [diff(rng.multinomial(n, np.ones(n) / n, size=200)) for _ in range(25)]
            )
            out.append(
                [
                    name,
                    key if isinstance(key, str) else "package",
                    n,
                    *np.quantile(res, [0.025, 0.975]),
                ]
            )
            if key == "season":
                x = (v.A / v.n) ** (1 / m) - (v.B / v.n) ** (1 / m)
                x = x.mask(x.abs() < 1e-7, 0.0)
                sd = x.std()
                w, sign = designs(n, 10000, 10401)
                base = q.b.mean() ** (1 / m)
                score = q.a.mean() ** (1 / m)
                focus.append(
                    [
                        name,
                        len(z),
                        base,
                        score,
                        score - base,
                        1 - score / base,
                        *np.quantile(diff(w), [0.025, 0.975]),
                        np.mean(abs(sign @ x.values) >= abs(x.sum()) - 1e-12),
                        guard[name],
                    ]
                )
                pwr.append(
                    [
                        name,
                        n,
                        sd,
                        (t.ppf(1 - 0.05 / 6, n - 1) + norm.ppf(0.8)) * sd / np.sqrt(n),
                        2 ** (1 - int((abs(x) > 1e-10).sum())),
                    ]
                )
                for y, num, i, j, omit in zip(
                    v.index,
                    v.n,
                    (v.B / v.n) ** (1 / m),
                    (v.A / v.n) ** (1 / m),
                    diff(1 - np.eye(n)),
                ):
                    annual.append([name, y, num, i, j, j - i, omit])
    pd.DataFrame(out, columns="phase cluster n low high".split()).to_csv(
        B / "clusters.csv", index=False
    )
    pd.DataFrame(annual, columns="phase season n base score delta omit".split()).to_csv(
        B / "annual.csv", index=False
    )
    pd.DataFrame(pwr, columns="phase n sd mde floor".split()).to_csv(
        B / "power.csv", index=False
    )
    z = pd.DataFrame(
        focus, columns="phase n base score delta gain low high p guard".split()
    )
    z["holm"] = holm(z.p)
    z["passes"] = z.guard & (z.high < 0) & (z.holm < 0.05) & (z.gain >= 0.005)
    z.to_csv(B / "focused.csv", index=False)
    print(z.to_string())
    # Conditional test-time shuffling within season and incumbent tercile.
    x = read("cases/relocation__strict").copy()
    x["inc"] = x.actions
    vals = []
    total = 0
    for y in range(2019, 2027):
        h = x[x.season == y]
        tr = x[(x.season < y) & (x.label_at < h.cutoff.min())]
        tr = tr[tr[ALL].notna().any(axis=1)]
        h = h[h[ALL].notna().any(axis=1)]
        mu = tr[ALL].mean()
        sd = tr[ALL].std()
        z = ((tr[ALL] - mu) / sd).clip(-4, 4).fillna(0).values
        beta = np.linalg.solve(
            z.T @ z + len(z) * np.eye(len(ALL)), z.T @ (tr.actual - tr.inc)
        )
        a = ((h[ALL] - mu) / sd).clip(-4, 4).fillna(0).values
        pred = h.inc.to_numpy() + a @ beta
        np.testing.assert_allclose(pred.clip(0), h.v10_joint, atol=1e-7)
        bins = pd.qcut(h.inc, 3, labels=False, duplicates="drop").to_numpy()
        loss = (pred.clip(0) - h.actual.values) ** 2
        total += len(h)
        for k, key in enumerate(ALL):
            for trial in range(50):
                ix = np.arange(len(h))
                for c in np.unique(bins):
                    ix[bins == c] = rng.permutation(ix[bins == c])
                perm = pred + (a[ix, k] - a[:, k]) * beta[k]
                vals.append(
                    [key, trial, ((perm.clip(0) - h.actual.values) ** 2 - loss).sum()]
                )
    a = (
        pd.DataFrame(vals, columns=["metric", "rep", "increase"])
        .groupby(["metric", "rep"])
        .increase.sum()
        / total
    )
    a.groupby(level=0).agg(["mean", "std", "min", "max"]).assign(n=total).to_csv(
        B / "permutation.csv"
    )


if __name__ == "__main__":
    run()
