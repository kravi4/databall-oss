"""Identification, decision and stability stress tests."""

import numpy as np
import pandas as pd
from scipy.special import expit
from .trials import X, nuisance, pseudo
from .base import B, frame, require


def synthetic():
    g = frame("risk_strict")
    z = ((g[X] - g[X].mean()) / g[X].std()).clip(-3, 3)
    rng = np.random.default_rng(619)
    rows = []
    for hidden in [0, 0.5, 1.0, 2.0]:
        for it in range(40):
            u = rng.normal(size=len(z))
            a = (
                rng.random(len(u))
                < expit(-1 + 0.4 * z.minutes - 0.2 * z.trend + hidden * u)
            ).astype(int)
            base = 2 * z.pra + z.shots + hidden * u + rng.normal(size=len(z))
            tau = 1 + 0.5 * z.minutes
            s = z.assign(move=a, y=base + tau * a, null=base)
            train = g.season < 2023
            h = s[~train]
            prop, u0, u1 = nuisance(s[train], h, X, ["y", "null"])
            e = prop.clip(0.02, 0.98)
            estimate = pseudo(h.y, h.move, e, u0[:, 0], u1[:, 0])
            null = pseudo(h.null, h.move, e, u0[:, 1], u1[:, 1])
            rows.append(
                [
                    hidden,
                    it,
                    tau[~train].mean(),
                    estimate.mean(),
                    null.mean(),
                    np.sqrt(np.mean((tau[~train] - u1[:, 0] + u0[:, 0]) ** 2)),
                ]
            )
    out = pd.DataFrame(
        rows, columns="hidden iteration truth estimate null_effect pehe".split()
    )
    require(abs(out[out.hidden == 0].null_effect.mean()) < 0.1, "null recovery")
    out.to_csv(B / "synthetic.csv", index=False)


def economics():
    g = pd.read_csv(B / "decisions.csv")
    rows = []
    curve = []
    for group, z in g.groupby(["target", "panel", "season"]):
        for name in ["baseline", "mean", "utility"]:
            for k in [1, 3, 5]:
                top = z.nlargest(k, name)
                rows.append(
                    [
                        *group,
                        name,
                        k,
                        len(z),
                        top.actual.mean(),
                        (top.actual > 0).mean(),
                        top.actual.min(),
                        np.mean((z.positive - (z.actual > 0)) ** 2),
                    ]
                )
        for lo, h in z.groupby(
            pd.cut(z.positive, np.linspace(0, 1, 6), include_lowest=True), observed=True
        ):
            curve.append(
                [*group, str(lo), len(h), h.positive.mean(), (h.actual > 0).mean()]
            )
    pd.DataFrame(
        rows,
        columns="target panel season rule k eligible selected_mean positive_rate worst distribution_brier".split(),
    ).to_csv(B / "ranking.csv", index=False)
    pd.DataFrame(
        curve, columns="target panel season bin n forecast observed".split()
    ).to_csv(B / "reliability.csv", index=False)


def stability():
    s = frame("skills")
    fields = ["o" + k for k in ["points", "three", "rim", "giveaway", "origin"]] + [
        "dpoints",
        "drim",
        "dorigin",
    ]
    rows = []
    for arm, f in s.groupby("arm"):
        u = f.copy()
        u.season -= 2
        m = f.merge(u, on=["player_id", "season"], suffixes=("", "_next"))
        for lo, hi in [(0, 1000), (1000, 4000), (4000, 10000), (10000, 100000)]:
            z = m[m.exposure.between(lo, hi, inclusive="left")]
            for k in fields:
                rows.append(
                    [
                        arm,
                        k,
                        lo,
                        hi,
                        len(z),
                        z[k].corr(z[k + "_next"]),
                        np.mean(abs(z[k] - z[k + "_next"])),
                        z.reliability.mean(),
                    ]
                )
    pd.DataFrame(
        rows,
        columns="arm feature minimum maximum n correlation mae reliability".split(),
    ).to_csv(B / "stability.csv", index=False)


def diagnostic():
    g = frame("risk_strict")
    rows = []
    for name, a in [
        ("all", g),
        ("exclude2021", g[g.season != 2021]),
        ("minutes10", g[g.minutes >= 10]),
    ]:
        for clip in [0.02, 0.05, 0.1, 0.15]:
            f = a[a.prop.between(clip, 1 - clip)]
            for diff in [0, 0.1, 0.25, 0.5]:
                for severity in [2, 5, 10]:
                    rows.append(
                        [
                            name,
                            clip,
                            len(f),
                            diff,
                            severity,
                            f.dr_post25.mean() - diff * severity,
                        ]
                    )
    pd.DataFrame(
        rows,
        columns="sample propensity_limit n prevalence_gap omitted_pra_shift adjusted_contrast".split(),
    ).to_csv(B / "sensitivity.csv", index=False)


def run():
    synthetic()
    economics()
    stability()
    diagnostic()


if __name__ == "__main__":
    run()
