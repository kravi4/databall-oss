"""Trade-leg insertion into a prior team rotation. Sensitivity only."""

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from veteran.skills_v10.base import read as v10
from .base import parent, prior, KEY, read, save, B, ARMS
from veteran.skills_v9.simulate import cols, cycle


def normalize(m):
    lo = np.full((len(m), 1), -60.0)
    hi = -lo
    for _ in range(36):
        mid = (lo + hi) / 2
        z = np.where(m > 0, (m - mid).clip(0, 48), 0)
        lo = np.where(z.sum(1, keepdims=True) > 240, mid, lo)
        hi = np.where(z.sum(1, keepdims=True) > 240, hi, mid)
    assert abs(z.sum(1) - 240).max() < 1e-5
    return z


def model(b, mask, r):
    z = b.copy()
    if 0 in mask:
        z[:, -1] *= r[:, 0]
    if 1 in mask:
        z[:, -1] *= r[:, 1]
    return normalize(z)


def run():
    rng = np.random.default_rng(11403)
    p = prior("profiles").merge(
        v10("profiles")[KEY + ["avail10", "stop10", "trend10"]].merge(
            parent("profiles").merge(
                read("profiles")[KEY + ["repeat12", "counter12", "lift12"]],
                on=KEY,
                validate="1:1",
            ),
            on=KEY,
            validate="1:1",
        ),
        on=KEY,
        validate="1:1",
    )
    p["chance"] = (p.chance + p.avail10 + p.active11) / 3
    p["active"] = (p.active + 0.25 * p.trend10 + 0.1 * p.recovery11).clip(0, 48)
    p["prevention9"] = p.stop10.fillna(0) + 0.15 * (
        0.2 * p.quick11 + 0.8 * p.set11
    ).fillna(0)
    o = prior("observed")
    risk = prior("risk").query("target=='surplus_m' and method=='phase'")
    rows = []
    for arm in ARMS:
        f = read("cases/surplus_m__" + arm)
        z = risk[risk.panel == arm].merge(
            f[["rid", "season", "team_id", "v12_joint", "opponent.resolved_raw"]],
            on=["rid", "season"],
            validate="1:1",
        )
        for y, g in z.groupby("season"):
            h = o[(o.season == y - 1) & (o.available_at < g.cutoff.min())]
            if arm == "strict":
                h = h[h.trusted]
            b = p[(p.arm == arm) & (p.season == y)].set_index("player_id")
            for v in g.itertuples():
                roster = (
                    h[(h.team_id == v.team_id) & (h.player_id != v.player_id)]
                    .groupby("player_id")
                    .minutes.sum()
                    .nlargest(10)
                )
                ids = list(roster.index) + [v.player_id]
                a = b.reindex(ids)[
                    cols + ["active", "chance", "volatility", "elasticity"]
                ].astype(float)
                a = a.fillna(b[a.columns].mean())
                x = a[cols].to_numpy()
                m = np.tile((roster / roster.sum() * 240).to_numpy(), (512, 1))
                q = a.iloc[-1]
                pre = np.c_[m, np.zeros(len(m))]
                base = np.c_[m, np.full(len(m), q.active)]
                noise = rng.standard_normal((len(m), 2))
                r = np.c_[
                    rng.random(len(m)) < q.chance,
                    (1 + noise[:, 0] * q.volatility / max(5, q.active)).clip(0.25, 2),
                    0.04 * (0.4 * noise[:, 0] + 0.916515 * noise[:, 1]),
                ]

                def value(minutes, skill):
                    w = minutes * x[:, 0]
                    w = w / w.sum(1, keepdims=True)
                    j = w @ cycle(x)
                    return (
                        100 * (j[:, 0] + w[:, -1] * skill) / (1 - j[:, 1])
                        + minutes @ x[:, -1] / 48
                    )

                ref = value(normalize(pre), 0)
                vals = {}
                for mask in [(), (0,), (0, 1), (0, 1, 2), (2,), (1, 2)]:
                    minutes = model(base, mask, r)
                    skill = r[:, 2] if 2 in mask else 0
                    vals[mask] = value(minutes, skill) - ref
                d = vals[0, 1, 2]
                slope = (
                    b.reindex(ids)[["repeat12", "counter12", "lift12"]].fillna(0).values
                )
                weight = model(base, (0, 1), r)
                shift = (weight - normalize(pre)) / 48
                response = shift @ (slope[:, 0] + slope[:, 1]) * 0.2
                gain = shift @ slope[:, 2] * 0.2
                # Damped hypothetical opponent response, contraction factor .375
                adjust = response + gain
                once = adjust.copy()
                for step in range(20):
                    old = adjust
                    adjust = 0.5 * old + 0.5 * (once - 0.25 * old)
                assert abs(adjust - 0.8 * once).max() < 1e-6
                a1 = d.copy()
                d = a1 + adjust
                rows.append(
                    [
                        arm,
                        y,
                        v.rid,
                        v.player_id in b.index,
                        a1.mean(),
                        (a1 + once).mean(),
                        d.mean(),
                        d.std(),
                        d.std() / np.sqrt(len(d)),
                        *[vals[k].var() for k in [(0,), (0, 1), (2,), (1, 2)]],
                    ]
                )
    a = pd.DataFrame(
        rows,
        columns="panel season rid known rotation once effect sd_effect mcse health health_load efficiency efficiency_load".split(),
    )
    res = []
    for arm in ARMS:
        f = read("cases/surplus_m__" + arm)
        z = (
            risk[risk.panel == arm]
            .merge(
                f[["rid", "season", "v12_joint", "opponent.resolved_raw"]],
                on=["rid", "season"],
                validate="1:1",
            )
            .merge(a, on=["panel", "season", "rid"], validate="1:1")
        )
        z["feature"] = z.v12_joint - z["opponent.resolved_raw"]
        z["forecast"] = z["mean"]
        z["spread"] = z.sd
        for y in range(2020, 2027):
            g = z[z.season == y]
            t = z[(z.season < y) & (z.label_at < g.cutoff.min())]
            for col in ["rotation", "once", "effect"]:
                k = [col, "feature"]
                sc = StandardScaler()
                fit = Ridge(alpha=len(t)).fit(
                    sc.fit_transform(t[k]), t.actual - t["mean"]
                )
                z.loc[g.index, "pred_" + col] = g["mean"] + fit.predict(
                    sc.transform(g[k])
                )
            k = ["effect", "feature"]
            sc = StandardScaler()
            fit = Ridge(alpha=len(t)).fit(sc.fit_transform(t[k]), t.actual - t["mean"])
            z.loc[g.index, "forecast"] += fit.predict(sc.transform(g[k]))
            z.loc[g.index, "spread"] = np.hypot(
                g.sd, g.sd_effect * fit.coef_[0] / sc.scale_[0]
            )
        z["sq0"] = (z.actual - z["mean"]) ** 2
        z["sq1"] = (z.actual - z.forecast) ** 2
        res.append(z)
    r = pd.concat(res)
    assert len(r) == len(risk)
    save(r, "insertion")
    r.groupby(["panel", "phase"]).agg(
        n=("rid", "size"),
        known=("known", "sum"),
        effect=("effect", "mean"),
        se=("mcse", "mean"),
        economic_sd=("sd", "mean"),
        stress_sd=("spread", "mean"),
        base=("sq0", lambda x: x.mean() ** 0.5),
        score=("sq1", lambda x: x.mean() ** 0.5),
    ).to_csv(B / "stress.csv")
    print(r.groupby("panel")[["sq0", "sq1"]].mean() ** 0.5)


if __name__ == "__main__":
    run()
