"""Secondary response curves, within-player controls, and rotation transfer."""

import pandas as pd
import numpy as np
from .base import B, read, old, ARMS, TEAM, save
from .features import moments
from .bench import project
from veteran.validation.score import designs


def run():
    o = read("observed")
    rng = np.random.default_rng(9404)
    rows = []
    out = []
    curves = []
    results = []
    for arm in ARMS:
        g = o[o.trusted] if arm == "strict" else o
        for y, f in g.groupby("season"):
            f = f[f.available_at < pd.Timestamp(f"{y}-06-01", tz="UTC")].sort_values(
                ["player_id", "game_date"]
            )
            u = moments(f)
            v = moments(f[f.played.notna()])
            h = u.merge(v, on="player_id", suffixes=("", "_obs"))
            active = f[f.minutes >= 4].copy()
            active["r"] = active.pra / active.minutes
            active["m"] = active.minutes.clip(0, 48)
            p = active.groupby("player_id")
            r = active.r - p.r.transform("mean")
            m = active.m - p.m.transform("mean")
            rev = m.groupby(active.player_id).shift(1)
            future = m.groupby(active.player_id).shift(-1)
            perm = r.groupby(active.player_id).transform(lambda x: rng.permutation(x))
            rows.append(
                [
                    arm,
                    y,
                    len(f),
                    f.played.isna().sum(),
                    len(h),
                    h.chance.mean(),
                    h.chance_obs.mean(),
                    r.corr(m),
                    r.corr(future),
                    r.corr(rev),
                    perm.corr(future),
                ]
            )
            for pid, t in active.groupby("player_id"):
                if len(t) < 12:
                    continue
                x = t.m.to_numpy()
                a = t.r.to_numpy()
                q = t.fga.to_numpy(float) / x
                k = (x - x.mean()) / 10
                attempts = (q - q.mean()) * 5
                X = np.stack([k, k * k, attempts, attempts * attempts, attempts * k], 1)
                X -= X.mean(0)
                b = np.linalg.solve(X.T @ X + 20 * np.eye(5), X.T @ (a - a.mean()))
                curves.append(
                    [
                        arm,
                        y + 1,
                        pid,
                        len(t),
                        a.mean() + x.mean() * b[0] / 10,
                        b[1],
                        q.mean() * 5 * b[2] / max(0.05, a.mean()),
                        b[4],
                        np.mean(a[-5:]) - np.mean(a[:5]),
                        x.mean(),
                        a.mean(),
                        *b[:1],
                    ]
                )
        keys = TEAM + ["player_id"]
        t = read("cases/rotation__" + arm).merge(
            old("rotations")[keys + ["partial", "arrival"]],
            on=keys,
            validate="1:1",
            suffixes=("", "_v8"),
        )
        for group, h in [
            ("all", t),
            ("incoming", t[t.arrival.eq(True)]),
            ("returning", t[t.before.gt(0) & ~t.arrival.eq(True)]),
        ]:
            for name in ["anchor", "partial", "v9_opportunity", "v9_joint"]:
                results.append(
                    [
                        arm,
                        group,
                        name,
                        len(h),
                        np.sqrt(np.mean((h[name] - h.actual) ** 2)),
                    ]
                )
    pd.DataFrame(
        rows,
        columns="arm season n unknown matched chance drop_unknown same lead reverse shuffle".split(),
    ).to_csv(B / "placebo.csv", index=False)
    pd.DataFrame(results, columns="arm cohort model n rmse".split()).to_csv(
        B / "transfer.csv", index=False
    )
    z = pd.DataFrame(
        curves,
        columns="arm season player_id games marginal curvature elasticity_u interaction drift center avg_rate slope".split(),
    )
    save(z, "curves")
    for arm in ARMS:
        t = (
            read("joint_cases")
            .query("window==25 and arm==@arm")
            .merge(z, on=["arm", "season", "player_id"], how="left", validate="m:1")
        )
        k = ((t.role_min - t.center) / 10).clip(-1, 1)
        t["projected_rate"] = t.avg_rate + t.slope * k + t.curvature * k * k
        t["persistence"] = t.prior_min * t.rate
        for name in [
            "marginal",
            "curvature",
            "elasticity_u",
            "interaction",
            "drift",
            "projected_rate",
            "persistence",
            "joint_curve",
        ]:
            cols = (
                [name]
                if name != "joint_curve"
                else [
                    "marginal",
                    "curvature",
                    "elasticity_u",
                    "interaction",
                    "drift",
                    "projected_rate",
                ]
            )
            pred, used, _ = project(t, cols, "inc", None, "rmse", "relocation")
            err = (t.actual - pred) ** 2
            v = (
                pd.DataFrame(
                    dict(
                        d=err - (t.actual - t.inc) ** 2, b=(t.actual - t.inc) ** 2, n=1
                    )
                )
                .groupby(t.season)
                .sum()
            )
            w, s = designs(len(v), 10000, 7401)
            diff = np.sqrt((w @ (v.d + v.b).values) / (w @ v.n.values)) - np.sqrt(
                (w @ v.b.values) / (w @ v.n.values)
            )
            out.append(
                [
                    arm,
                    name,
                    len(t),
                    used.sum(),
                    err.mean() ** 0.5,
                    *np.quantile(diff, [0.025, 0.975]),
                ]
            )
    pd.DataFrame(out, columns="arm signal n used rmse low high".split()).to_csv(
        B / "nonlinear.csv", index=False
    )


if __name__ == "__main__":
    run()
