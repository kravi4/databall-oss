import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from veteran.skills.measurement import attention, reliability
from veteran.skills.profiles import YEARS, BRIDGE
from veteran.validation.snapshot import ROOT, require
from .build import V1, OUT

EXTRA = [
    "long_rate",
    "off_rate",
    "self_rate",
    "handle_loss",
    "spacing",
    "transition",
    "usage2",
]


def hierarchical(ids, x, y, w, penalty):
    """Pooled ridge mean and player random coefficients, fixed variance ratios."""
    k = x.shape[1]

    def sums(values):
        return np.bincount(ids, weights=w * values)

    gram = np.array([[sums(a * b) for b in x.T] for a in x.T]).transpose(2, 0, 1)
    rhs = np.stack([sums(a * y) for a in x.T], axis=1)
    prior = np.linalg.solve(gram.sum(axis=0) + np.eye(k), rhs.sum(axis=0))
    return np.linalg.solve(
        gram + np.diag(penalty), (rhs + prior * penalty)[:, :, None]
    )[:, :, 0]


def roles(g):
    p, ids = np.unique(g.player_id, return_inverse=True)
    a = g.groupby("player_id").sum(numeric_only=True).reindex(p)
    on = g.on.to_numpy(float)
    n = g.shots.to_numpy(float)
    y = g.points.to_numpy(float)
    share = n / on

    def spline(x):
        return np.column_stack(
            [np.ones(len(x)), (x - 0.2) * 10, np.maximum(x - 0.24, 0) * 10]
        )

    slopes = hierarchical(ids, spline(share), y / np.maximum(1, n), n, [45, 130, 180])
    base = (a.shots / a.on).to_numpy().clip(0.05, 0.4)
    d = spline(base + 0.05) - spline(base - 0.05)
    var = np.bincount(ids, weights=n * (share - base[ids]) ** 2)
    out = pd.DataFrame(index=a.index)
    out["elasticity"] = np.where(
        (a.shots >= 60) & (var > 0.05), 100 * (slopes * d).sum(1), np.nan
    )
    out["bend"] = slopes[:, 2]
    space = (g.peer_three + 0.34 * 12) / (g.peer_shot + 12)
    speed = (g.peer_fast + 0.15 * 15) / (g.on - g.own + 15)
    x = np.column_stack(
        [
            np.ones(len(g)),
            ((space - 0.34) * 10).clip(-2, 2),
            ((speed - 0.15) * 10).clip(-2, 2),
        ]
    )
    port = hierarchical(ids, x, 100 * (y - 1.06 * n) / on, on, [400, 1200, 1200])
    for i, key in enumerate(["portability", "spacing_beta", "speed_beta"]):
        out[key] = np.where((a.on >= 200) & (a.shots >= 40), port[:, i], np.nan)
    out["long_rate"] = a.deep / a.on
    out["off_rate"] = a.catch / a.on
    out["self_rate"] = (a.three - a.catch) / a.on
    out["handle_loss"] = a.loss / a.on
    out["spacing"] = a.peer_three / (a.peer_shot + 1)
    out["transition"] = a.peer_fast / (a.on - a.own + 1)
    out["usage2"] = (a.own / a.on) ** 2
    teams = (
        g.groupby("team")[["peer_three", "peer_shot", "peer_fast", "on", "own"]].sum()
        / 4
    )
    style = pd.DataFrame(index=teams.index)
    style["space"] = (
        (teams.peer_three - 0.34 * teams.peer_shot) / (teams.peer_shot + 500) * 10
    ).clip(-2, 2)
    style["speed"] = (
        (teams.peer_fast - 0.15 * (teams.on - teams.own))
        / (teams.on - teams.own + 500)
        * 10
    ).clip(-2, 2)
    style["exposure"] = teams.on - teams.own
    return out, style.rename_axis("team_id").reset_index()


def gravity(z):
    geo = pd.read_parquet(ROOT / "var/tracking/geometry.parquet")
    held = []
    z["gravity"] = np.nan
    for r in pd.read_csv(V1 / "attention_repeat.csv").itertuples():
        cut = pd.Timestamp(r.boundary)
        a = geo if r.arm == "full" else geo[geo.trusted]
        train = a[a.available_at < cut]
        test = a[a.available_at >= cut]

        def tight(g):
            u = g.groupby("player_id")[["perimeter_tight", "perimeter_n"]].sum()
            return (
                u.perimeter_tight / u.perimeter_n.where(u.perimeter_n >= 100)
            ).rename("tight")

        seed = z[
            (z.arm == r.arm)
            & (z.season == 2015)
            & (z.snapshot.dt.month == 8)
            & (z.half == -1)
            & (z.on >= 300)
        ].set_index("player_id")
        for fold in range(5):
            cols = BRIDGE + EXTRA
            t = (
                seed[seed.index % 5 != fold]
                .join(attention(train), how="inner")
                .join(tight(train))
                .dropna(subset=cols)
            )
            h = (
                seed[seed.index % 5 == fold]
                .join(attention(test), how="inner")
                .join(tight(test))
                .dropna(subset=cols)
            )
            require(len(t) > 50 and not set(t.index) & set(h.index), "bridge")
            use = (
                (z.arm == r.arm)
                & (z.player_id % 5 == fold)
                & (z.snapshot > cut)
                & (z.on >= 300)
                & z[cols].notna().all(axis=1)
            )
            for target in ["observed", "tight"]:
                a1 = t.dropna(subset=[target])
                model = make_pipeline(
                    StandardScaler(), Ridge(alpha=0.25 * len(a1))
                ).fit(a1[cols], a1[target])
                h["pred_" + target] = model.predict(h[cols])
                z.loc[use, "gravity" if target == "observed" else "tight_hat"] = (
                    model.predict(z.loc[use, cols])
                )
            held.append(
                h[
                    ["arm", "observed", "tight", "pred_observed", "pred_tight"]
                ].reset_index()
            )
    held = pd.concat(held).merge(
        pd.read_csv(V1 / "gravity_holdout.csv")[["arm", "player_id", "prediction"]],
        on=["arm", "player_id"],
        validate="1:1",
    )
    held.to_csv(OUT / "gravity.csv", index=False)
    return z


def main():
    effects = pd.read_parquet(OUT / "effects.parquet")
    rows = []
    styles = []
    prev = None
    for y in YEARS:
        g = pd.read_parquet(OUT / f"game_{y}.parquet")
        pool = pd.concat([prev, g], ignore_index=True) if prev is not None else g
        for (arm, h, stamp), b in effects[effects.season == y].groupby(
            ["arm", "half", "snapshot"]
        ):
            a = pool if h == -1 else g[g.half == h]
            if arm == "strict":
                a = a[a.trusted]
            a = a[a.available_at < stamp]
            require(a.available_at.max() == b.latest.max(), "clock")
            profile, style = roles(a)
            rows.append(
                b.join(profile, on="player_id", how="outer", validate="1:1").assign(
                    arm=arm, season=y, snapshot=stamp, half=h, latest=b.latest.max()
                )
            )
            if h == -1:
                styles.append(style.assign(arm=arm, season=y, snapshot=stamp))
        prev = g
    keys = ["season", "arm", "snapshot", "half", "player_id"]
    v1 = pd.read_parquet(V1 / "raw_profiles.parquet", columns=keys + BRIDGE + ["on"])
    z = pd.concat(rows, ignore_index=True).merge(
        v1, how="left", on=keys, validate="1:1"
    )
    z = gravity(z)
    require((z.latest < z.snapshot).all(), "late events")
    reliability(z, OUT)
    pd.concat(styles, ignore_index=True).to_parquet(OUT / "styles.parquet", index=False)
    print(len(z))


if __name__ == "__main__":
    main()
