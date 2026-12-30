"""Strict and full repeated teammate exposure and within-role responses."""

import numpy as np
import pandas as pd
from .base import B, ARMS, ROOT, frame, save, require


def sample(z):
    games = z.sort_values("game_date").game_id.unique()
    players = np.sort(z.player_id.unique())

    def mat(k):
        return (
            z.pivot(index="game_id", columns="player_id", values=k)
            .reindex(index=games, columns=players)
            .fillna(0)
            .to_numpy(float)
        )

    def lag(x):
        c = np.vstack([np.zeros(x.shape[1]), x.cumsum(0)])
        return (c[10:-1] - c[:-11]) / 10

    m = mat("minutes")
    p = mat("pra")
    x = mat("fga")
    s = x / np.maximum(x.sum(1, keepdims=True), 1)
    eligible = (lag(m) >= 10) & (lag(m > 0) >= 0.6)
    stars = (lag(m) >= 25) & (lag(m > 0) >= 0.8)
    top = (-lag(m)).argsort(1)[:, :2]
    a, b = np.where(eligible)
    star = np.where(top[a, 0] == b, top[a, 1], top[a, 0])
    ok = stars[a, star]
    a = a[ok]
    b = b[ok]
    star = star[ok]
    t = a + 10
    return pd.DataFrame(
        dict(
            game_id=games[t],
            player_id=players[b],
            star=players[star],
            miss=m[t, star] == 0,
            restored=(m[t, star] > 0) & (m[t - 1, star] == 0),
            injured=mat("injury")[t, star] > 0,
            expected=lag(p)[a, b],
            actual=p[t, b],
            minutes=m[t, b],
            usage=s[t, b],
            share=lag(s)[a, b],
            prior=lag(m)[a, b],
            played=m[t, b] > 0,
        )
    )


def run():
    obs = pd.read_parquet(ROOT / "var/skills_v5/observed.parquet")
    obs["injury"] = obs.injury.fillna(False).astype(float)
    coach = frame("coaches").sort_values(["team_id", "season", "seq"])
    first = coach.drop_duplicates(["team_id", "season"])
    last = coach.drop_duplicates(["team_id", "season"], keep="last").copy()
    last.season += 1
    changes = first.merge(last, on=["season", "team_id"], suffixes=("", "_prior"))
    changes["switch"] = changes.coach.ne(changes.coach_prior)
    changes.to_csv(B / "coach_changes.csv", index=False)
    result = []
    directions = []
    curves = []
    for arm in ARMS:
        g = obs if arm == "full" else obs[obs.trusted]
        f = pd.concat(
            [
                sample(z).assign(season=y, team_id=team)
                for (y, team), z in g.groupby(["season", "team_id"])
            ],
            ignore_index=True,
        )
        f["error"] = f.actual - f.expected
        f["dose"] = ((f.usage - f.share) * 20).round().clip(-3, 3) * 5
        f = f.merge(
            changes[["season", "team_id", "switch"]],
            on=["team_id", "season"],
            how="left",
            validate="m:1",
        )
        f = f.merge(
            obs[["game_id", "available_at"]].drop_duplicates(),
            on="game_id",
            validate="m:1",
        )
        save(f, "shocks_" + arm)
        for year in range(2018, 2027):
            cutoff = pd.Timestamp(f"{year - 1}-06-01", tz="UTC")
            t = f[(f.season < year) & (f.available_at < cutoff)]
            h = f[f.season == year].copy()
            require(h.available_at.min() > cutoff, "window")
            key = ["player_id", "star"]
            avg = t.groupby("miss").error.mean()
            agg = (
                t.groupby(key + ["miss"])
                .error.agg(["sum", "size"])
                .unstack(fill_value=0)
            )
            on = (agg["sum"][False] + 25 * avg[False]) / (agg["size"][False] + 25)
            off = (agg["sum"][True] + 25 * avg[True]) / (agg["size"][True] + 25)
            D = pd.DataFrame(
                dict(
                    present=on,
                    absent=off,
                    dependency=on - off,
                    n_on=agg["size"][False],
                    n_off=agg["size"][True],
                )
            )
            directions.append(D.reset_index().assign(season=year, arm=arm))
            h = h.join(D, on=key)
            h["pair"] = np.where(
                h.miss, h.absent.fillna(avg[True]), h.present.fillna(avg[False])
            )
            h["pooled"] = h.miss.map(avg)
            u = t[t.played]
            pool = u.groupby("dose").error.mean()
            curve = (
                u.groupby(["player_id", "dose"])
                .error.agg(["size", "sum"])
                .reset_index()
            )
            curve["lift"] = (curve["sum"] + 30 * curve.dose.map(pool)) / (
                curve["size"] + 30
            )
            curves.append(curve.assign(season=year, arm=arm))
            h = h.merge(
                curve[["player_id", "dose", "lift"]],
                on=["player_id", "dose"],
                how="left",
                validate="m:1",
            )
            h["pooled_role"] = h.dose.map(pool).fillna(0)
            h["lift"] = h.lift.fillna(h.pooled_role)
            for k, mask in [
                ("absence", h.miss),
                ("reported_injury", h.injured & h.miss),
                ("return", h.restored),
                ("coach_change", h.switch.eq(True)),
                ("same_coach", h.switch.eq(False)),
                ("role_up", h.played & (h.dose >= 5)),
                ("role_down", h.played & (h.dose <= -5)),
            ]:
                z = h[mask]
                if z.empty:
                    continue
                for model in (
                    ["pooled_role", "lift"]
                    if k.startswith("role")
                    else ["pooled", "pair"]
                ):
                    result.append(
                        [
                            arm,
                            year,
                            k,
                            model,
                            len(z),
                            np.mean(z.error**2),
                            np.mean((z.error - z[model]) ** 2),
                            z.error.mean(),
                        ]
                    )
    pd.concat(directions).to_parquet(B / "dependency.parquet", index=False)
    pd.concat(curves).to_parquet(B / "response.parquet", index=False)
    pd.DataFrame(
        result,
        columns="arm season population model n base_mse mse observed_shift".split(),
    ).to_csv(B / "shock_tests.csv", index=False)


if __name__ == "__main__":
    run()
