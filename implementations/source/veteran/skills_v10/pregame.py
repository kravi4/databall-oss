"""Pregame team context from prior released games. No current match personnel."""

import numpy as np
import pandas as pd
from .base import prior, read, save, csv, ARMS, KEY
from veteran.skills_v8.rotation import project


def run():
    g = read("official_games").copy()
    o = prior("observed")
    d = (
        o.groupby(["game_id", "team_id"])
        .agg(day=("game_date", "first"), closed=("available_at", "max"))
        .reset_index()
        .rename(columns={"team_id": "team"})
    )
    g = g.merge(d, on=["game_id", "team"], validate="m:1")
    profiles = prior("profiles").merge(
        read("profiles")[KEY + ["stop10", "avail10"]], on=KEY, validate="1:1"
    )
    frames = []
    rows = []
    for arm in ARMS:
        data = o[o.trusted] if arm == "strict" else o
        for y in range(2018, 2027):
            base = g[(g.arm == arm) & (g.season == y)].copy()
            h = data[(data.season == y - 1) & (data.available_at < base.day.min())]
            p = profiles[(profiles.arm == arm) & (profiles.season == y)].set_index(
                "player_id"
            )
            names = ["epv9", "stop10", "touches9", "avail10"]
            model = []
            for team, a in h.groupby("team_id"):
                m = a.groupby("player_id").minutes.sum().nlargest(12)
                v = p.reindex(m.index)[names].astype(float).fillna(p[names].mean())
                w = m.values * v.avail10.values
                minutes = project(w / w.sum() * 240, w > 0)
                model.append(
                    [
                        team,
                        np.average(v.epv9, weights=minutes * v.touches9),
                        minutes @ v.stop10.values / 4800,
                    ]
                )
            roster = pd.DataFrame(
                model, columns=["team", "attack", "prevent"]
            ).set_index("team")
            assert roster.shape[0] == 30
            base = base.sort_values(["team", "day"])
            base["attack"] = base.team.map(roster.attack) - roster.attack.mean()
            base["opponent"] = base.groupby("game_id").team.transform("sum") - base.team
            base["prevent"] = base.opponent.map(roster.prevent) - roster.prevent.mean()
            # Use only rows with closed timestamps strictly preceding game day.
            out = []
            for team, v in base.groupby("team"):
                v = v.copy()
                assert v.closed.is_monotonic_increasing
                idx = v.closed.searchsorted(v.day, side="left")
                sums = np.r_[0, v.pace.cumsum()]
                v["pace_pre"] = (sums[idx] - sums[np.maximum(0, idx - 15)] + 500) / (
                    np.minimum(idx, 15) + 5
                )
                out.append(v)
            z = pd.concat(out).sort_values(["game_id", "team"])
            z["pace_pre"] = z.groupby("game_id").pace_pre.transform("mean")
            z["league_pre"] = z.pace_pre * float((z.baseline / z.pace).median())
            z["off_pre"] = z.league_pre + z.pace_pre * z.attack
            z["team_pre"] = z.off_pre - z.pace_pre * z.prevent
            assert z.team_pre.notna().all()
            for k in ["league_pre", "off_pre", "team_pre"]:
                e = (z[k] - z.pts).values.reshape(-1, 2)
                rows.append(
                    [
                        arm,
                        y,
                        k,
                        len(e),
                        np.mean((z.pace_pre - z.pace) ** 2) ** 0.5,
                        np.mean(e**2) ** 0.5,
                        np.mean(np.diff(e) ** 2) ** 0.5,
                    ]
                )
            frames.append(z)
    save(pd.concat(frames), "pregame")
    csv(
        pd.DataFrame(
            rows, columns="arm season model games pace scoring margin".split()
        ),
        "pregame_scores",
    )


if __name__ == "__main__":
    run()
