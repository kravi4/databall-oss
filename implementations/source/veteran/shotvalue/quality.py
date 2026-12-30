"""Prequential shot and possession models. Update only after the month closes."""

import numpy as np
import pandas as pd
import duckdb
from . import CACHE, OUT, LINE


class Memory:
    def __init__(self):
        self.tables = {}
        self.updates = []

    def predict(self, tag, codes, target, mask, prior, strength, size):
        totals, count = self.tables.setdefault(tag, (np.zeros(size), np.zeros(size)))
        result = (totals[codes] + strength * prior) / (count[codes] + strength)
        self.updates.append((tag, codes[mask], target[mask]))
        return result

    def close(self):
        for key, idx, value in self.updates:
            y, n = self.tables[key]
            n += np.bincount(idx, minlength=len(n))
            y += np.bincount(idx, value, minlength=len(n))
        self.updates.clear()


def estimate(m, x, arm):
    # Arrays include all offense actions. Codes unused for non-shots are ignored.
    shot = x.shot.to_numpy(bool)
    ft = x.ft.to_numpy(bool)
    make = x.made_points.to_numpy() > 0
    three = x.three.fillna(False).to_numpy(int)
    points = x.points.fillna(0).to_numpy(float)
    good = x.trusted.to_numpy(bool) | (arm == "full")
    linked = x.source_row.notna().to_numpy()
    opening = x.opening.to_numpy(bool) & linked
    reset = x.inbound.fillna(0).to_numpy(int)
    sec = x.sec.to_numpy(float)
    start = x.start_sec.fillna(x.sec).to_numpy(float)
    dist = x.distance.fillna(0).to_numpy(float)
    zone = (
        np.digitize(dist, [1, 2, 3, 4, 6, 9, 13, 17, 21, 23, 25, 27, 30, 35, 45])
        + 16 * three
    )
    corner = (abs(x.x.fillna(0).to_numpy()) >= 215) & (x.y.fillna(0).to_numpy() < 90)
    late = sec < 4
    fast = (start - sec <= 7) & (reset > 0) & (reset < 3) & linked
    style = x["style"].to_numpy(int)
    key = zone * 5 + style
    detail = (((key * 2 + corner) * 2 + fast) * 2 + late) * 2 + ~opening
    valid = shot & good
    basic = m.predict(
        "distance", zone, make, valid, np.where(three == 1, 0.355, 0.49), 80, 32
    )
    smooth = m.predict("style", key, make, valid, basic, 80, 160)
    chance = m.predict("context", detail, make, valid, smooth, 100, 2560)
    shot_value = chance * (2 + three)
    # Starting value is conditional on inbound context and remaining period time.
    state = reset * 5 + np.digitize(start, [3, 7, 12, 24])
    v0 = m.predict("initial", state, points, opening & good, 1.08, 150, 20)
    # Additional points after the first attempt, including second chances
    # and bonus free throws, are estimated from previous possessions only.
    extra = points - x.made_points.to_numpy(float)
    cost = (np.digitize(dist, [4, 10, 22]) + three * 4) * 2 + (sec < 4)
    usable = opening & valid & (extra >= 0)
    miss = m.predict("miss", cost, extra, usable & ~make, 0.24, 100, 16)
    bonus = m.predict("bonus", cost, extra, usable & make, 0.04, 100, 16)
    trip = m.predict("line", state, points, opening & ft & good, 1.5, 120, 20)
    value = np.where(
        shot, shot_value + (1 - chance) * miss + chance * bonus, np.where(ft, trip, 0.0)
    )
    m.close()
    return pd.DataFrame(
        dict(
            basic=basic,
            chance=chance,
            xpts=shot_value,
            initial=v0,
            value=value,
            created=value - v0,
            settled=points - value,
            fast=fast,
            opening=opening,
            zone=zone,
        )
    )


def run():
    with duckdb.connect() as d:
        d.execute("set threads=2;set memory_limit='1500MB';set timezone='UTC'")
        memory = {a: Memory() for a in ["full", "strict"]}
        latest = {k: pd.NaT for k in memory}
        stats = []
        trace = []
        coverage = []
        for y in range(2015, 2027):
            x = d.sql(f"""select a.*,p.points,
              row_number() over (partition by a.game_id,a.source_row order by action_id)=1 as opening
              from '{CACHE}/actions_{y}.parquet' a left join
              (select game_id,source_row,points from '{CACHE}/states.parquet' where season={y}) p
              using(game_id,source_row)
              order by a.available_at,a.game_id,action_id""").df()
            assert not x.duplicated(["game_id", "action_id"]).any()
            x["opening"] &= x.source_row.notna()
            lineup = (
                x[LINE + [f"d{i}" for i in range(1, 6)]]
                .fillna(-1)
                .to_numpy(dtype=np.int64)
            )
            x["valid"] = (
                (lineup.min(1) > 0)
                & (np.diff(np.sort(lineup, axis=1), axis=1) > 0).all(1)
                & (lineup[:, :5] == x.actor.fillna(-1).to_numpy()[:, None]).any(1)
            )
            coverage.append(
                [
                    y,
                    len(x),
                    x.shot.sum(),
                    (x.shot & x.valid).sum(),
                    (x.shot & x.source_row.notna()).sum(),
                    x.opening.sum(),
                    (x.opening & x.valid).sum(),
                ]
            )
            for arm in memory:
                blocks = []
                for month, g in x.groupby(x.available_at.dt.strftime("%Y-%m")):
                    if pd.notna(latest[arm]):
                        assert latest[arm] < g.available_at.min()
                    trace.append(
                        [arm, month, latest[arm], g.available_at.min(), len(g)]
                    )
                    z = estimate(memory[arm], g, arm)
                    blocks.append(z)
                    closed = g.loc[(arm == "full") | g.trusted, "available_at"].max()
                    if pd.notna(closed):
                        latest[arm] = closed
                val = pd.concat(blocks, ignore_index=True)
                assert np.array_equal(val.opening, x.opening)
                out = pd.concat(
                    [
                        x[
                            [
                                "season",
                                "game_id",
                                "available_at",
                                "action_id",
                                "shot",
                                "actor",
                                "valid",
                                "trusted",
                                "made_points",
                                "points",
                                "team",
                                "three",
                                "rim",
                                "turnover",
                                "ft",
                                "inbound",
                                *LINE,
                            ]
                        ],
                        val,
                    ],
                    axis=1,
                )
                out.to_parquet(CACHE / f"values_{arm}_{y}.parquet", index=False)
                for scope, mask in [
                    ("all", np.ones(len(x), bool)),
                    ("strict", x.trusted.to_numpy()),
                ]:
                    w = out[mask & out.shot]
                    ytrue = (w.made_points > 0).astype(float)
                    p = out[mask & out.opening]
                    s = p[p.shot]
                    stats.append(
                        [
                            arm,
                            scope,
                            y,
                            len(w),
                            ((ytrue - w.basic) ** 2).sum(),
                            ((ytrue - w.chance) ** 2).sum(),
                            len(p),
                            ((p.points - p.initial) ** 2).sum(),
                            ((p.points - p.value) ** 2).sum(),
                            len(s),
                            ((s.points - s.initial) ** 2).sum(),
                            ((s.points - s.value) ** 2).sum(),
                            w.xpts.mean(),
                            w.made_points.mean(),
                        ]
                    )
            print(coverage[-1], flush=True)
    pd.DataFrame(
        trace, columns="arm month train_through first_observation actions".split()
    ).to_csv(OUT / "chronology.csv", index=False)
    pd.DataFrame(
        coverage,
        columns="season actions shots valid_shooter shots_linked valued_possessions valid_actor".split(),
    ).to_csv(OUT / "coverage.csv", index=False)
    scores = pd.DataFrame(
        stats,
        columns="arm scope season shots basic quality trips start post shot_trips pre_shot post_shot estimated actual".split(),
    )
    rows = []
    for (arm, scope), grp in scores.groupby(["arm", "scope"]):
        for year, z in [("heldout", grp[grp.season >= 2018]), *grp.groupby("season")]:
            for tag, baseline, method, total, power in [
                ("make_brier", "basic", "quality", "shots", 1),
                ("points_rmse", "start", "post", "trips", 0.5),
                ("shot_trip_rmse", "pre_shot", "post_shot", "shot_trips", 0.5),
            ]:
                rows.append(
                    [
                        arm,
                        scope,
                        year,
                        tag,
                        z[total].sum(),
                        (z[baseline].sum() / z[total].sum()) ** power,
                        (z[method].sum() / z[total].sum()) ** power,
                        (z[method] < z[baseline]).sum(),
                    ]
                )
    pd.DataFrame(
        rows,
        columns="arm scope season metric n reference estimate seasons_better".split(),
    ).to_csv(OUT / "value_checks.csv", index=False)


if __name__ == "__main__":
    run()
