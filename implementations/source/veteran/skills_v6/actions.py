"""Shot probabilities, coarse action EPV and independent geometry diagnostic."""

import pandas as pd
import duckdb
import numpy as np
from .base import ROOT, B, OUT, Y, frame, save, require


def smooth(train, test, keys, metric, prior, n):
    f = train.groupby(keys)[metric].agg(["sum", "count"])
    z = test[keys].join(f, on=keys)
    return (z["sum"].fillna(0).to_numpy() + n * prior) / (
        z["count"].fillna(0).to_numpy() + n
    )


def run():
    d = duckdb.connect(str(ROOT / "var/databall.duckdb"), read_only=True)
    d.execute("set threads=2;set timezone='UTC'")
    d.execute(f"""copy (with scores as (select game_id,team team_id,sum(points) total from '{OUT}/pos_*.parquet' group by all)
 select g.season,g.game_id,g.team_id,g.pts,s.total,g.pts-s.total residual from team_games g left join scores s using(game_id,team_id) where g.competition='regular_season') to '{B}/reconciliation.parquet' (format parquet)""")
    coaches = d.execute(
        'select end_year as season,team_id,"order" as seq,coach,wins,losses from coaches'
    ).df()
    save(coaches, "coaches")
    tracking = d.execute(
        "select end_year as season,count(*) as tracking_rows,count(distinct player_id) as tracked_players from tracking group by 1"
    ).df()
    audit = []
    metrics = []
    bank = []
    shots = []
    for y in Y:
        c = frame(f"pos_{y}")
        a = pd.read_parquet(ROOT / f"var/shotvalue/actions_{y}.parquet")
        audit.append(
            [
                y,
                len(a),
                a.source_row.count(),
                a.shot.sum(),
                a.loc[a.shot, "x"].count(),
                a.loc[a.shot, "distance"].count(),
                a.loc[a.shot, "source_row"].count(),
                a.game_id.nunique(),
            ]
        )
        a = (
            a[a.source_row.notna()]
            .sort_values(["game_id", "source_row", "action_id"])
            .reset_index(drop=True)
        )
        keys = ["game_id", "source_row"]
        a["state"] = np.select(
            [
                a.turnover.fillna(False).astype(bool),
                a.ft.fillna(False).astype(bool),
                a.three.fillna(False).astype(bool),
                a.rim.fillna(False).astype(bool),
            ],
            [0, 1, 2, 3],
            4,
        )
        a["reward"] = a.made_points.fillna(0).where(a.shot, 0) + a.ft_made.fillna(
            False
        ).astype(float)
        a["prior"] = a.groupby(keys).reward.cumsum() - a.reward
        a = a.merge(c[keys + ["points"]], on=keys, validate="m:1")
        a["remaining"] = a.points - a.prior
        a["step"] = a.groupby(keys).cumcount().clip(upper=2)
        a["elapsed"] = np.searchsorted([7, 16, 21], a.start_sec - a.sec)
        a["zone"] = (
            np.searchsorted([3, 8, 15, 22, 26], a.distance.fillna(99))
            + a.three.fillna(False).astype(int) * 7
        )
        a["make"] = a.made_points.fillna(0).gt(0).astype(float)
        if bank:
            t = pd.concat(bank[-2:], ignore_index=True)
            require(t.available_at.max() < a.available_at.min(), "late action")
            a["value"] = smooth(
                t,
                a,
                ["state", "step", "elapsed", "inbound"],
                "remaining",
                t.remaining.mean(),
                60,
            )
            o = frame(f"epv_{y}")
            a = a.merge(o[keys + ["origin"]], on=keys, validate="m:1")
            a["choice"] = a.value - a.groupby(keys).value.shift().fillna(a.origin)
            a["terminal"] = a.groupby(keys).value.shift(-1).isna()
            a["unlinked_reward"] = (a.points - a.prior - a.reward).where(a.terminal, 0)
            a["change"] = (
                a.reward
                + a.unlinked_reward
                + a.groupby(keys).value.shift(-1).fillna(0)
                - a.value
            )
            # Choice is reported once at entry. Later action changes already include next-state value.
            a["entry"] = (a.value - a.origin).where(a.step == 0, 0)
            summed = (
                (a.entry + a.change).groupby([a.game_id, a.source_row]).transform("sum")
            )
            require(np.allclose(summed, a.points - a.origin), "action conservation")
            h = a[a.shot].copy()
            tr = t[t.shot]
            basic = smooth(tr, h, ["zone"], "make", tr.make.mean(), 100)
            ctx = smooth(tr, h, ["zone", "style", "elapsed"], "make", basic, 100)
            actor = smooth(tr, h, ["actor", "zone"], "make", ctx, 150)
            for k, v in [("zone", basic), ("context", ctx), ("shooter", actor)]:
                metrics.append(
                    [
                        y,
                        k,
                        len(h),
                        np.mean((v - h.make) ** 2),
                        np.mean(-h.make * np.log(v) - (1 - h.make) * np.log1p(-v)),
                    ]
                )
            h["shot_expected"] = ctx * (2 + h.three.fillna(False).astype(int))
            h["finishing"] = h.made_points - h.shot_expected
            h["shooter_probability"] = actor
            shots.append(
                h.groupby(["season", "actor"])
                .agg(
                    n=("shot", "size"),
                    expected=("shot_expected", "mean"),
                    finishing=("finishing", "mean"),
                )
                .reset_index()
            )
            a = a.join(h[["shot_expected", "finishing", "shooter_probability"]])
            save(
                a[
                    keys
                    + [
                        "actor",
                        "action_id",
                        "team",
                        "season",
                        "step",
                        "state",
                        "reward",
                        "unlinked_reward",
                        "entry",
                        "change",
                        "value",
                        "shot_expected",
                        "finishing",
                        "shooter_probability",
                    ]
                ],
                f"actions_{y}",
            )
            if y == 2016:
                linked = pd.read_parquet(ROOT / "var/court/linked.parquet")
                sk = (
                    frame("skills")
                    .query("arm=='full' and season==2016")
                    .set_index("player_id")
                )
                z = h.merge(
                    linked[
                        ["game_id", "action_id", "shooter", "spacing", "opponent_gap"]
                    ],
                    on=["game_id", "action_id"],
                    validate="1:1",
                )
                require(z.actor.eq(z.shooter).all(), "shot join")
                proxy = np.zeros(len(z))
                for col in ["o1", "o2", "o3", "o4", "o5"]:
                    proxy += (
                        z[col]
                        .map(sk.othree)
                        .fillna(0)
                        .where(z[col] != z.actor, 0)
                        .to_numpy()
                    )
                z["peer_proxy"] = proxy
                z[
                    [
                        "game_id",
                        "action_id",
                        "actor",
                        "peer_proxy",
                        "spacing",
                        "opponent_gap",
                        "zone",
                        "shot_expected",
                        "finishing",
                    ]
                ].to_parquet(B / "geometry.parquet", index=False)
                print(
                    "space",
                    len(z),
                    z.peer_proxy.corr(z.spacing),
                    z.peer_proxy.corr(z.opponent_gap),
                )
        bank = (
            bank
            + [
                a[
                    [
                        "actor",
                        "available_at",
                        "state",
                        "step",
                        "elapsed",
                        "inbound",
                        "remaining",
                        "zone",
                        "make",
                        "style",
                        "shot",
                    ]
                ]
            ]
        )[-2:]
        print(y, len(a), flush=True)
    pd.DataFrame(metrics, columns="season model n brier logloss".split()).to_csv(
        B / "shots.csv", index=False
    )
    pd.concat(shots).to_csv(B / "finishing.csv", index=False)
    audit = pd.DataFrame(
        audit,
        columns="season actions linked shots x_observed distance_observed linked_shots regular_games".split(),
    )
    audit.merge(tracking, on="season", how="left").merge(
        pd.read_csv(ROOT / "catalog/data/coverage.csv"), on="season", how="left"
    ).to_csv(B / "observability.csv", index=False)


if __name__ == "__main__":
    run()
