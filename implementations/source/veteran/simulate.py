"""Benchmark fixed role interactions, rotation changes and both together."""

import duckdb
import numpy as np
import pandas as pd
from warehouse.build import DB
from .benchmark import ROOT, KEY, predict, metrics
from .compare import load_sample, EXTRA
from .impact import IMPACT, read, build
from .prepare import prepare
from .rotation import run

KEYS = KEY + ["season", "arm"]
ROTATION = ["rotation_off", "rotation_def", "displaced", "arrival_min"]
SYNERGY = ["syn_off", "syn_def"]
VARIANTS = {
    "rapm": IMPACT,
    "fixed_pairs": IMPACT + ["fixed_off", "fixed_def"],
    "rotation": IMPACT + ROTATION,
    "joint": IMPACT + ROTATION + SYNERGY,
    "augmented": EXTRA["augmented"],
}


def compare(pred):
    """Whole-season paired bootstrap with common observations in both arms."""
    panels = {name: g.set_index(KEY).sort_index() for name, g in pred.groupby("panel")}
    full = panels["full"]
    strict = panels["strict_history"]
    pd.testing.assert_series_equal(full.actual, strict.actual)
    years = np.sort(full.season.unique())
    draws = np.random.default_rng(42).multinomial(
        len(years), np.ones(len(years)) / len(years), size=10000
    )
    sizes = full.groupby("season").size().loc[years].to_numpy()

    def rmse(x):
        sums = ((x - full.actual) ** 2).groupby(full.season).sum().loc[years].to_numpy()
        return np.sqrt(sums.sum() / sizes.sum()), np.sqrt(
            (draws @ sums) / (draws @ sizes)
        )

    rows = []

    def record(label, x, y):
        a, aa = rmse(x)
        b, bb = rmse(y)
        rows.append([label, a - b, *np.quantile(aa - bb, [0.025, 0.975])])

    for arm, frame in [("full", full), ("strict_history", strict)]:
        for name, base in [
            ("fixed_pairs", "rapm"),
            ("rotation", "rapm"),
            ("joint", "rapm"),
            ("joint", "rotation"),
            ("joint", "rolling"),
            ("joint", "augmented"),
        ]:
            record(f"{arm}_{name}_minus_{base}", frame[name], frame[base])
    for model in ("rapm", "fixed_pairs", "rotation", "joint"):
        record(f"{model}_full_minus_strict_history", full[model], strict[model])
    return pd.DataFrame(rows, columns=["comparison", "delta_rmse", "p025", "p975"])


def minute_review(minutes):
    # Realized exposures stay downstream of every fit.
    arrivals = minutes.loc[
        (minutes.status == "arrival") & (minutes.season >= 2018)
    ].copy()
    moves = read("player_features").rename(columns={"to_team_id": "team_id"})
    moves["move_date"] = pd.to_datetime(moves.move_date)
    arrivals = arrivals.merge(
        moves[KEYS + ["player_id", "workload", "player"]],
        on=KEYS + ["player_id"],
        validate="one_to_one",
        how="left",
    )
    with duckdb.connect(str(DB), read_only=True) as db:
        db.register("arrivals", arrivals)
        result = db.sql("""with dates as (
          select a.move_date,a.team_id,t.game_id from
          (select distinct move_date,team_id,season from arrivals) a join team_games t using(season,team_id)
          where t.competition='regular_season' and t.game_date>a.move_date
          qualify row_number() over(partition by a.move_date,a.team_id order by t.game_date,t.game_id)<=25
        )
        select a.*,count(*) games,coalesce(sum(p.minutes),0)/25 actual_min
        from arrivals a join dates d using(move_date,team_id)
        left join player_games p on d.game_id=p.game_id and a.team_id=p.team_id and a.player_id=p.player_id
        group by all order by all""").df()
    if (
        len(result) != len(arrivals)
        or result.games.ne(25).any()
        or result.workload.isna().any()
    ):
        raise ValueError("Incomplete player horizon")
    return result


def evaluate(sample, features, minutes, units):
    data = sample.merge(features, on=KEYS, how="left", validate="one_to_one")
    if (
        not np.isfinite(data[ROTATION + SYNERGY + ["fixed_off", "fixed_def"]])
        .all()
        .all()
    ):
        raise ValueError("Missing simulation output")
    pred = predict(data, VARIANTS)
    report = metrics(pred, VARIANTS)
    deltas = compare(pred)
    arrivals = minute_review(minutes)
    # Readable names are output metadata only.
    with duckdb.connect(str(DB), read_only=True) as db:
        names = db.sql(
            "select season,player_id,min(name) as player from player_names group by all"
        ).df()
    minutes = minutes.merge(
        names, how="left", on=["season", "player_id"], validate="many_to_one"
    )
    lookup = names.set_index(["season", "player_id"]).player.to_dict()
    units["lineup"] = [
        " / ".join(
            lookup.get((row.season, pid)) or str(pid)
            for pid in (row.o1, row.o2, row.o3, row.o4, row.o5)
        )
        for row in units.itertuples()
    ]
    for name, frame in [
        ("features", features),
        ("minutes", minutes),
        ("units", units),
        ("arrivals", arrivals),
        ("predictions", pred),
        ("metrics", report),
        ("differences", deltas),
    ]:
        frame.to_csv(
            ROOT / "results" / f"rotation_{name}.csv", index=False, float_format="%.8f"
        )
    print(
        report.loc[report.season == "overall"].pivot(
            index="model", columns="panel", values="rmse"
        )
    )
    print(deltas.to_string(index=False))
    for arm, sub in arrivals.groupby("arm"):
        print(
            arm,
            len(sub),
            sub[["workload", "after"]].sub(sub.actual_min, axis=0).abs().mean(),
        )


if __name__ == "__main__":
    prepare()
    build()
    sample = load_sample()
    evaluate(sample, *run(sample))
