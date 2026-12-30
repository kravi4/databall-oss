"""Refit incumbent models on their original training rows and check frozen outputs."""

from pathlib import Path
import numpy as np
import pandas as pd
from ..shotvalue import KEY, OUT
from ..shotvalue.evaluate import ridge, inputs, BLOCKS
from ..shotvalue.scorecard import teams, players, align
from ..court.arrivals import partner_rates
from ..statrapm.features import load
from ..roster import models
from ..expansion import benchmark as base

PLAYER_TARGETS = ["actual_min", "actual_pra", "actual_stop", "actual_stocks"]
PRIOR = Path(__file__).resolve().parents[1]


def comparisons():
    """Retrospective model selection is for reporting only."""
    for panel, metric, g, refs, extras in [*teams(), *players()]:
        if metric == "net_rating":
            for name in ["decision", "exchange", "intel", "market", "route", "returns"]:
                f = align(
                    PRIOR / "results" / (name + "_team_forecasts.csv"),
                    KEY + ["panel"],
                    pd.read_csv(OUT / "team_forecasts.csv").set_index(KEY + ["panel"]),
                    "actual",
                )
                for col in f.columns[f.columns.get_loc("actual") + 1 :]:
                    ref = name + "." + col
                    g = g.assign(**{ref: f.loc[g.index, col]})
                    refs = refs + [ref]
        for name in refs + extras:
            if g[name].isna().all():
                continue
            if not np.isfinite(g[name]).all():
                raise ValueError("partial reference " + name)
            yield (
                panel,
                metric,
                name,
                len(g),
                np.sqrt(np.mean((g[name] - g.actual) ** 2)),
            )


def team_refit():
    panel, _ = base.population()
    source = load("league_team_features").drop(columns="snapshot")
    prior = list(source.columns.difference(base.KEYS, sort=False))[:10]
    assert prior[-1] == "pick_count"
    x = panel.merge(source, on=base.KEYS, validate="one_to_one").merge(
        pd.read_csv(OUT / "team_features.csv", parse_dates=["move_date", "snapshot"])[
            KEY + ["snapshot", "finishing"]
        ],
        on=KEY,
        validate="one_to_one",
    )
    context = []
    for kind in ("offseason", "claim", "signing"):
        x[kind] = (x.mechanism == kind).astype(float)
        x[kind + "_rating"] = x[kind] * x.rolling_net
        context.extend([kind, kind + "_rating"])
    frozen = pd.read_csv(OUT / "league_forecasts.csv", parse_dates=["move_date"])
    draft = pd.read_csv(OUT / "team_forecasts.csv", parse_dates=["move_date"])
    frozen = frozen.merge(
        draft[KEY + ["panel", "finishing_only"]],
        on=KEY + ["panel"],
        validate="one_to_one",
    )
    frames = []
    for (p, y), f in frozen.groupby(["panel", "season"]):
        strict = p == "strict_subset"
        target = "strict_target" if strict else "target"
        ref = "finishing_only" if strict else "lottery_model_finishing_only"
        cols = (
            base.VALUE
            + context
            + prior
            + ([] if strict else ["top_four", "future_value", "future_picks"])
        )
        arm = x[x.arm == f.arm.iloc[0]]
        test = arm[arm.season == y].merge(
            f[KEY + ["actual", ref]], on=KEY, validate="one_to_one"
        )
        assert len(test) == len(f)
        train = arm[(arm.season < y) & (arm.label_at < test.cutoff.min())]
        v = test.rolling_net + ridge(
            train, test, train[target] - train.rolling_net, cols, ["finishing"]
        )
        np.testing.assert_allclose(test.actual, test[target], atol=1e-6)
        np.testing.assert_allclose(v, test[ref], atol=1e-6, rtol=0)
        frames.append(
            test[KEY + ["season", "cutoff", "label_at", "snapshot", "actual"]].assign(
                panel=p,
                metric="net_rating",
                incumbent=v,
                reference="draft_finishing_only" if strict else ref,
                trained_until=train.label_at.max(),
                released=False,
            )
        )
    return pd.concat(frames, ignore_index=True)


def player_refit():
    x, tracking = inputs()
    partners, columns = partner_rates()
    x = x.merge(partners, on=KEY + ["player_id"], how="left", validate="many_to_one")
    x[columns] = x[columns].fillna(0)
    frozen = pd.read_csv(OUT / "player_forecasts.csv").set_index(
        "rid", verify_integrity=True
    )
    court = pd.read_csv(PRIOR / "court/results/individual_forecasts.csv").set_index(
        "rid", verify_integrity=True
    )
    existing = pd.read_csv(PRIOR / "statrapm/results/player_forecasts.csv").set_index(
        "rid", verify_integrity=True
    )
    frames = []
    for (arm, y), test in x[x.season >= 2018].groupby(["arm", "season"]):
        train = x[
            (x.arm == arm)
            & (x.season < y)
            & (x.label_at < test.cutoff.min())
            & ~x.released
        ]
        for target in PLAYER_TARGETS:
            label = "mix_only"
            if target == "actual_stop":
                label = "existing" if arm == "full" else "direct"
            if target == "actual_stocks" and arm == "full":
                label = "partners"
            extra = columns if label == "partners" else BLOCKS.get(label, [])
            pred = ridge(
                train,
                test,
                train[target],
                models.FEATURES + models.EXTRA,
                extra,
                tracking if arm == "full" and label != "existing" else [],
                "player",
            )
            if target != "actual_stop":
                pred = pred.clip(min=0)
            pred[test.released.to_numpy()] = 0
            expected = {"partners": court, "existing": existing}.get(label, frozen)
            np.testing.assert_allclose(
                pred, expected.loc[test.rid, label + "_" + target], atol=1e-6, rtol=0
            )
            np.testing.assert_allclose(
                test[target], expected.loc[test.rid, target], atol=1e-6, rtol=0
            )
            frames.append(
                test[
                    KEY
                    + [
                        "rid",
                        "season",
                        "player_id",
                        "cutoff",
                        "snapshot",
                        "label_at",
                        "released",
                    ]
                ].assign(
                    actual=test[target],
                    panel=arm,
                    metric=target,
                    incumbent=pred,
                    reference=label,
                    trained_until=train.label_at.max(),
                )
            )
    return pd.concat(frames, ignore_index=True)


# Preselected from the preceding SportsDataHQ study. Never reselect from a
# feed correction, and keep the original reference errors in references.csv.
RECENT = {
    ("full", "net_rating"): "injury",
    ("strict_history", "net_rating"): "market",
    ("strict_subset", "net_rating"): "market",
    ("full", "actual_min"): "market",
    ("strict", "actual_min"): "market",
    ("strict", "actual_stocks"): "market",
    ("strict", "actual_stop"): "props",
    ("full", "wins"): "shots",
}


def with_recent(player, team, refs):
    if not (PRIOR / "provider/results/features.parquet").is_file():
        return player, team, refs
    from ..provider import benchmark as recent

    data = recent.features()
    add = []
    results = []
    for method, frame, keys in [
        (recent.teams, team, ["move_date", "team_id"]),
        (recent.players, player, ["rid"]),
        (recent.values, None, ["leg"]),
    ]:
        x = pd.concat(method(data), ignore_index=True)
        names = list(recent.RUNS)
        join = keys + ["panel", "metric", "season"]
        frozen = pd.read_csv(
            recent.OUT / (method.__name__ + ".csv"),
            parse_dates=["move_date"] if frame is team else None,
        )
        z = frozen.set_index(join, verify_integrity=True).loc[x.set_index(join).index]
        assert len(z) == len(frozen)
        np.testing.assert_allclose(
            x[names + ["actual"]], z[names + ["actual"]], atol=2e-6, rtol=0
        )
        if frame is None:
            assets = recent.assets("players")[
                ["arm", "season", "leg", "year_end", "dst"]
            ]
            frame = x.drop(columns=names).rename(
                columns={"day": "cutoff", "trained_through": "trained_until"}
            )
            frame = frame.assign(
                arm=frame.panel,
                rid=-frame.leg - 1,
                released=False,
                reference="sdhq.incumbent",
                incumbent=x.incumbent,
            )
            frame = frame.merge(
                assets, on=["arm", "season", "leg"], validate="many_to_one"
            ).rename(columns={"year_end": "label_at", "dst": "team_id"})
            frame["move_date"] = frame.cutoff.dt.tz_localize(None)
            frame["snapshot"] = pd.to_datetime(
                (frame.cutoff - pd.Timedelta(seconds=1)).dt.strftime("%Y-%m-01"),
                utc=True,
            )
        frame = frame.merge(
            x[join + names + ["actual", "trained_through"]].rename(
                columns={**{c: "sdhq." + c for c in names}, "actual": "checked"}
            ),
            on=join,
            validate="one_to_one",
        )
        assert len(frame) == len(x)
        np.testing.assert_allclose(frame.actual, frame.checked, atol=1e-6)
        assert (frame.trained_through < frame.cutoff).all()
        for (panel, metric), g in frame.groupby(["panel", "metric"]):
            for name in names:
                pred = g["sdhq." + name]
                add.append(
                    [
                        panel,
                        metric,
                        "sdhq." + name,
                        len(g),
                        np.sqrt(np.mean((pred - g.actual) ** 2)),
                    ]
                )
            if (panel, metric) in RECENT:
                key = "sdhq." + RECENT[panel, metric]
                frame.loc[g.index, "incumbent"] = g[key]
                frame.loc[g.index, "reference"] = key
                frame.loc[g.index, "trained_until"] = g.trained_through
        results.append(
            frame.drop(
                columns=["checked", "trained_through"] + ["sdhq." + k for k in names]
            )
        )
    team, player, values = results
    return (
        pd.concat([player, values], ignore_index=True),
        team,
        pd.concat([refs, pd.DataFrame(add, columns=refs.columns)], ignore_index=True),
    )
