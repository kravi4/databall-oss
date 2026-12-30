"""Matched player, transfer and team experiments with frozen baselines."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits
from ..court.evaluate import compare, FIELDS
from ..expansion import benchmark as base
from ..statrapm.features import profiles, load
from ..statrapm.conditional import compare as transfer_compare
from ..roster import models
from .profiles import SHOT, PVA, GRAV, PEER, EFFECT, PLAYER
from . import CACHE, PRIOR, OUT, RAPM, KEY

CONTEXT = PEER + EFFECT
BLOCKS = {
    "quality": SHOT,
    "chance_only": SHOT[:1],
    "finishing_only": SHOT[1:2],
    "mix_only": SHOT[2:],
    "gravity": GRAV,
    "direct": GRAV[:3],
    "proxy": GRAV[3:],
    "added_value": PVA,
    "context": CONTEXT,
    "together": PLAYER + EFFECT,
}
OLD = PRIOR / "statrapm" / "results"
COURT = PRIOR / "court" / "results"


def ridge(train, test, y, cols, extra, tracking=(), mode="team"):
    fields = cols + extra + list(tracking)
    sc = StandardScaler().fit(train[fields])
    weights = np.ones(len(fields))
    if extra:
        weights[len(cols) : len(cols) + len(extra)] = min(1, np.sqrt(4 / len(extra)))
    if tracking:
        weights[-len(tracking) :] = np.sqrt(6 / len(tracking))
    m = Ridge(
        alpha=len(train) * (1 if mode == "team" else 0.2), fit_intercept=mode != "team"
    )
    sample = (
        None if mode != "transfer" else train.peer_attempts / train.peer_attempts.mean()
    )
    m.fit(sc.transform(train[fields]) * weights, y, sample_weight=sample)
    z = sc.transform(test[fields])
    return m.predict((z if mode == "team" else z.clip(-5, 5)) * weights)


def teams():
    panel, _ = base.population()
    old = load("franchise_team_forecasts")
    franchise = load("franchise_team_features")
    history = load("history_team_features")
    draft = list(history.columns.difference(base.KEYS, sort=False)) + [
        "pick_net",
        "pick_count",
    ]
    updates = pd.read_csv(
        OUT / "team_features.csv", parse_dates=["move_date", "snapshot", "latest"]
    )
    x = panel.merge(
        franchise[base.KEYS + draft], on=base.KEYS, validate="one_to_one"
    ).merge(updates, on=KEY, validate="one_to_one")
    assert len(x) == 1914
    assert (x.snapshot < x.cutoff).all() and (
        x.latest.isna() | (x.latest < x.snapshot)
    ).all()
    context = []
    for kind in ["offseason", "claim", "signing"]:
        x[kind] = (x.mechanism == kind).astype(float)
        x[kind + "_rating"] = x[kind] * x.rolling_net
        context.extend([kind, kind + "_rating"])
    cols = base.VALUE + context + draft
    last = pd.read_csv(COURT / "predictions.csv", parse_dates=["move_date"])
    keep = [
        "trade_trained",
        "draft",
        "franchise",
        "history",
        "previous_surplus",
        "actual",
        "panel",
    ]
    prior = old[KEY + keep].merge(
        last[KEY + ["panel", "possessions", "reference"]],
        on=KEY + ["panel"],
        validate="one_to_one",
    )
    frames = []
    for (panel, year), fold in old.groupby(["panel", "season"]):
        y = "strict_target" if panel == "strict_subset" else "target"
        sub = x[x.arm == fold.arm.iloc[0]]
        test = sub[sub.season == year].merge(
            prior[prior.panel == panel], on=KEY, validate="one_to_one"
        )
        assert len(test) == len(fold)
        np.testing.assert_allclose(test.actual, test[y], atol=1e-6)
        train = sub[(sub.season < year) & (sub.label_at < test.cutoff.min())]
        f = test[
            KEY
            + [
                "season",
                "cutoff",
                "snapshot",
                "latest",
                "claims",
                "mechanism",
                "names",
                "possessions",
                "reference",
                *keep,
            ]
        ].copy()
        f["trained"] = train.label_at.max()
        for method, extra in {"replica": [], **BLOCKS}.items():
            f[method] = test.rolling_net + ridge(
                train, test, train[y] - train.rolling_net, cols, extra
            )
        np.testing.assert_allclose(f.replica, f.draft, atol=1e-6)
        frames.append(f.drop(columns="replica"))
    p = pd.concat(frames, ignore_index=True)
    p.to_csv(OUT / "team_forecasts.csv", index=False, float_format="%.8f")
    metrics = base.metrics(
        p,
        [
            "draft",
            "franchise",
            "history",
            "previous_surplus",
            "trade_trained",
            "possessions",
            "reference",
            *BLOCKS,
        ],
    )
    metrics.to_csv(OUT / "team_metrics.csv", index=False, float_format="%.8f")
    data = []
    for k, part in p.groupby("panel"):
        for sample, g in base.groups(part).items():
            if g.season.nunique() < 5:
                continue
            for method in BLOCKS:
                data.append([k, sample, *compare(g, "draft", method)])
            for prior in ["franchise", "possessions", "trade_trained"]:
                data.append([k, sample, *compare(g, prior, "together")])
    pd.DataFrame(data, columns=["panel", "group", *FIELDS]).to_csv(
        OUT / "team_changes.csv", index=False, float_format="%.8f"
    )


def inputs():
    x, tracking = profiles(models.inputs())
    # The roster carries a separate observation time. Keep it distinct from
    # the latest game that contributed to the new player estimates.
    x = x.rename(columns={"last_seen": "roster_last_seen"})
    assert not set(PLAYER + EFFECT).intersection(x.columns)
    p = pd.read_parquet(CACHE / "profiles.parquet")
    keys = ["season", "arm", "snapshot", "player_id"]
    x = x.merge(
        p[keys + PLAYER + ["last_seen"]], how="left", on=keys, validate="many_to_one"
    )
    assert (x.last_seen.isna() | (x.last_seen < x.snapshot)).all()
    d = pd.read_parquet(CACHE / "directions.parquet")
    # Expected changes for a teammate's attempts when the arrival is off ball.
    f = pd.concat(
        [d[KEY + ["peer", "after_min"]], d[EFFECT].mul(d.after_min, axis=0)], axis=1
    )
    f = (
        f.groupby(KEY + ["peer"], as_index=False)
        .sum()
        .rename(columns={"peer": "player_id"})
    )
    f[EFFECT] = f[EFFECT].div(f.after_min + 24, axis=0)
    x = x.merge(
        f[KEY + ["player_id"] + EFFECT],
        on=KEY + ["player_id"],
        how="left",
        validate="many_to_one",
    )
    x[PLAYER + EFFECT] = x[PLAYER + EFFECT].fillna(0)
    return x, tracking


def individuals(x, tracking):
    fields = ["actual_min", "actual_pra", "actual_stop", "actual_stocks"]
    cols = models.FEATURES + models.EXTRA
    runs = []
    for (arm, year), test in x[x.season >= 2018].groupby(["arm", "season"]):
        train = x[
            (x.arm == arm)
            & (x.season < year)
            & (x.label_at < test.cutoff.min())
            & ~x.released
        ]
        sub = test[
            [
                "rid",
                "season",
                "arm",
                "player_id",
                "display_name",
                "cutoff",
                "released",
                "mechanism",
                "last_seen",
                "snapshot",
                *fields,
            ]
        ].copy()
        sub["trained"] = train.label_at.max()
        for method, additional in {"baseline": [], **BLOCKS}.items():
            y = ridge(
                train,
                test,
                train[fields],
                cols,
                additional,
                tracking if arm == "full" else [],
                "player",
            )
            y[:, [0, 1, 3]] = np.maximum(y[:, [0, 1, 3]], 0)
            y[test.released.to_numpy()] = 0.0
            sub[[method + "_" + f for f in fields]] = y
        runs.append(sub)
    out = pd.concat(runs, ignore_index=True)
    old = pd.read_csv(OLD / "player_forecasts.csv").set_index("rid")
    previous = pd.read_csv(COURT / "individual_forecasts.csv").set_index("rid")
    rows = []
    for arm, z in out.groupby("arm"):
        for target in fields:
            expected = old.loc[
                z.rid, ("tracking_" if arm == "full" else "existing_") + target
            ]
            np.testing.assert_allclose(z["baseline_" + target], expected, atol=1e-6)
            w = z.assign(
                actual=z[target],
                roster=old.loc[z.rid, "existing_" + target].to_numpy(),
                court=previous.loc[z.rid, "all_" + target].to_numpy(),
                partner=previous.loc[z.rid, "partners_" + target].to_numpy(),
            )
            for label, g in [
                ("all", w),
                ("trade", w[w.mechanism == "trade"]),
                ("retained", w[~w.released]),
            ]:
                for name in BLOCKS:
                    rows.append(
                        [
                            arm,
                            label,
                            target,
                            *compare(g, "baseline_" + target, name + "_" + target),
                        ]
                    )
                for ref in ["roster", "court", "partner"]:
                    rows.append(
                        [arm, label, target, *compare(g, ref, "together_" + target)]
                    )
    out.to_csv(OUT / "player_forecasts.csv", index=False, float_format="%.8f")
    pd.DataFrame(rows, columns=["arm", "group", "metric", *FIELDS]).to_csv(
        OUT / "player_metrics.csv", index=False, float_format="%.8f"
    )


def transfer(x, tracking):
    future = (
        pd.read_parquet(RAPM / "validation.parquet")
        .query("effect=='amp'")
        .rename(
            columns={
                "attempts": "peer_attempts",
                "three_rate": "target_three",
                "efg": "target_efg",
                "assisted": "target_assisted",
            }
        )
    )
    prior = (
        pd.read_parquet(RAPM / "stats.parquet")
        .query("phase=='prior' and side=='own'")
        .copy()
    )
    prior["move_date"] = pd.to_datetime(prior.move_date)
    prior = prior[KEY + ["efg", "assisted", "three_rate"]].rename(
        columns={
            "efg": "base_efg",
            "assisted": "base_assisted",
            "three_rate": "base_three",
        }
    )
    g = x.merge(
        future[
            ["rid", "peer_attempts", "target_three", "target_efg", "target_assisted"]
        ],
        on="rid",
        validate="one_to_one",
    ).merge(prior, on=KEY, validate="many_to_one")
    frozen = pd.read_csv(OLD / "transfer_forecasts.csv").query("effect=='amp'")
    rows = []
    pred = []
    for arm, h in g.groupby("arm"):
        for target in ["efg", "assisted", "three"]:
            cols = (
                ["base_" + target] + models.FEATURES + models.EXTRA + ["amp_" + target]
            )
            runs = []
            for year, test in h[h.season >= 2018].groupby("season"):
                train = h[(h.season < year) & (h.label_at < test.cutoff.min())]
                out = test[["season", "rid", "arm", "cutoff"]].copy()
                out["trained"] = train.label_at.max()
                out["attempts"] = test.peer_attempts
                out["metric"] = target
                out["actual"] = test["target_" + target]
                for method, extra in {"baseline": [], **BLOCKS}.items():
                    out[method] = ridge(
                        train,
                        test,
                        train["target_" + target],
                        cols,
                        extra,
                        tracking if arm == "full" else [],
                        "transfer",
                    )
                runs.append(out)
            a = pd.concat(runs, ignore_index=True)
            z = frozen[
                frozen.metric == ("three_rate" if target == "three" else target)
            ].set_index("rid")
            np.testing.assert_allclose(
                a.baseline,
                z.loc[
                    a.rid, "with_effect_tracking" if arm == "full" else "with_effect"
                ],
                atol=1e-6,
            )
            for method in BLOCKS:
                rows.append([arm, target, *transfer_compare(a, "baseline", method)])
            pred.append(a)
    pd.concat(pred).to_csv(OUT / "peer_forecasts.csv", index=False, float_format="%.8f")
    pd.DataFrame(rows, columns=["arm", "metric", *FIELDS[:7], *FIELDS[-2:]]).to_csv(
        OUT / "peer_metrics.csv", index=False, float_format="%.8f"
    )


@threadpool_limits.wrap(limits=1)
def run():
    teams()
    print("team predictions matched", flush=True)
    x, tracking = inputs()
    individuals(x, tracking)
    print("player predictions matched", flush=True)
    transfer(x, tracking)
    print("teammate predictions matched", flush=True)


if __name__ == "__main__":
    run()
