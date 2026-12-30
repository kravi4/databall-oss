"""Walk-forward tests of frozen roster forecasts and new data blocks."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from ..expansion import benchmark as base
from ..statrapm.features import load
from . import SRC, OUT
from .pairs import KEY, TAGS
from .space import METRICS

PAIR = ["pair_" + side + "_" + stat for side in ["o", "d"] for stat in TAGS] + [
    "pair_new",
    "pair_known",
]
SPATIAL = ["proxy_" + c for c in METRICS]
OLD = ["old_" + c for c in METRICS]
SIM = [
    "hold",
    "base_shift",
    "partner_shift",
    "off_lift",
    "def_lift",
    "own_turn_change",
    "opp_turn_change",
]
BLOCKS = {
    "pairs": PAIR,
    "history_only": ["hold"],
    "possessions": SIM,
    "locations": OLD,
    "estimated": SPATIAL,
    "combined": PAIR + SPATIAL + OLD + SIM,
}


def compare(g, ref, name):
    totals = (
        pd.DataFrame(
            dict(
                year=g.season,
                n=1,
                old=(g[ref] - g.actual) ** 2,
                new=(g[name] - g.actual) ** 2,
            )
        )
        .groupby("year")
        .sum()
    )
    k = len(totals)
    w = np.random.default_rng(42).multinomial(k, np.full(k, 1 / k), size=10000)
    n, b, a = (w @ totals.to_numpy()).T
    cb = np.sqrt(totals.old.sum() / len(g))
    ca = np.sqrt(totals.new.sum() / len(g))
    return [
        ref,
        name,
        len(g),
        k,
        (totals.new < totals.old).sum(),
        cb,
        ca,
        ca - cb,
        *np.quantile(np.sqrt(a / n) - np.sqrt(b / n), [0.025, 0.975]),
    ]


FIELDS = "reference candidate cases seasons seasons_better base_rmse rmse delta low high".split()


def fit(train, test, y, core, extra, tracking, player=False):
    columns = core + extra + tracking
    scale = StandardScaler().fit(train[columns])
    mult = np.ones(len(columns))
    if extra:
        # Hold its penalty fixed in the diagnostic that removes all rotation changes.
        width = len(SIM) if extra == ["hold"] else len(extra)
        mult[len(core) : len(core) + len(extra)] = np.sqrt(min(1, 4 / width))
    if tracking:
        mult[-len(tracking) :] = np.sqrt(6 / len(tracking))
    model = Ridge(alpha=len(train) * (0.2 if player else 1), fit_intercept=player)
    model.fit(scale.transform(train[columns]) * mult, y)
    z = scale.transform(test[columns])
    return model.predict((z.clip(-5, 5) if player else z) * mult)


def features():
    x = pd.read_csv(OUT / "chains.csv", parse_dates=["move_date", "cutoff", "snapshot"])
    f = pd.read_csv(
        OUT / "spatial_features.csv", parse_dates=["move_date", "input_until"]
    )
    x = x.merge(f, on=KEY, validate="one_to_one")
    assert (x.input_until.isna() | (x.input_until < x.snapshot)).all()
    x["base_shift"] = x.single - x.hold
    x["partner_shift"] = x.partners - x.single
    x["off_lift"] = x.partners_own_pts - x.hold_own_pts
    x["def_lift"] = x.partners_opp_pts - x.hold_opp_pts
    for side in ["own", "opp"]:
        x[side + "_turn_change"] = (
            x["partners_" + side + "_turn"] - x["hold_" + side + "_turn"]
        )
    return x


@threadpool_limits.wrap(limits=1)
def run():
    data, _ = base.population()
    values = load("contract_team_features")
    trend, tracking = rotation_readonly()
    x = features()
    x = (
        x.merge(data, on=KEY + ["season", "cutoff"], validate="one_to_one")
        .merge(values[KEY + ["net"]], on=KEY, validate="one_to_one")
        .merge(trend[KEY + tracking], on=KEY, validate="one_to_one")
    )
    assert len(x) == 1914
    old = pd.read_csv(SRC / "team_forecasts.csv", parse_dates=["move_date"])
    cba = load("cba_team_forecasts")
    old = old.merge(
        cba[KEY + ["panel", "terms", "repriced"]],
        on=KEY + ["panel"],
        validate="one_to_one",
    )
    sim = pd.read_csv(SRC / "simulation.csv", parse_dates=["move_date"])
    old = old.merge(sim[KEY + ["sim"]], on=KEY, validate="many_to_one")
    ctx = []
    for mechanism in ["offseason", "claim", "signing"]:
        x[mechanism] = (x.mechanism == mechanism).astype(float)
        x[mechanism + "_rating"] = x[mechanism] * x.rolling_net
        ctx.extend([mechanism, mechanism + "_rating"])
    cols = base.VALUE + ctx + ["net"]
    forecasts = []
    for (panel, season), prev in old.groupby(["panel", "season"]):
        arm = prev.arm.iloc[0]
        target = "strict_target" if panel == "strict_subset" else "target"
        subset = x[x.arm == arm]
        test = subset[subset.season == season].merge(
            prev[
                KEY
                + [
                    "actual",
                    "surplus",
                    "tracking",
                    "sim",
                    "joint",
                    "trade_trained",
                    "terms",
                    "repriced",
                    "by_mechanism",
                ]
            ],
            on=KEY,
            validate="one_to_one",
        )
        train = subset[(subset.season < season) & (subset.label_at < test.cutoff.min())]
        np.testing.assert_allclose(test.actual, test[target], atol=1e-6)
        trk = tracking if arm == "full" else []
        out = test[
            KEY
            + [
                "season",
                "claims",
                "mechanism",
                "names",
                "actual",
                "trade_trained",
                "terms",
                "repriced",
                "surplus",
                "by_mechanism",
                "joint",
                "sim",
                "tracking",
                "hold",
                "single",
                "partners",
                "last_seen",
                "snapshot",
                "input_until",
                "kernel_until",
                "cutoff",
                "measured_min",
                "proxy_min",
            ]
        ].copy()
        out["panel"] = panel
        out["last_label"] = train.label_at.max()
        for method, extra in {"reference": [], **BLOCKS}.items():
            out[method] = test.rolling_net + fit(
                train, test, train[target] - train.rolling_net, cols, extra, trk
            )
        np.testing.assert_allclose(
            out.reference, out.tracking if trk else out.surplus, atol=1e-6
        )
        if trk:
            out["combined_without_tracking"] = test.rolling_net + fit(
                train,
                test,
                train[target] - train.rolling_net,
                cols,
                BLOCKS["combined"],
                [],
            )
        forecasts.append(out)
    f = pd.concat(forecasts, ignore_index=True)
    assert len(f) == 2229
    f.to_csv(OUT / "predictions.csv", index=False, float_format="%.8f")
    changes = []
    summary = []
    for panel, sample in f.groupby("panel"):
        names = [
            "surplus",
            "trade_trained",
            "by_mechanism",
            "terms",
            "repriced",
            "joint",
            "sim",
            "hold",
            "single",
            "partners",
            *BLOCKS,
        ]
        if panel == "full":
            names += ["tracking", "combined_without_tracking"]
        summary.append(base.metrics(sample, names))
        for label, g in base.groups(sample).items():
            if g.season.nunique() < 5:
                continue
            for method in BLOCKS:
                changes.append([panel, label, *compare(g, "reference", method)])
            for ref, candidate in [
                ("history_only", "possessions"),
                ("surplus", "combined"),
                ("hold", "single"),
                ("hold", "partners"),
                ("single", "partners"),
                ("sim", "partners"),
                ("trade_trained", "combined"),
            ]:
                changes.append([panel, label, *compare(g, ref, candidate)])
    pd.concat(summary).to_csv(OUT / "metrics.csv", index=False, float_format="%.8f")
    pd.DataFrame(changes, columns=["panel", "group", *FIELDS]).to_csv(
        OUT / "differences.csv", index=False, float_format="%.8f"
    )
    report = sampled(f)
    report.to_csv(OUT / "summary.csv", index=False, float_format="%.5f")


def sampled(f):
    rows = []
    for (panel, season), group in f.groupby(["panel", "season"]):
        for scope, g in [
            ("all", group),
            ("original_trades", group[group.mechanism == "trade"]),
        ]:
            rows.append(
                [
                    panel,
                    season,
                    scope,
                    len(g),
                    *[
                        np.sqrt(((g[c] - g.actual) ** 2).mean())
                        for c in [
                            "reference",
                            "pairs",
                            "possessions",
                            "locations",
                            "estimated",
                            "combined",
                            "partners",
                        ]
                    ],
                ]
            )
    return pd.DataFrame(
        rows,
        columns="panel season scope cases reference pairs possessions locations estimated combined partners".split(),
    )


def rotation_readonly():
    # Rebuild lagged tracking changes from frozen minute allocations without writing the old audit.
    r = pd.read_csv(SRC / "rotation.csv", parse_dates=["move_date"]).drop(
        columns="trk_coverage"
    )
    h = pd.read_parquet("var/statrapm/tracking.parquet").assign(arm="full")
    cols = [c for c in h if c not in ["arm", "season", "player_id"]]
    names = ["trk_" + c for c in cols]
    h = h.rename(columns=dict(zip(cols, names)))
    r = r.merge(
        h, on=["arm", "season", "player_id"], how="left", validate="many_to_one"
    )
    rates = r[names].fillna(0).mul((r.after - r.before) / 48, axis=0)
    return pd.concat([r[KEY], rates], axis=1).groupby(KEY, as_index=False).sum(), names


if __name__ == "__main__":
    run()
