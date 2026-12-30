"""Paired expanding-window comparison of old, pooled and acquisition-specific fits."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from ..valuation import MODELS
from ..simulate import KEYS
from .features import table
from .population import RESULTS

VALUE = MODELS["value"]
STRENGTH = MODELS["schedule_rapm"]
METHODS = [
    "rolling",
    "trade_trained",
    "pooled_strength",
    "pooled_value",
    "by_mechanism",
]
ID = ["team_id", "move_date"]
META = KEYS + [
    "cutoff",
    "label_at",
    "mechanism",
    "rolling_net",
    "target",
    "strict_target",
    "claims",
    "names",
]


def population():
    old = table("baseline")
    old["move_date"] = pd.to_datetime(old.move_date)
    frozen = pd.read_csv(RESULTS / "value_features.csv", parse_dates=["move_date"])
    old = old.merge(frozen[KEYS + VALUE], on=KEYS, validate="one_to_one").assign(
        mechanism="trade", claims=0, names=""
    )
    extra = table("additional")
    extra["move_date"] = pd.to_datetime(extra.move_date)
    for col in ["observed", "strength_at", "latest_rating"]:
        if (extra[col] >= extra.cutoff).any():
            raise ValueError(col)
    all_rows = pd.concat([old[META + VALUE], extra[META + VALUE]], ignore_index=True)
    if (
        len(old) != 460
        or len(extra) != 1480
        or not (all_rows.label_at > all_rows.cutoff).all()
    ):
        raise ValueError("Invalid horizon")
    # Keep a single prediction per identical 25-game team outcome. The earliest
    # cutoff wins. Old cases sort first for ties.
    all_rows = all_rows.sort_values(["cutoff", "team_id", "arm"], kind="stable")
    all_rows["duplicate_horizon"] = all_rows.duplicated(["arm", "team_id", "label_at"])
    # Preserve even the three original overlapping trade decisions for paired parity.
    all_rows.loc[all_rows.mechanism == "trade", "duplicate_horizon"] = False
    keep = all_rows[~all_rows.duplicate_horizon].copy()
    if (
        keep.duplicated(KEYS).any()
        or keep.groupby(ID).arm.nunique().ne(2).any()
        or not np.isfinite(keep[VALUE + ["rolling_net", "target", "strict_target"]])
        .all()
        .all()
    ):
        raise ValueError("Missing features or unpaired data")
    return keep, all_rows


def ridge(train, test, target, cols):
    scale = StandardScaler().fit(train[cols])
    fit = Ridge(alpha=len(train), fit_intercept=False).fit(
        scale.transform(train[cols]), train[target] - train.rolling_net
    )
    return test.rolling_net + fit.predict(scale.transform(test[cols]))


def predict(data, additions=None):
    frames = []
    for panel, arm, target in [
        ("full", "full", "target"),
        ("strict_history", "strict", "target"),
        ("strict_subset", "strict", "strict_target"),
    ]:
        sample = data[data.arm == arm].copy()
        # Allow a distinct regression-to-the-mean slope for each new acquisition setting.
        context = []
        for mechanism in ["offseason", "claim", "signing"]:
            sample[mechanism] = sample.mechanism.eq(mechanism).astype(float)
            sample[mechanism + "_rating"] = sample[mechanism] * sample.rolling_net
            context.extend([mechanism, mechanism + "_rating"])
        for year in range(2018, 2027):
            test = sample[sample.season == year]
            train = sample[
                (sample.season < year) & (sample.label_at < test.cutoff.min())
            ]
            trade = train[train.mechanism == "trade"]
            out = test[
                KEYS + ["mechanism", "cutoff", "label_at", "claims", "names"]
            ].copy()
            out["latest_label"] = train.label_at.max()
            out["panel"] = panel
            out["trade_n"] = len(trade)
            out["expanded_n"] = len(train)
            out["actual"] = test[target]
            out["rolling"] = test.rolling_net
            out["trade_trained"] = ridge(trade, test, target, VALUE)
            out["pooled_strength"] = ridge(train, test, target, STRENGTH)
            out["pooled_value"] = ridge(train, test, target, VALUE)
            out["by_mechanism"] = ridge(train, test, target, VALUE + context)
            for method, cols in (additions or {}).items():
                out[method] = ridge(train, test, target, VALUE + context + cols)
            frames.append(out)
    return pd.concat(frames, ignore_index=True)


def groups(p):
    return {
        "all": p,
        "original_trades": p[p.mechanism == "trade"],
        "added": p[p.mechanism != "trade"],
        **{key: p[p.mechanism == key] for key in ["signing", "claim", "offseason"]},
        "includes_claim": p[p.claims > 0],
    }


def metrics(pred, methods=METHODS):
    rows = []
    for panel, sample in pred.groupby("panel"):
        for season, part in [("overall", sample), *sample.groupby("season")]:
            for cohort, p in groups(part).items():
                if p.empty:
                    continue
                for name in methods:
                    errors = p[name] - p.actual
                    rows.append(
                        [
                            panel,
                            season,
                            cohort,
                            name,
                            len(p),
                            np.sqrt((errors**2).mean()),
                            errors.abs().mean(),
                            errors.mean(),
                        ]
                    )
    return pd.DataFrame(
        rows,
        columns=["panel", "season", "cohort", "method", "n", "rmse", "mae", "bias"],
    )


def changes(
    pred,
    methods=("pooled_value", "by_mechanism", "pooled_strength"),
    reference="trade_trained",
):
    full = pred[pred.panel == "full"].set_index(ID).sort_index()
    strict = pred[pred.panel == "strict_history"].set_index(ID).sort_index()
    pd.testing.assert_series_equal(full.actual, strict.actual)
    rows = []
    for label, p in groups(full).items():
        if p.season.nunique() < 5:
            continue
        sizes = p.groupby("season").size().to_numpy()
        years = len(sizes)
        draws = np.random.default_rng(42).multinomial(
            years, np.full(years, 1 / years), size=10000
        )

        def score(x):
            sums = ((x - p.actual) ** 2).groupby(p.season).sum().to_numpy()
            return np.sqrt(sums.sum() / sizes.sum()), np.sqrt(
                (draws @ sums) / (draws @ sizes)
            )

        def add(name, a, b):
            x, xs = score(a)
            y, ys = score(b)
            rows.append([label, name, x - y, *np.quantile(xs - ys, [0.025, 0.975])])

        counterpart = strict.loc[p.index]
        for method in methods:
            add(method + "_minus_" + reference, p[method], p[reference])
            add(method + "_full_minus_strict", p[method], counterpart[method])
            add(
                method + "_strict_minus_" + reference + "_strict",
                counterpart[method],
                counterpart[reference],
            )
    return pd.DataFrame(
        rows, columns=["cohort", "comparison", "delta_rmse", "p025", "p975"]
    )


def evaluate():
    data, all_rows = population()
    pred = predict(data)
    prior = pd.read_csv(RESULTS / "value_packages.csv", parse_dates=["move_date"])
    old = pred[pred.mechanism == "trade"].merge(
        prior[ID + ["panel", "actual", "value"]],
        on=ID + ["panel"],
        validate="one_to_one",
    )
    if (
        len(old) != 531
        or not np.allclose(old.actual_x, old.actual_y)
        or not np.allclose(old.trade_trained, old.value, atol=1e-6)
    ):
        raise ValueError("Prior benchmark parity")
    report = metrics(pred)
    coverage = table("expanded")
    coverage["move_date"] = pd.to_datetime(coverage.move_date)
    coverage = coverage.merge(
        all_rows.loc[all_rows.arm == "full", ID + ["duplicate_horizon"]],
        on=ID,
        how="left",
        validate="one_to_one",
    )
    coverage["decision"] = np.select(
        [coverage.horizon < 25, coverage.duplicate_horizon.eq(True)],
        ["censored", "duplicate_window"],
        default="included",
    )
    for name, frame in [
        ("forecasts", pred),
        ("metrics", report),
        ("differences", changes(pred)),
        ("packages", coverage),
        ("features", data[KEYS + ["mechanism", "cutoff", "rolling_net"] + VALUE]),
        ("events", table("candidates")),
        ("legs", table("sides")),
    ]:
        frame.to_csv(RESULTS / f"expanded_{name}.csv", index=False, float_format="%.8f")
    print(
        report[(report.season == "overall") & (report.panel != "strict_subset")]
        .pivot(index=["panel", "cohort", "n"], columns="method", values="rmse")
        .to_string()
    )


if __name__ == "__main__":
    evaluate()
