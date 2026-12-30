"""Paired keep/deal scenarios and annual salary sensitivity for trade packages."""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from .benchmark import KEY
from .integrated import STRENGTH
from .impact import IMPACT
from .simulate import KEYS
from .compare import load_sample
from .transfer import RESULTS, load, transfer, score_transfer
from .scenarios import scenarios

BASE = IMPACT + STRENGTH
SIM = ["new_rotation_off", "new_rotation_def", "new_syn_off", "new_syn_def"]
TRANSFER = ["shooting_shift", "usage_shift"]
PRICE = ["lag_cost", "lag_missing"]
MODELS = {
    "rapm": IMPACT,
    "schedule_rapm": BASE,
    "fixed_pairs": IMPACT + ["fixed_off", "fixed_def"],
    "schedule": BASE + ["fixed_off", "fixed_def"],
    "strength_only": STRENGTH,
    "simulation": BASE + SIM,
    "transfer": BASE + TRANSFER,
    "basketball": BASE + SIM + TRANSFER,
    "coverage_control": BASE + SIM + TRANSFER + ["lag_missing"],
    "value": BASE + SIM + TRANSFER + PRICE,
}


def costs(legs):
    notes = pd.read_csv(
        "pipeline/evidence/bruce.csv",
        usecols=["trade_id", "season", "draft_pick_notes"],
    )
    # Review indicator only. Never use resolved selections, player names or conveyance.
    notes = notes[notes.season.str[:4].between("2014", "2025")]
    noted = set(notes.loc[notes.draft_pick_notes.notna(), "trade_id"])
    rows = []
    for (date, team), group in legs.groupby(KEY):
        signed = group.direction
        prior = group.prior_salary / group.prior_cap
        salary = group.retrospective_salary
        cap = group.cap.iloc[0]
        complete = salary.notna().all()
        rows.append(
            dict(
                move_date=date,
                team_id=team,
                destination=group.destination.iloc[0],
                incoming_names=" / ".join(sorted(group.loc[signed == 1, "player"])),
                outgoing_names=" / ".join(sorted(group.loc[signed == -1, "player"])),
                legs=len(group),
                cap=cap,
                prior_missing=prior.isna().sum(),
                lag_missing=float(prior.isna().any()),
                lag_cost=(prior * signed).sum() if prior.notna().all() else 0.0,
                salary_missing=salary.isna().sum(),
                salary_complete=complete,
                listed_in_usd=salary[signed == 1].sum() if complete else np.nan,
                listed_out_usd=salary[signed == -1].sum() if complete else np.nan,
                net_listed_usd=(salary * signed).sum() if complete else np.nan,
                asset_notes=group.trade_id.isin(noted).any(),
            )
        )
    return pd.DataFrame(rows)


def pricing(cases, cost):
    out = cases.merge(cost, on=KEY, validate="many_to_one")
    out["annual_cap_pct"] = 100 * out.net_listed_usd / out.cap
    # Illustrative annualized cap budget, assuming 25-game rating change persists.
    for points in (2, 5, 10):
        out[f"headroom_{points}_pct"] = points * out.scenario_delta - out.annual_cap_pct
    out["salary_only_view"] = np.select(
        [
            ~out.salary_complete,
            out[["headroom_2_pct", "headroom_10_pct"]].min(axis=1) > 0,
            out[["headroom_2_pct", "headroom_10_pct"]].max(axis=1) < 0,
        ],
        ["missing", "positive_across_grid", "negative_across_grid"],
        default="sensitive",
    )
    return out


def model_rows(data):
    frames = []
    for panel, arm, target in [
        ("full", "full", "target"),
        ("strict_history", "strict", "target"),
        ("strict_subset", "strict", "strict_target"),
    ]:
        sample = data[data.arm == arm]
        # Additional early folds are used only to calibrate uncertainty.
        for year in sorted(sample.season.unique())[1:]:
            test = sample[sample.season == year]
            train = sample[
                (sample.season < year) & (sample.label_at < test.cutoff.min())
            ]
            out = test[KEYS + ["trade_ids", "cutoff", "label_at", "rolling_net"]].copy()
            out["panel"] = panel
            out["actual"] = test[target]
            out["latest_label"] = train.label_at.max()
            out["training_n"] = len(train)
            for name, cols in MODELS.items():
                fit = make_pipeline(
                    StandardScaler(), Ridge(alpha=len(train), fit_intercept=False)
                )
                fit.fit(train[cols], train[target] - train.rolling_net)
                out[name] = test.rolling_net + fit.predict(test[cols])
                if name == "basketball":
                    keep = test[cols].copy()
                    keep[IMPACT + SIM + TRANSFER] = 0.0
                    out["keep"] = test.rolling_net + fit.predict(keep)
                    out["scenario_delta"] = out.basketball - out.keep
                    for case in ("half", "high"):
                        alt = test[cols].copy()
                        for key in SIM:
                            alt[key] = test[case + "_" + key]
                        alt[TRANSFER] = alt[TRANSFER].mul(test[case + "_ratio"], axis=0)
                        out[case + "_delta"] = (
                            test.rolling_net + fit.predict(alt) - out.keep
                        )
                    out["sign_stable"] = (out.half_delta * out.scenario_delta > 0) & (
                        out.high_delta * out.scenario_delta > 0
                    )

            frames.append(out.rename(columns={"rolling_net": "rolling"}))
    return pd.concat(frames, ignore_index=True)


def uncertainty(pred):
    rows = []
    for (panel, year), test in pred[pred.season >= 2018].groupby(["panel", "season"]):
        past = pred[
            (pred.panel == panel)
            & (pred.season < year)
            & (pred.label_at < test.cutoff.min())
        ]
        for name in ["schedule_rapm", "basketball", "value"]:
            error = (past.actual - past[name]).to_numpy()
            out = test[
                KEY + ["season", "panel", "cutoff", "actual", "strength_only"]
            ].copy()
            out["model"] = name
            out["forecast"] = test[name]
            out["calibration_n"] = len(error)
            out["calibrated_through"] = past.label_at.max()
            # Same frozen team-only comparator across models.
            threshold = test.strength_only + 3
            out["beat_by_3"] = (test.actual >= threshold).astype(int)
            count = (
                error[None, :] >= (threshold - test[name]).to_numpy()[:, None]
            ).sum(axis=1)
            out["probability"] = (count + 1) / (len(error) + 2)
            out["brier"] = (out.probability - out.beat_by_3) ** 2
            for level in [80, 90]:
                rank = min(len(error), int(np.ceil((len(error) + 1) * level / 100)))
                q = np.sort(abs(error))[rank - 1]
                out[f"low{level}"] = out.forecast - q
                out[f"high{level}"] = out.forecast + q
                out[f"covered{level}"] = (out.actual - out.forecast).abs() <= q
                out[f"width{level}"] = 2 * q
                out[f"score{level}"] = 2 * q + 2 * np.maximum(
                    0, (out.actual - out.forecast).abs() - q
                ) / (1 - level / 100)
            rows.append(out)
    return pd.concat(rows, ignore_index=True)


def differences(pred):
    by = {name: d.set_index(KEY).sort_index() for name, d in pred.groupby("panel")}
    full = by["full"]
    strict = by["strict_history"]
    pd.testing.assert_series_equal(full.actual, strict.actual)
    sizes = full.groupby("season").size().to_numpy()
    n = len(sizes)
    counts = np.random.default_rng(42).multinomial(n, np.ones(n) / n, size=10000)
    rows = []

    def score(x):
        s = ((x - full.actual) ** 2).groupby(full.season).sum().to_numpy()
        return np.sqrt(s.sum() / sizes.sum()), np.sqrt((counts @ s) / (counts @ sizes))

    def add(label, x, y):
        a, aa = score(x)
        b, bb = score(y)
        rows.append([label, a - b, *np.quantile(aa - bb, [0.025, 0.975])])

    for name in ("simulation", "transfer", "basketball", "value"):
        for panel, d in [("full", full), ("strict_history", strict)]:
            add(f"{panel}_{name}_minus_schedule_rapm", d[name], d.schedule_rapm)
        add(f"{name}_full_minus_strict_history", full[name], strict[name])
    add("full_value_minus_coverage_control", full.value, full.coverage_control)
    add("strict_value_minus_coverage_control", strict.value, strict.coverage_control)
    add("full_value_minus_basketball", full.value, full.basketball)
    return pd.DataFrame(rows, columns=["comparison", "delta_rmse", "p025", "p975"])


def main(rebuild=True):
    sample = load_sample()
    x, legs = load()
    players = transfer(x)
    cost = costs(legs)
    inc = players.groupby(KEYS, as_index=False)[TRANSFER].sum()
    if rebuild:
        scenarios(sample).to_csv(
            RESULTS / "value_scenarios.csv", index=False, float_format="%.9f"
        )
    sim = pd.read_csv(RESULTS / "value_scenarios.csv", parse_dates=["move_date"])
    raw = sim[sim.demand_scale == 1]
    features = pd.read_csv(
        RESULTS / "integrated_features.csv", parse_dates=["move_date"]
    )
    validated = features.merge(raw, on=KEYS, validate="one_to_one")
    if len(validated) != 460 or not np.allclose(
        validated[SIM], validated[[c[4:] for c in SIM]], atol=1e-6
    ):
        raise ValueError("Scenario replay failed")
    data = (
        sample.merge(
            features[KEYS + SIM + STRENGTH + ["fixed_off", "fixed_def"]],
            on=KEYS,
            validate="one_to_one",
        )
        .merge(inc, on=KEYS, validate="one_to_one")
        .merge(cost[KEY + PRICE], on=KEY, validate="many_to_one")
    )
    if len(data) != 460 or not np.isfinite(data[MODELS["value"]]).all().all():
        raise ValueError("Incomplete sample")
    for case, scale in [("half", 0.5), ("high", 1.5)]:
        alternative = sim[sim.demand_scale == scale].merge(
            raw[KEYS + ["arrival_min"]],
            on=KEYS,
            validate="one_to_one",
            suffixes=("", "_base"),
        )
        alternative[case + "_ratio"] = (
            alternative.arrival_min / alternative.arrival_min_base
        )
        for col in SIM:
            alternative[case + "_" + col] = alternative[col[4:]]
        data = data.merge(
            alternative[KEYS + [case + "_ratio"] + [case + "_" + c for c in SIM]],
            on=KEYS,
            validate="one_to_one",
        )
    if len(data) != 460 or not (raw.arrival_min > 0).all():
        raise ValueError("Incomplete sensitivity panel")
    all_rows = model_rows(data)
    pred = all_rows[all_rows.season >= 2018].copy()
    prev = pd.read_csv(
        RESULTS / "integrated_predictions.csv", parse_dates=["move_date"]
    )
    check = KEY + [
        "panel",
        "season",
        "actual",
        "schedule_rapm",
        "schedule",
        "strength_only",
    ]
    pd.testing.assert_frame_equal(
        prev[check], pred[check].reset_index(drop=True), atol=1e-7, check_dtype=False
    )
    intervals = uncertainty(all_rows)
    summary = intervals.groupby(["panel", "model"], as_index=False)[
        ["covered80", "covered90", "width80", "width90", "score80", "score90", "brier"]
    ].mean()
    rows = []
    for (panel, year), group in pred.groupby(["panel", "season"]):
        for name in MODELS:
            error = group[name] - group.actual
            rows.append(
                [panel, year, name, len(error), (error**2).sum(), error.abs().sum()]
            )
    scores = pd.DataFrame(rows, columns=["panel", "season", "model", "n", "sse", "sae"])
    scores = pd.concat(
        [
            scores,
            scores.groupby(["panel", "model"], as_index=False)[["n", "sse", "sae"]]
            .sum()
            .assign(season="overall"),
        ]
    )
    scores["rmse"] = np.sqrt(scores.sse / scores.n)
    scores["mae"] = scores.sae / scores.n
    diffs = differences(pred)
    packages = pricing(pred, cost)
    review = packages[packages.panel == "full"].merge(
        intervals[(intervals.panel == "full") & (intervals.model == "value")][
            KEY + ["low80", "high80", "probability"]
        ],
        on=KEY,
        validate="one_to_one",
    )
    review = review[
        [
            "move_date",
            "destination",
            "incoming_names",
            "outgoing_names",
            "keep",
            "basketball",
            "scenario_delta",
            "half_delta",
            "high_delta",
            "sign_stable",
            "value",
            "low80",
            "high80",
            "probability",
            "actual",
            "net_listed_usd",
            "annual_cap_pct",
            "asset_notes",
            "salary_only_view",
        ]
    ]
    for name, frame in [
        ("review", review),
        ("players", players),
        ("transfer_metrics", score_transfer(players)),
        ("salary_legs", legs),
        ("packages", packages),
        ("metrics", scores),
        ("differences", diffs),
        ("intervals", intervals),
        ("calibration", summary),
        ("features", data[KEYS + ["cutoff"] + MODELS["value"]]),
    ]:
        frame.to_csv(RESULTS / f"value_{name}.csv", index=False, float_format="%.8f")
    print(
        scores[scores.season == "overall"].pivot(
            index="model", columns="panel", values="rmse"
        )
    )
    print(summary.to_string(index=False))
    print(diffs.to_string(index=False))


if __name__ == "__main__":
    main()
