"""Run from the repository root with python -m veteran.benchmark."""

from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from warehouse.build import DB

ROOT = Path(__file__).parent
TEAM = "offense defense pace spacing assists boards turnovers".split()
PACKAGE = (
    TEAM
    + "incoming incoming_min net_min net_pts net_pm net_ast net_threes net_reb net_tov net_eff".split()
)
FIT = PACKAGE + "spacing_fit creation_fit rebound_fit efficiency_fit".split()
MODELS = {"team": TEAM, "additive": PACKAGE, "fit": FIT}
KEY = ["move_date", "team_id"]


def extract():
    with duckdb.connect(str(DB), read_only=True) as db:
        db.execute("set threads=4; set timezone='UTC'; set memory_limit='3GB'")
        db.execute((ROOT / "features.sql").read_text())
        tables = {
            name: db.sql(f"select * from {name} order by all").df()
            for name in ["player_features", "features", "outcomes", "packages"]
        }
        tables["coverage"] = (
            db.sql("""select p.season,count(*) packages,countif(projected_max>=10) workload_pass,
        countif(projected_max>=10 and horizon_n=25) eligible,
        countif(projected_max>=10 and strict_n=25) all_strict_outcomes
        from packages p join outcomes using(move_date,team_id) group by all order by 1""").df()
        )
        if db.sql(
            "select count(*) from masked where arm='strict' and model_tier<>'strict'"
        ).fetchall()[0][0]:
            raise ValueError("Strict mask failure")
    return tables


def paired(t):
    data = t["features"].merge(t["outcomes"], on=KEY, validate="many_to_one")
    data = data[(data.projected_max >= 10) & (data.horizon_n == 25)].copy()
    n = t["coverage"].eligible.sum()
    if (
        len(data) != 2 * n
        or data.duplicated(KEY + ["arm"]).any()
        or data.groupby(KEY).arm.nunique().ne(2).any()
        or not (
            (data.team_latest < data.cutoff)
            & (data.player_latest < data.cutoff)
            & (data.move_date < data.first_game)
            & (data.label_at > data.cutoff)
        ).all()
        or data[["target", "strict_target", "rolling_net"]].isna().any().any()
    ):
        raise ValueError("Unpaired, missing or non-temporal observations")
    return data


def predict(data, extra=None):
    rows = []
    for panel, arm, target in [
        ("full", "full", "target"),
        ("strict_history", "strict", "target"),
        ("strict_subset", "strict", "strict_target"),
    ]:
        sample = data[data.arm == arm]
        for year in sorted(sample.season.unique())[3:]:
            test = sample[sample.season == year]
            origin = test.cutoff.min()
            train = sample[(sample.season < year) & (sample.label_at < origin)]
            out = test[
                KEY + ["season", "trade_ids", "cutoff", "label_at", "strict_n"]
            ].copy()
            out["panel"] = panel
            out["train_n"] = len(train)
            out["latest_label"] = train.label_at.max()
            out["actual"] = test[target]
            out["rolling"] = test.rolling_net
            for name, cols in MODELS.items():
                model = make_pipeline(
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    StandardScaler(),
                    Ridge(alpha=25.0),
                )
                model.fit(train[cols], train[target])
                out[name] = model.predict(test[cols])
            # Exploratory follow-up. One training sample of shrinkage toward
            # zero on standardized coefficients, no estimated residual intercept.
            for name, cols in {"adjusted": FIT, **(extra or {})}.items():
                if name == "tracked" and arm != "full":
                    continue
                residual = make_pipeline(
                    SimpleImputer(strategy="median", keep_empty_features=True),
                    StandardScaler(),
                    Ridge(alpha=len(train), fit_intercept=False),
                )
                residual.fit(train[cols], train[target] - train.rolling_net)
                out[name] = test.rolling_net + residual.predict(test[cols])
            rows.append(out)
    return pd.concat(rows, ignore_index=True)


def metrics(pred, extra=None):
    rows = []
    for panel, d in pred.groupby("panel"):
        for season, s in [("overall", d), *d.groupby("season")]:
            for name in ["rolling", *MODELS, "adjusted", *(extra or {})]:
                if name == "tracked" and panel != "full":
                    continue
                if s[name].isna().any():
                    raise ValueError(name)
                errors = s[name] - s.actual
                rows.append(
                    [
                        panel,
                        season,
                        name,
                        len(s),
                        np.sqrt(np.mean(errors**2)),
                        errors.abs().mean(),
                        errors.mean(),
                    ]
                )
    return pd.DataFrame(
        rows, columns=["panel", "season", "model", "n", "rmse", "mae", "bias"]
    )


def differences(pred, impact=False):
    # Paired resampling keeps overlapping packages and trade legs in the same season.
    full = pred[pred.panel == "full"].set_index(KEY)
    strict = pred[pred.panel == "strict_history"].set_index(KEY).loc[full.index]
    if not np.allclose(full.actual, strict.actual):
        raise ValueError("Outcome mismatch")
    years = full.season.unique()
    counts = np.random.default_rng(42).multinomial(
        len(years), np.ones(len(years)) / len(years), size=10000
    )
    sizes = full.groupby("season").size().loc[years].to_numpy()

    def score(series):
        sums = (
            ((series - full.actual) ** 2)
            .groupby(full.season)
            .sum()
            .loc[years]
            .to_numpy()
        )
        return np.sqrt(sums.sum() / sizes.sum()), np.sqrt(
            (counts @ sums) / (counts @ sizes)
        )

    rows = []
    comparisons = [
        ("full_fit_minus_strict_history_fit", full.fit, strict.fit),
        ("full_fit_minus_additive", full.fit, full.additive),
        ("full_fit_minus_team", full.fit, full.team),
        ("full_fit_minus_rolling", full.fit, full["rolling"]),
        ("full_adjusted_minus_rolling", full.adjusted, full["rolling"]),
        (
            "full_rolling_minus_strict_history_rolling",
            full["rolling"],
            strict["rolling"],
        ),
    ]
    if impact:
        comparisons.extend(
            [
                ("full_rapm_minus_rolling", full.rapm, full["rolling"]),
                ("full_roles_minus_rolling", full.roles, full["rolling"]),
                ("full_combined_minus_rolling", full.combined, full["rolling"]),
                ("full_combined_minus_adjusted", full.combined, full.adjusted),
                ("full_combined_minus_rapm", full.combined, full.rapm),
                ("full_combined_minus_strict_history", full.combined, strict.combined),
                (
                    "strict_history_combined_minus_rolling",
                    strict.combined,
                    strict["rolling"],
                ),
                ("full_tracked_minus_combined", full.tracked, full.combined),
            ]
        )
    for label, a, b in comparisons:
        x, xs = score(a)
        y, ys = score(b)
        rows.append([label, x - y, *np.quantile(xs - ys, [0.025, 0.975])])
    return pd.DataFrame(rows, columns=["comparison", "delta_rmse", "p025", "p975"])


def main():
    tables = extract()
    sample = paired(tables)
    pred = predict(sample)
    results = metrics(pred)
    diffs = differences(pred)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    for key, frame in dict(
        coverage=tables["coverage"],
        predictions=pred,
        metrics=results,
        differences=diffs,
    ).items():
        frame.to_csv(out / f"{key}.csv", index=False, float_format="%.8f")
    path = Path("var/veteran")
    path.mkdir(exist_ok=True, parents=True)
    for key, frame in tables.items():
        frame.to_parquet(path / f"{key}.parquet", index=False)
    print(results[results.season == "overall"].to_string(index=False))
    print(diffs.to_string(index=False))


if __name__ == "__main__":
    main()
