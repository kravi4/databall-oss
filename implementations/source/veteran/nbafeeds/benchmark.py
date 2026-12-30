"""Paired expanding-window tests with an explicit fallback for unsupported decisions."""

import argparse
import os

import duckdb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

from ingest.nbafeeds import BASE, PROVIDERS, private
from ingest.nbafeeds.load import DB
from ..court.evaluate import compare, FIELDS
from ..shotvalue import KEY
from .baseline import frozen as fixed_inputs, refit

JOIN = ["season", "snapshot", "arm", "player_id"]
BOX = "ast tov stl blk rim assisted deep".split()
NATIVE = "databall_control"


def profiles(db, provider, requests, as_received=False):
    """Rate per 36 in the previous and current season, on games with an observation."""
    native = provider == NATIVE
    if native:
        source = (
            "UNPIVOT appearances ON "
            + ",".join(BOX)
            + " INTO NAME feature VALUE amount"
        )
        time = "available_at"
        filt = ""
    else:
        source = "SELECT * FROM player_games"
        time = (
            "greatest(available_at,received)"
            if as_received
            else "available_at + interval 2 day"
        )
        filt = " WHERE provider=? AND season BETWEEN ? AND ?"
    # Avoid materializing every NBA player at dates where they never enter a decision.
    by_person = "player_id" in requests
    query = f"""
        WITH eligible AS (SELECT game_id,player_id,season,trusted,minutes,feature,amount,
            {time} AS known FROM ({source}) {filt}),
        snapshots AS (SELECT DISTINCT season,snapshot,arm{",player_id" if by_person else ""} FROM cohort)
        SELECT s.season,s.snapshot,s.arm,a.player_id,feature,max(known) AS latest,
        36*sum(a.amount)/sum(a.minutes) AS rate,count(*) AS n
        FROM snapshots s JOIN eligible a ON a.season BETWEEN s.season-1 AND s.season
        {"AND s.player_id=a.player_id" if by_person else ""}
        AND a.known<s.snapshot AND (s.arm='full' OR a.trusted)
        GROUP BY ALL HAVING count(*)>=5 AND round(sum(a.minutes),8)>=60
    """
    # Each snapshot belongs to exactly one target season. Keep both source
    # seasons together and pivot before retaining the next set of aggregates.
    parts = []
    for season, block in requests.groupby("season", sort=False):
        # Bound hash aggregation by decision keys, keeping both seasons for each key.
        keys = JOIN if by_person else JOIN[:-1]
        block = block[keys].drop_duplicates().reset_index(drop=True)
        params = [] if native else [provider, int(season) - 1, int(season)]
        frames = []
        for start in range(0, len(block), 512):
            cohort = block.iloc[start:start + 512]
            frames.append(db.execute(query, params).df())
        p = pd.concat(frames, ignore_index=True)
        if p.empty:
            continue
        if not (p.latest < p.snapshot).all():
            raise ValueError("future observation")
        p["feature"] = provider + "_" + p.feature
        x = p.pivot(index=JOIN, columns="feature", values="rate")
        parts.append(x.join(p.groupby(JOIN).latest.max()))
    if not parts:
        return None
    result = pd.concat(parts).sort_index()
    return result[sorted(set(result.columns) - {"latest"}) + ["latest"]].reset_index()


def attach(player, team, rotation, profile):
    features = [c for c in profile if c not in JOIN + ["latest"]]

    def apply(rows):
        z = rows.merge(profile, on=JOIN, how="left", validate="many_to_one")
        assert not (z.latest >= z.snapshot).any()
        return z

    person = apply(player)
    r = apply(rotation)
    # Use only rotation changes specified before the move.
    delta = (r.after - r.before) / 48
    weighted = r[features].mul(delta, axis=0).where(delta.abs() > 1e-7)
    values = (
        pd.concat([r[KEY], weighted], axis=1).groupby(KEY)[features].sum(min_count=1)
    )
    values = values.join(r.groupby(KEY).latest.max())
    return (
        person,
        team.merge(values, on=KEY, how="left", validate="many_to_one"),
        features,
    )


def adjust(panel, fields):
    """Fit a correction to out-of-sample residuals, never to in-sample errors."""
    g = panel.reset_index(drop=True).copy()
    g["forecast"] = g.incumbent
    g["exposed"] = g[fields].notna().any(axis=1) & ~g.released
    g["used"] = False
    g["correction_through"] = pd.Series(
        pd.NaT, index=g.index, dtype="datetime64[ns, UTC]"
    )
    for year, test in g.groupby("season"):
        train = g[(g.season < year) & (g.label_at < test.cutoff.min()) & g.exposed]
        if len(train) < 30:
            continue
        mu = train[fields].mean()
        sd = train[fields].std()
        eligible = (train[fields].count() >= 30) & (sd > 1e-8)
        cols = eligible.index[eligible].tolist()
        if not cols:
            continue
        use = test[test[cols].notna().any(axis=1) & test.exposed]
        if use.empty:
            continue

        def matrix(w):
            # No prior sample or undefined measurements contribute no correction.
            return ((w[cols] - mu[cols]) / sd[cols]).clip(-4, 4).fillna(0).to_numpy()

        fit = Ridge(alpha=len(train) * max(1, len(cols) / 6), fit_intercept=False)
        fit.fit(matrix(train), train.actual - train.incumbent)
        prediction = use.incumbent + fit.predict(matrix(use))
        if g.metric.iloc[0] in ("actual_min", "actual_pra", "actual_stocks"):
            prediction = prediction.clip(lower=0)
        g.loc[use.index, "forecast"] = prediction
        g.loc[use.index, "used"] = True
        g.loc[use.index, "correction_through"] = train.label_at.max()
    assert not (g.correction_through >= g.cutoff).any()
    assert (g.trained_until < g.cutoff).all() and (g.snapshot < g.cutoff).all()
    return g


def prior_context(db, team, as_received):
    # Season totals cannot be restricted to the strict games. Keep this
    # sensitivity analysis outside both strict comparisons.
    context = db.execute("select * from prior_teams").df()
    if context.empty:
        return None
    context["season"] += 1
    context["known"] = (
        context[["received", "replay_after"]].max(axis=1)
        if as_received
        else context.replay_after
    )
    g = team[team.panel == "full"].copy()
    keys = ["season", "team_id"]
    features = []
    for feature, data in context.groupby("feature"):
        label = "prior_" + feature
        g = g.merge(
            data[keys + ["amount", "known"]],
            on=keys,
            how="left",
            validate="many_to_one",
        )
        g[label] = g.amount.where(g.known < g.snapshot)
        g = g.drop(columns=["known", "amount"])
        features.append(label)
    if g[features].notna().any().any():
        return g, features
    return None


def run(as_received=False, use_frozen=False):
    private(BASE)
    root = private(BASE / ("observed" if as_received else "replay"))
    player, team, refs, rotation = fixed_inputs() if use_frozen else refit()
    refs.sort_values(["panel", "metric", "rmse"]).to_csv(
        root / "references.csv", index=False
    )
    requests = pd.concat([player[JOIN], rotation[JOIN]]).drop_duplicates()
    trials = {}
    states = []
    with duckdb.connect(str(DB), read_only=True) as db:
        db.execute(
            "SET threads=1; SET timezone='UTC'; SET memory_limit='230MB'; SET preserve_insertion_order=false"
        )
        if db.execute("""
            select count(*) from audit where feed like 'stats/defense:%'
            and status='no_eligible_fields' and records>0
            and feed not in (select feed from audit where status='matched')
        """).fetchone()[0]:
            raise ValueError("Unmapped defense feed requires a fresh loader run")
        sensitivity = prior_context(db, team, as_received)
        if sensitivity is not None:
            context, context_fields = sensitivity
            trials["bdl_previous_team"] = (None, context, context_fields)
        for provider in [*PROVIDERS, NATIVE]:
            n = db.execute(
                "SELECT coalesce(sum(records),0) FROM inventory WHERE provider=?",
                [provider],
            ).fetchone()[0]
            count = db.execute(
                "SELECT count(*) FROM measurements WHERE provider=?", [provider]
            ).fetchone()[0]
            profile = profiles(db, provider, requests, as_received)
            if provider != NATIVE:
                states.append(
                    [provider, n, count, len(profile) if profile is not None else 0]
                )
            if profile is None:
                print(provider, "no eligible player histories")
                continue
            trials[provider] = attach(player, team, rotation, profile)
    pd.DataFrame(
        states, columns=["provider", "raw_rows", "measurements", "eligible_histories"]
    ).to_csv(root / "sources.csv", index=False)
    if all(p in trials for p in PROVIDERS):
        a, b = (trials[x] for x in PROVIDERS)

        def together(i, keys):
            x = a[i].merge(
                b[i][keys + b[2] + ["latest"]].rename(columns={"latest": "b_latest"}),
                on=keys,
                validate="one_to_one",
            )
            x["latest"] = x[["latest", "b_latest"]].max(axis=1)
            x = x.drop(columns="b_latest")
            assert not (x.latest >= x.snapshot).any()
            return x

        trials["combined"] = (
            together(0, ["rid", "metric", "panel", "season"]),
            together(1, KEY + ["panel"]),
            a[2] + b[2],
        )
    metric_rows = []
    cases = []
    reports = []
    frozen = []
    for frame in [player, team]:
        for (panel, metric), g in frame.groupby(["panel", "metric"]):
            error = np.sqrt(np.mean((g.incumbent - g.actual) ** 2))
            accepted = refs[(refs.panel == panel) & (refs.metric == metric)].rmse.min()
            np.testing.assert_allclose(error, accepted, atol=1e-6, rtol=0)
            frozen.append(
                [panel, metric, g.reference.iloc[0], len(g), g.season.nunique(), error]
            )
    ref_table = pd.DataFrame(
        frozen, columns=["panel", "metric", "model", "cases", "seasons", "rmse"]
    )
    ref_table.to_csv(root / "incumbents.csv", index=False)
    for variant, (people, teams, fields) in trials.items():
        for frame in (people, teams):
            if frame is None:
                continue
            for (panel, metric), data in frame.groupby(["panel", "metric"]):
                g = adjust(data, fields)
                for season, w in g.groupby("season"):
                    reports.append(
                        [
                            variant,
                            panel,
                            metric,
                            season,
                            len(w),
                            w.exposed.sum(),
                            w.used.sum(),
                        ]
                    )
                for name, scope in [("all", g), ("with_correction", g[g.used])]:
                    if scope.empty or not scope.used.any():
                        continue
                    stats = compare(scope, "incumbent", "forecast")
                    if scope.loc[scope.used, "season"].nunique() < 5:
                        stats[-2:] = [np.nan, np.nan]
                    metric_rows.append([variant, panel, metric, name, *stats])
                cases.append(g.drop(columns=fields).assign(source=variant))
    pd.concat(cases, ignore_index=True).to_parquet(
        root / "predictions.parquet", index=False
    )
    pd.DataFrame(
        reports, columns="source panel metric season cases exposed used".split()
    ).to_csv(root / "coverage.csv", index=False)
    summary = pd.DataFrame(
        metric_rows, columns=["source", "panel", "metric", "scope", *FIELDS]
    )
    summary.to_csv(root / "comparisons.csv", index=False)
    print(ref_table.to_string(index=False))
    print(
        summary.query("scope=='all'")[
            ["source", "panel", "metric", "base_rmse", "rmse", "delta", "low", "high"]
        ].to_string(index=False)
    )
    print("report directory", root)


if __name__ == "__main__":
    os.umask(0o077)
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("--as-received", action="store_true")
    arg.add_argument(
        "--frozen",
        action="store_true",
        help="Use the checksummed study forecasts and rotations",
    )
    options = arg.parse_args()
    with threadpool_limits(1):
        run(options.as_received, options.frozen)
