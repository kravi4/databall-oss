"""Eligibility, study coverage and negative controls."""

import numpy as np
import pandas as pd
from .snapshot import require
from .score import designs


def archive(a):
    games = a.read("catalog/data/game_matrix.csv")
    require(games.game_id.is_unique, "duplicate game")
    counts = (
        games.assign(strict=games.tier.eq("strict"))
        .groupby("season")
        .agg(
            games=("game_id", "size"),
            strict=("strict", "sum"),
            events=("events", "sum"),
            rotations=("rotations", "sum"),
            lineups=("event_lineups", "sum"),
            coordinates=("coordinates", "sum"),
        )
    )
    require(
        list(counts.index) == list(range(2015, 2027))
        and counts.games.sum() == 15439
        and counts.strict.sum() == 12720,
        "game coverage changed",
    )
    g = a.csv("roster_players")
    require(
        g.rid.is_unique
        and not g.duplicated(["arm", "move_date", "team_id", "player_id"]).any(),
        "duplicate roster identity",
    )
    counts["arrivals_per_arm"] = g[g.arm == "full"].groupby("season").size()
    counts["role"] = np.where(counts.index < 2018, "development", "evaluation")
    counts.to_csv(a.out / "seasons.csv")
    games.to_parquet(a.out / "games.parquet", index=False)
    g[
        [
            "season",
            "rid",
            "team_id",
            "player_id",
            "arm",
            "move_date",
            "cutoff",
            "label_at",
            "released",
            "mechanism",
        ]
    ].to_parquet(a.out / "arrivals.parquet", index=False)
    registered = a.read("research/NBA-Veteran-Metrics-v2.csv")
    require(len(registered) == 304 and registered.id.is_unique, "original dictionary")
    registered["disposition"] = (
        "definition only - requires executable estimator, population and labeled target"
    )
    registered.to_csv(a.out / "dictionary.csv", index=False)
    cards = a.read("veteran/value_research/science/research_metrics.csv")
    require(cards.metric_id.is_unique and len(cards) == 46, "card register")
    links = {
        "01": "net_rating",
        "02": "own_efg",
        "03": "opp_efg",
        "04": "shot_game",
        "05": "amp_assisted_arrival",
        "06": "suppress_three_rate_arrival",
        "07": "amp_efg_attempt",
        "09": "amp_efg_arrival",
        "12": "actual_stop",
        "15": "actual_min",
        "16": "actual_pra",
        "17": "net_rating",
        "18": "availability",
        "19": "actual_pra",
        "20": "price_cap_share",
        "21": "original_trade",
        "22": "surplus_m",
    }
    cards["related_panel"] = cards.metric_id.map({"B" + k: v for k, v in links.items()})
    cards.loc[cards.metric_id.eq("B15"), "related_panel"] = "role_shooting"
    cards.loc[cards.metric_id.eq("B20"), "related_panel"] = "replacement_edge_rank"
    cards["disposition"] = np.select(
        [
            cards.metric_id.str.startswith("M"),
            cards.metric_id.isin(["B05", "B06"]),
            cards.related_panel.notna(),
        ],
        ["proposal only", "transfer proxy refit", "related endpoint only"],
        "no matching forecast target",
    )
    cards.to_csv(a.out / "claims.csv", index=False)


def shot(a):
    data = a.read("veteran/value_research/spec/math/folds.csv")
    require(
        len(data) == 234 and not data.duplicated(["model", "season", "arm"]).any(),
        "shot folds",
    )
    for arm, frame in data.groupby("arm"):
        for metric, field, weight, scale in [
            ("shot_game", "game_se", "sides", 100),
            ("shot_log", "log_loss", "attempts", 1),
        ]:
            x = frame.pivot(index="season", columns="model", values=field)
            w = frame.pivot(index="season", columns="model", values=weight)
            require(
                w.nunique(axis=1).eq(1).all() and x.notna().all().all(), "shot counts"
            )
            w = w.iloc[:, 0]
            if metric == "shot_game":
                s = np.sqrt(x.div(w, axis=0)) * scale
                # Store only fold errors and exposures. No per-case targets are recoverable.
                s["exposure"] = w
                a.panel(
                    s.reset_index(),
                    metric,
                    arm,
                    "event_both_100",
                    x.columns,
                    ["season"],
                    "exposure",
                    scope="aggregate_fold_rmse",
                )
            else:
                rows = []
                m, _ = designs(len(w), a.plan["bootstrap"], a.plan["seed"])
                for col in x:
                    diff = x[col] - x.event_both_100
                    lo, hi = np.quantile(
                        (m @ diff.to_numpy()) / (m @ w.to_numpy()), [0.025, 0.975]
                    )
                    rows.append(
                        [
                            arm,
                            col,
                            w.sum(),
                            x[col].sum() / w.sum(),
                            diff.sum() / w.sum(),
                            lo,
                            hi,
                        ]
                    )
                pd.DataFrame(
                    rows, columns="panel model attempts log_loss delta low high".split()
                ).to_csv(a.out / f"shot_log_{arm}.csv", index=False)


def summarize(a, z, files):
    for panel in ["full", "strict"]:
        q = z.query(
            "panel==@panel and target=='suppress_three_rate_arrival' and model=='with_effect'"
        )
        require(len(q) == 1, "primary missing")
    rows = []
    for (target, panel), g in z.groupby(["target", "panel"]):
        r = g.loc[g.score.idxmin()]
        rows.append(
            [
                target,
                panel,
                r.reference,
                r.base,
                r.model,
                r.score,
                r.delta,
                r.low,
                r.high,
                r.n,
                r.seasons,
                len(g),
            ]
        )
    pd.DataFrame(
        rows,
        columns="target panel reference base best_challenger score delta low high n seasons challengers".split(),
    ).to_csv(a.out / "leaders.csv", index=False, float_format="%.9g")
    # Every saved benchmark table is inventoried, including summary-only studies.
    inventory = []
    for f in files:
        if not f.endswith((".csv", ".parquet")):
            continue
        name = f.split("/")[-1]
        used = f in a.read_files
        typ = "loaded" if used else "context"
        if not used and any(
            word in name
            for word in [
                "scorecard",
                "metrics",
                "differences",
                "comparisons",
                "validation",
                "intervals",
                "pilot",
                "sensitivity",
                "_test.",
                "_tests.",
                "paired.",
            ]
        ):
            typ = "prior report only"
        inventory.append([f, files[f], typ])
    pd.DataFrame(inventory, columns="source sha256 use".split()).to_csv(
        a.out / "coverage.csv", index=False
    )
    paired = []
    for metric, g in z.groupby("target"):
        base = g[g.panel == "full"]
        for panel, h in g[g.panel != "full"].groupby("panel"):
            for row in base.merge(
                h, on="model", suffixes=("_full", "_strict")
            ).itertuples():
                paired.append(
                    [
                        metric,
                        row.model,
                        panel,
                        row.n_full,
                        row.n_strict,
                        row.score_full,
                        row.score_strict,
                        row.delta_full,
                        row.delta_strict,
                    ]
                )
    pd.DataFrame(
        paired,
        columns="target model strict_panel n_full n_strict score_full score_strict delta_full delta_strict".split(),
    ).to_csv(a.out / "strict.csv", index=False)
