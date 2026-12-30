"""Veteran groups retain original predictions. No subgroup refits."""

import pandas as pd
import numpy as np
from veteran.validation.score import Scores
from .benchmark import score, finish, B, PLAN, MODELS
from .data import TEAM, BASE, OUT, LINE, OLD, require


def post_move(f, panel, target):
    # Active arrivals in their first 25-game package window. Count each case once.
    players = panel[~panel.released][TEAM + ["player_id", "label_at", "kind"]].copy()
    rows = f.reset_index(drop=True).rename_axis("case_id").reset_index()
    if target == "unseen":
        rows = rows.rename(columns={"team": "team_id"}).melt(
            id_vars=["season", "game_id", "case_id", "team_id", "arm", "cutoff"],
            value_vars=LINE[:5],
            value_name="player_id",
        )
    if target == "opponent":
        rows = rows.rename(columns={"team": "team_id"})
    keys = ["season", "arm", "team_id"]
    if target != "opponent":
        keys += ["player_id"]
    joined = rows[["case_id", "cutoff", *keys]].merge(players, on=keys)
    hit = joined[(joined.cutoff > joined.move_date) & (joined.cutoff < joined.label_at)]
    return {"arrival_window": f.index.isin(hit.case_id)}


def main():
    panel = pd.read_csv(
        BASE / "veteran/results/projection_players.csv",
        usecols=TEAM
        + [
            "rid",
            "kind",
            "mechanism",
            "player_id",
            "released",
            "age_years",
            "injury_games",
            "prior_min",
            "label_at",
        ],
    )
    for c in ["move_date", "label_at"]:
        panel[c] = pd.to_datetime(panel[c], utc=True, format="mixed")
    (OUT / "cohorts").mkdir(exist_ok=True)
    a = Scores(OUT / "cohorts", PLAN)
    anchors = pd.read_csv(B / "anchors.csv")
    counts = []
    for target in [
        "actual_min",
        "actual_pra",
        "actual_stocks",
        "actual_stop",
        "net_rating",
        "rotation",
        "unseen",
        "opponent",
        "removal",
        "expansion",
    ]:
        for file in sorted((B / "cases").glob(target + "__*.parquet")):
            arm = file.stem.split("__")[1]
            f = pd.read_parquet(file).reset_index(drop=True)
            sub = anchors[(anchors.target == target) & (anchors.panel == arm)]
            if len(sub):
                refs = {k: (v, None) for k, v in zip(sub.scope, sub.anchor)}
            else:
                refs = {
                    "incumbent": ("anchor", None),
                    **{k: ("refit_" + k, None) for k in OLD},
                }
            weight = None if len(sub) else "weight"
            if target in ["unseen", "opponent", "removal", "expansion"]:
                masks = post_move(f, panel, target)
            elif target in ["net_rating", "rotation"]:
                packages = panel.groupby(TEAM).mechanism.first().reset_index()
                g = f[TEAM].merge(packages, on=TEAM, how="left", validate="m:1")
                require(g.mechanism.notna().all(), "unmatched package")
                masks = {
                    "package_" + k: g.mechanism.eq(k)
                    for k in ["trade", "signing", "claim", "offseason"]
                }
                if target == "rotation":
                    arrival = panel[~panel.released][
                        TEAM + ["player_id"]
                    ].drop_duplicates()
                    mask = (
                        f[TEAM + ["player_id"]]
                        .merge(arrival, how="left", indicator=True, validate="m:1")
                        ._merge.eq("both")
                    )
                    masks.update(arrivals=mask, returning=f.before.gt(0) & ~mask)
            else:
                g = f[TEAM + ["rid", "player_id", "released"]].merge(
                    panel, how="left", validate="1:1"
                )
                require(g.mechanism.notna().all(), "unmatched acquisition")
                active = ~g.released
                require(active.sum() == 1675, "arrival support")
                masks = {
                    "arrivals": active,
                    "offseason": active & g.mechanism.eq("offseason"),
                    "age32": active & g.age_years.ge(32),
                    "injury": active & g.injury_games.gt(0),
                    "low_minutes": active & g.prior_min.lt(10),
                }
                masks.update(
                    {k: active & g.kind.eq(k) for k in ["trade", "signing", "claim"]}
                )
                masks.update(
                    {
                        "inseason_" + k: active & g.mechanism.eq(k)
                        for k in ["trade", "signing"]
                    }
                )
            for name, mask in masks.items():
                x = f[mask].copy()
                x["case_id"] = x.index
                key = target + "__" + name
                for m in MODELS:
                    forecast = x["v5_" + m]
                    counts.append(
                        [
                            target,
                            arm,
                            name,
                            m,
                            len(x),
                            x.season.nunique(),
                            x["v5_" + m + "_used"].sum(),
                            (forecast != x[refs["incumbent"][0]]).sum(),
                            np.sqrt(
                                np.average(
                                    (forecast - x.actual) ** 2,
                                    weights=x[weight] if weight else None,
                                )
                            ),
                        ]
                    )
                if x.season.nunique() >= 2:
                    score(a, x, key, arm, refs, ["case_id"], weight, save=False)
            print(target, arm, flush=True)
    result = finish(a)
    pd.DataFrame(
        counts,
        columns="target panel cohort variant n seasons used changed score".split(),
    ).to_csv(B / "cohorts.csv", index=False)
    result.to_csv(B / "cohort_tests.csv", index=False)
    print(len(result), len(a.aliases))


if __name__ == "__main__":
    main()
