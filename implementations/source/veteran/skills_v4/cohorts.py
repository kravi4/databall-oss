"""Re-score saved forecasts without refitting on sparse acquisition subgroups."""

import json
import pandas as pd
import numpy as np
from veteran.skills_v2.build import BASE
from veteran.validation.score import Scores
from .benchmark import B, MODELS, score, finish, TEAM
from .state import OUT, HERE, require


def main():
    dest = OUT / "cohorts"
    dest.mkdir(exist_ok=True)
    a = Scores(dest, json.loads((HERE / "plan.json").read_text()))
    panel = pd.read_csv(
        BASE / "veteran/results/projection_players.csv",
        usecols=TEAM
        + [
            "rid",
            "player_id",
            "released",
            "kind",
            "mechanism",
            "age_years",
            "injury_games",
            "prior_min",
        ],
    )
    panel.move_date = pd.to_datetime(panel.move_date, utc=True)
    require(panel.rid.is_unique, "identity")
    anchors = pd.read_csv(B / "anchors.csv")
    groups = []
    scores = []
    for (target, arm), r in anchors.groupby(["target", "panel"]):
        if target not in [
            "actual_min",
            "actual_pra",
            "actual_stocks",
            "actual_stop",
            "net_rating",
        ]:
            continue
        f = pd.read_parquet(B / f"cases/{target}__{arm}.parquet")
        refs = {x.scope: (x.anchor, None) for x in r.itertuples()}
        if target == "net_rating":
            keys = TEAM
            meta = panel.groupby(keys).mechanism.first().reset_index()
            g = f.merge(meta, on=keys, how="left", validate="1:1")
            masks = {
                "package_" + m: g.mechanism.eq(m)
                for m in ["trade", "signing", "claim", "offseason"]
            }
        else:
            keys = ["season", "rid"]
            g = f.merge(
                panel,
                on=TEAM + ["rid", "player_id", "released"],
                how="left",
                validate="1:1",
            )
            active = ~g.released
            masks = {
                "arrivals": active,
                "offseason": active & g.mechanism.eq("offseason"),
                "inseason_trade": active & g.mechanism.eq("trade"),
                "inseason_signing": active & g.mechanism.eq("signing"),
                "age32": active & g.age_years.ge(32),
                "injury": active & g.injury_games.gt(0),
                "low_minutes": active & g.prior_min.lt(10),
            }
            masks.update(
                {k: active & g.kind.eq(k) for k in ["trade", "signing", "claim"]}
            )
            require(active.sum() == 1675, "arrival support")
        require(len(g) == len(f) and g.mechanism.notna().all(), "unmapped cohort")
        for name, mask in masks.items():
            x = g[mask].copy()
            years = x.season.nunique()
            groups.append([target, arm, name, len(x), years])
            for m in MODELS:
                forecast = x["v4_" + m]
                scores.append(
                    [
                        target,
                        arm,
                        name,
                        m,
                        len(x),
                        years,
                        int(x[m + "_used"].sum()),
                        int((forecast != x[refs["incumbent"][0]]).sum()),
                        np.sqrt(np.mean((forecast - x.actual) ** 2)),
                        *[
                            np.sqrt(np.mean((x[col] - x.actual) ** 2))
                            for col, _ in refs.values()
                        ],
                    ]
                )
            if years >= 2:
                score(
                    a,
                    x,
                    target + "__" + name,
                    arm,
                    refs,
                    keys,
                    "rmse",
                    None,
                    save=False,
                )
        print(target, arm, flush=True)
    result = finish(a)
    pd.DataFrame(groups, columns="target panel cohort n seasons".split()).to_csv(
        B / "cohort_counts.csv", index=False
    )
    t = pd.DataFrame(
        scores,
        columns=[
            "target",
            "panel",
            "cohort",
            "variant",
            "n",
            "seasons",
            "used",
            "changed",
            "V4",
            *refs.keys(),
        ],
    )
    t["delta"] = t.V4 - t.incumbent
    t["sparse"] = (t.n < 50) | (t.seasons < 5)
    t.to_csv(B / "cohorts.csv", index=False)
    result.to_csv(B / "cohort_tests.csv", index=False)
    print(len(t), len(result), len(a.aliases))


if __name__ == "__main__":
    main()
