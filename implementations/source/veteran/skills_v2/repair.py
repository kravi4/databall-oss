"""Reconstruct the raw V1 joint fit independently from the saved V1 forecasts."""

import json
import tempfile
from pathlib import Path
import pandas as pd
import numpy as np
from veteran.skills.benchmark import team_signals, NAMES, KEY, TEAM, fit
from veteran.validation.score import Scores
from veteran.validation.snapshot import require
from .build import V1, OUT, HERE, BASE


def main():
    plan = json.loads((HERE / "plan.json").read_text())
    p = pd.read_parquet(V1 / "profiles.parquet")
    team = team_signals(BASE, p)
    old = pd.read_csv(V1 / "comparisons.csv")
    folder = OUT / "repaired"
    folder.mkdir(exist_ok=True)
    for r in old[old.model == "joint"].itertuples():
        file = f"{r.target}__{r.panel}.parquet"
        g = pd.read_parquet(V1 / "cases" / file)
        fields = ["season", "arm", "snapshot", "player_id"]
        if r.target.removeprefix("prior_") in ["net_rating", "original_trade"]:
            raw = g[TEAM].merge(team, on=TEAM, how="left", validate="1:1")
        else:
            raw = g[fields].merge(p[KEY + NAMES], on=KEY, how="left", validate="m:1")
        g[NAMES] = raw[NAMES]
        weight = r.weight if r.weight != "case" else None
        pred, used, end = fit(g, NAMES, r.reference, plan, weight)
        if r.loss == "binomial":
            pred[used] = pred[used].clip(0.001, 0.999)
        if r.target in ["actual_min", "actual_stocks", "actual_pra", "role_volume"]:
            pred[used] = np.maximum(pred[used], 0)
        g["corrected"] = pred
        g["corrected_used"] = used
        g["corrected_through"] = end
        g[
            [
                "season",
                "team_id",
                "move_date",
                "actual",
                "cutoff",
                "corrected",
                "corrected_used",
                "corrected_through",
                *NAMES,
            ]
        ].to_parquet(folder / file, index=False)
    print("V1 refits", len(list(folder.glob("*.parquet"))))


def paired():
    b = OUT / "bench"
    plan = json.loads((HERE / "plan.json").read_text())
    old = pd.read_csv(V1 / "comparisons.csv")
    with tempfile.TemporaryDirectory() as tmp:
        a = Scores(Path(tmp), plan)
        for r in old[old.model == "joint"].itertuples():
            file = f"{r.target}__{r.panel}.parquet"
            g = pd.read_parquet(b / "cases" / file)
            raw = pd.read_parquet(OUT / "repaired" / file)
            for col in ["season", "team_id", "move_date", "actual", "cutoff"]:
                require(g[col].equals(raw[col]), "misaligned corrected case")
            g["corrected"] = raw.corrected
            keys = (
                TEAM
                if r.target.removeprefix("prior_") in ["net_rating", "original_trade"]
                else ["season", "rid"]
                if "rid" in g
                else TEAM + ["player_id"]
            )
            weight = r.weight if r.weight != "case" else None
            a.panel(
                g,
                r.target,
                r.panel,
                "corrected",
                ["v2_joint", "v1_joint", r.reference],
                keys,
                weight,
                r.loss,
                "repair",
                save=False,
            )
        z = a.finish()
        require(len(z) == 201, "joint coverage")
        z.to_csv(b / "joint_repair.csv", index=False)


if __name__ == "__main__":
    main()
