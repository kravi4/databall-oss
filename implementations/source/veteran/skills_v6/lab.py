"""Per-signal contribution, standalone, leave-one-out and season shuffle."""

import numpy as np
import pandas as pd
from .base import B, OUT, PLAN, require
from .features import ALL
from .bench import project
from veteran.validation.score import Scores


def run():
    loc = OUT / "lab"
    loc.mkdir(exist_ok=True)
    a = Scores(loc, PLAN)
    for row in pd.read_csv(B / "primary.csv").query("scope=='incumbent'").itertuples():
        g = pd.read_parquet(B / f"cases/{row.target}__{row.panel}.parquet")
        w = None if row.weight == "case" else row.weight
        g["naive"] = g[row.reference]
        for y in range(2019, 2027):
            test = g.season == y
            train = (g.season < y) & (g.label_at < g.loc[test, "cutoff"].min())
            if train.any():
                g.loc[test, "naive"] = np.average(
                    g.actual[train], weights=None if w is None else g.loc[train, w]
                )
        for mode, ref in [
            ("add", row.reference),
            ("drop", "v6_joint"),
            ("alone", "naive"),
            ("permute", row.reference),
        ]:
            values = {}
            for col in ALL:
                cols = [x for x in ALL if x != col] if mode == "drop" else [col]
                values[mode + "_" + col] = project(
                    g,
                    cols,
                    row.reference if mode == "drop" else ref,
                    w,
                    "rmse",
                    row.target,
                    mode == "permute",
                )[0]
            a.panel(
                pd.concat([g, pd.DataFrame(values)], axis=1),
                row.target,
                row.panel,
                ref,
                list(values),
                ["case_id"],
                w,
                "rmse",
                mode,
                save=False,
            )
        print(row.target, flush=True)
    z = a.finish()
    require(len(z) + len(a.aliases) == len(ALL) * 4 * 9, "lab")
    z.to_csv(B / "metric_tests.csv", index=False)


if __name__ == "__main__":
    run()
