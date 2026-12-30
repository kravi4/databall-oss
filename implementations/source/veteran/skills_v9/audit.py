"""Reconstruct parent metrics from frozen predictions before registration."""

import numpy as np
import pandas as pd
import json
from veteran.skills_v7.base import V1, V2, V3, V4, V5, V6, B as V7
from veteran.skills_v8.base import B as V8, ROOT, digest
from veteran.validation.run import check

D = ROOT / "var/skills_v9"


def run():
    for p in (V1, V2, V3, V4, V5, V6, V7, V8):
        print(p.name, len(check(p)["hashes"]))
    for f, h in json.loads((V8 / "registration.json").read_text())["inputs"][
        "files"
    ].items():
        assert digest(ROOT / f) == h, f
    for f in ["comparisons", "folds", "metric_tests", "cohorts"]:
        print(f, len(pd.read_csv(V8 / (f + ".csv"))))
    for row in pd.read_csv(V8 / "primary.csv").itertuples():
        g = pd.read_parquet(V8 / f"cases/{row.target}__{row.panel}.parquet")
        for k, v in [(row.reference, row.base), ("v8_joint", row.score)]:
            np.testing.assert_allclose(
                np.sqrt(
                    np.average(
                        (g.actual - g[k]) ** 2,
                        weights=None if row.weight == "case" else g[row.weight],
                    )
                ),
                v,
            )

    def rmse(g, k):
        return np.mean((g.actual - g[k]) ** 2) ** 0.5

    r = pd.read_parquet(V8 / "rotations.parquet").query("arm=='strict'")
    out = []
    for group, z in [("all", r), ("arrival", r[r.arrival.eq(True)])]:
        for k in ["anchor", "hurdle", "partial", "budget"]:
            out.append([group, k, len(z), rmse(z, k)])
    f = pd.read_parquet(V8 / "cases/relocation__strict.parquet")
    for k in ["actions", "v7_joint", "v8_joint"]:
        out.append(["PRA", k, len(f), rmse(f, k)])
    a = pd.read_parquet(V8 / "arrival_joint.parquet").query("arm=='strict'")
    j = f.merge(a[["rid", "correction"]], on="rid", how="left", validate="1:1")
    for k in ["actions", "v8_joint"]:
        j["estimate"] = (j[k] + j.correction.fillna(0)).clip(lower=0)
        out.append(["adjusted", k, len(j), rmse(j, "estimate")])
    d = pd.read_parquet(V8 / "risk.parquet")
    for (name, k), h in d.query(
        "panel=='strict' and method in ['local','quantile']"
    ).groupby(["target", "method"]):
        out.append([name, k, len(h), h.crps.mean()])
    u = d.query("panel=='strict' and method=='quantile' and target=='surplus_m'")
    s = u[u["mean"] > 0]
    assert (len(d), len(u), len(s), (s.actual <= 0).sum()) == (50260, 938, 156, 107)
    print(s[["mean", "actual"]].mean())
    legs = pd.read_csv(ROOT / "veteran/results/returns_players.csv").query(
        "arm=='strict'"
    )
    legs["rid"] = -legs.leg - 1
    print(
        u.merge(legs[["rid", "phase"]], on="rid", validate="1:1")
        .groupby("phase")
        .coverage90.mean()
    )
    x = pd.DataFrame(out, columns=["sample", "model", "n", "value"])
    np.testing.assert_allclose(
        x.value.iloc[:13],
        [
            8.44994,
            7.77437,
            7.74579,
            7.89797,
            7.76458,
            7.88966,
            7.82807,
            7.99777,
            5.72563,
            5.72427,
            5.74547,
            5.84159,
            5.87734,
        ],
        atol=0.00001,
    )
    print(x)
    x.to_csv(D / "bench/audit.csv", index=False)
    print(
        pd.read_csv(V5 / "coverage.csv").groupby("arm")[["games", "possessions"]].sum()
    )


if __name__ == "__main__":
    run()
