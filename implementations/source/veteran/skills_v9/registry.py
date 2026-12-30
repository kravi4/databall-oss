import numpy as np
import pandas as pd
from veteran.validation.score import holm
from .base import B, ALL, read, TEAM, ROOT


def csv(k):
    return pd.read_csv(B / (k + ".csv"))


def run():
    c = csv("comparisons")
    r = csv("risk_scores")
    q = c.query(
        "target=='relocation' and panel=='strict' and model=='incumbent.v9_opportunity'"
    )
    s = c.query(
        "target=='net_rating' and panel=='strict_subset' and model=='incumbent.v9_structure'"
    )
    u = r.query(
        "target=='surplus_m' and panel=='strict' and method=='phase' and metric=='crps'"
    ).assign(loss="crps")
    z = pd.concat([q, u, s], ignore_index=True)[
        "target loss n base score low high p_flip".split()
    ]
    assert list(z.n) == [1675, 938, 743]
    z["holm3"] = holm(z.p_flip)
    z["gain"] = 1 - z.score / z.base
    m = read("cases/actual_min__strict")
    f = pd.read_csv(ROOT / "veteran/results/projection_players.csv")
    m = m.merge(
        f[["rid", "arm", "released"]].rename(columns={"released": "departed"}),
        on=["rid", "arm"],
        validate="1:1",
    )
    groups = []
    for k, t in m.groupby("departed"):

        def e(key):
            return np.mean((t.actual - t[key]) ** 2) ** 0.5

        groups.append([k, len(t), e("tracking"), e("v9_opportunity"), e("v9_joint")])
    a = pd.DataFrame(groups, columns="departed n base opportunity joint".split())
    a.to_csv(B / "minutes_guard.csv", index=False)
    assert a.n.iloc[0] == 1675
    sc = csv("screen").query("panel=='strict' and penalty==0").set_index("model")
    off = (
        csv("conditional")
        .query("target=='surplus_m' and phase=='offseason' and panel=='strict'")
        .set_index("method")
    )
    budget = read("actors").groupby(TEAM)[["pre", "post", "share0", "share1"]].sum()
    z["guard"] = [
        a.opportunity.iloc[0] - a.base.iloc[0] <= 0.1,
        abs(off.coverage.phase - 0.90) <= abs(off.coverage.v8 - 0.90)
        and sc.residual.phase >= sc.residual.v8,
        np.allclose(budget, [240, 240, 1, 1], rtol=0, atol=1e-6),
    ]
    z["pass_gate"] = z.guard & (z.holm3 < 0.05) & (z.high < 0) & (z.gain >= 0.005)
    z.to_csv(B / "focused.csv", index=False)
    print(z)
    p = read("profiles").query("arm=='strict'").copy()
    t = p.copy()
    t.season += 1
    h = p.merge(t, on=["player_id", "season"], suffixes=("", "_lag"))
    d = csv("metric_tests")
    rows = []
    for name in ALL:
        g = d[d.model == "add_" + name]
        corr = p[ALL].corr()[name].drop(name).abs()
        rows.append(
            [
                name,
                p[name].count(),
                p[name].std(),
                h[name].corr(h[name + "_lag"]),
                corr.idxmax(),
                corr.max(),
                (g.delta < 0).sum(),
                g.holm.min(),
                "experimental",
            ]
        )
    pd.DataFrame(
        rows, columns="metric n sd lag strongest correlation gains holm status".split()
    ).to_csv(B / "registry.csv", index=False)
    x = read("scenario")
    print(
        x.groupby("arm")[
            ["turnover", "retained", "minutes_mae", "mcse", "exact", "estimate"]
        ]
        .mean()
        .T
    )
    print(
        csv("replay")
        .groupby(["arm", "level"])[["anchor_rmse", "raw_rmse", "rmse"]]
        .mean()
    )


if __name__ == "__main__":
    run()
