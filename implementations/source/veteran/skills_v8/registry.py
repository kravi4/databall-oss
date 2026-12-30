import pandas as pd
import numpy as np
from scipy.stats import norm
from .base import B, OUT, ALL, read, M


def run():
    d = read("cases/relocation__strict")
    d[ALL].corr().to_csv(B / "correlations.csv")
    trial = pd.read_csv(B / "metric_tests.csv")
    st = pd.read_csv(B / "stability.csv").query("arm=='strict'")
    meta = [
        ("adjusted points", "points/100", "scoring contribution", "higher"),
        ("rim attempts", "events/100", "rim access", "context"),
        ("three attempts", "events/100", "perimeter volume", "context"),
        ("negative turnovers", "events/100", "ball retention", "higher"),
        ("assisted baskets", "events/100", "creation proxy", "context"),
        ("posterior point scale", "points/100", "uncertainty", "lower"),
        ("three log odds", "log odds", "three volume", "context"),
        ("regularized distance", "standardized", "origin shift", "context"),
        ("fixed interaction", "rate contrast", "directional fit", "context"),
        ("inverse variance", "unitless", "stability", "higher stability"),
        ("volume times team setup", "scaled", "role", "context"),
    ]
    out = []
    for name, (definition, unit, use, sign) in zip(ALL, meta):
        a = trial[(trial.model == "add_" + name)]
        u = a[a.target == "relocation"].iloc[0]
        out.append(
            dict(
                metric=name,
                version="8.0",
                definition=definition,
                unit=unit,
                use=use,
                direction=sign,
                status="experimental",
                eligible=d[name].count(),
                missing=d[name].isna().sum(),
                minimum_fit_rows=30,
                arrival_delta=u.delta,
                low=u.low,
                high=u.high,
                improved_tasks=(a.delta < 0).sum(),
                max_dependence=d[ALL].corr()[name].drop(name).abs().max(),
                lag_high=st.loc[
                    (st.metric == name) & (st.bin == 3), "correlation"
                ].mean(),
                source="annual lineup state"
                if name in M
                else "prior destination possession profile and player state",
                risk="shared role and exposure, no causal interpretation",
                unsupported="do not use for player ranking or contract pricing",
                fallback="standardized zero or control if no eligible input",
            )
        )
    pd.DataFrame(out).to_csv(B / "registry.csv", index=False)
    old = pd.read_csv(B / "folds.csv").query(
        "target=='relocation' and panel=='strict' and model=='incumbent.v8_joint'"
    )
    rot = pd.read_csv(OUT / "minutes/folds.csv").query(
        "target=='arrivals' and panel=='strict' and model=='budget'"
    )
    risk = (
        read("risk")
        .query("target=='surplus_m' and panel=='strict'")
        .groupby(["season", "method"])
        .crps.mean()
        .unstack()
    )
    risk["delta"] = risk.gaussian - risk.local
    risk["target"] = "surplus_m"
    power = []
    for g in [old, rot, risk]:
        sd = g.delta.std()
        n = len(g)
        mde = (norm.ppf(1 - 0.05 / 6) + norm.ppf(0.8)) * sd / np.sqrt(n)
        power.append(
            [
                g.target.iloc[0],
                n,
                sd,
                mde,
                2 ** (1 - (abs(g.delta) > 1e-10).sum().item()),
            ]
        )
    pd.DataFrame(power, columns="target years sd normal_mde minimum_p".split()).to_csv(
        B / "power.csv", index=False
    )
    z = read("rotations")
    for name in ["budget", "partial", "anchor"]:
        z[name + "_error"] = (z[name] - z.actual) ** 2
    z["departure"] = z.after.eq(0)
    z["arrival"] = z.arrival.eq(True)
    z.groupby(["arm", "season", "arrival", "departure"]).agg(
        n=("actual", "size"),
        y=("actual", "mean"),
        anchor=("anchor", "mean"),
        budget=("budget", "mean"),
        mse=("budget_error", "mean"),
        base=("anchor_error", "mean"),
    ).to_csv(B / "minute_groups.csv")
    # Compensation screen summarized at transaction level, each package gets one vote.
    a = pd.read_csv("veteran/results/returns_players.csv")
    a["rid"] = -a.leg - 1
    f = (
        read("risk")
        .query("target=='surplus_m'")
        .rename(columns={"panel": "arm"})
        .merge(
            a[["rid", "arm", "trade_id", "phase"]], on=["rid", "arm"], validate="m:1"
        )
    )
    f.groupby(["arm", "method", "trade_id", "phase", "season"]).agg(
        legs=("rid", "size"), crps=("crps", "mean"), brier=("brier", "mean")
    ).reset_index().groupby(["arm", "method", "phase"]).agg(
        packages=("legs", "size"),
        legs=("legs", "sum"),
        crps=("crps", "mean"),
        brier=("brier", "mean"),
    ).to_csv(B / "package_scores.csv")


if __name__ == "__main__":
    run()
