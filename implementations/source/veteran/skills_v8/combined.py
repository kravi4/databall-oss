"""Paired residual blocks and conditional accounting stress tests."""

import pandas as pd
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import pdist
from veteran.validation.score import holm, Scores
from .base import B, ROOT, ARMS, save, read, OUT, PLAN, TEAM
from .risk import score


def focus():
    a = pd.read_csv(B / "primary.csv").query(
        "scope=='incumbent' and target=='relocation'"
    )
    b = pd.read_csv(B / "rotation_scores.csv").query(
        "target=='arrivals' and panel=='strict' and model=='budget'"
    )
    c = (
        pd.read_csv(B / "risk_scores.csv")
        .query(
            "target=='surplus_m' and panel=='strict' and method=='gaussian' and metric=='crps'"
        )
        .assign(model="gaussian")
    )
    z = pd.concat([a, b, c])["target model n base score low high p_flip".split()].copy()
    assert len(z) == 3
    z["holm3"] = holm(z.p_flip)
    z["gain"] = 1 - z.score / z.base
    z["pass"] = (z.holm3 < 0.05) & (z.gain >= 0.005) & (z.high < 0)
    z.to_csv(B / "focused.csv", index=False)


def run():
    focus()
    legs = pd.read_csv(ROOT / "veteran/results/returns_players.csv")
    legs["rid"] = -legs.leg - 1
    rr = read("risk").query("target=='surplus_m'")
    outputs = []
    scenarios = []
    blocks = []
    rng = np.random.default_rng(7401)
    loc = OUT / "combined"
    loc.mkdir()
    scoring = Scores(loc, PLAN)
    for arm in ARMS:
        r = read("rotations").query("arm==@arm")
        f = read("cases/relocation__" + arm)
        if arm == "full":
            f["actions"] = f.prior_prediction
        a = f.merge(
            r[TEAM + ["player_id", "budget", "anchor", "partial", "cutoff", "actual"]],
            on=TEAM + ["player_id", "cutoff"],
            how="left",
            suffixes=("", "_min"),
            validate="1:1",
        )
        a["adjusted"] = a.actions.copy()
        a["raw"] = a.actions.copy()
        a["minutes8"] = a.budget.fillna(a.anchor)
        a["ratio"] = ((a.k_load.fillna(20)) / 36).clip(0, 1.5)
        a["raw"] = (a.v8_joint + a.ratio * (a.minutes8 - a.anchor).fillna(0)).clip(
            lower=0
        )
        a["adjusted"] = (a.actions + a.ratio * (a.minutes8 - a.anchor).fillna(0)).clip(
            lower=0
        )
        scoring.panel(
            a, "pra", arm, "actions", ["v8_joint", "raw", "adjusted"], ["case_id"]
        )
        a = a.dropna(subset=["actual_min"]).copy()
        a["correction"] = (a.budget - a.anchor) * a.ratio
        blocks.append(
            a[
                [
                    "arm",
                    "rid",
                    "season",
                    "actual",
                    "actual_min",
                    "budget",
                    "anchor",
                    "correction",
                    "actions",
                    "adjusted",
                    "cutoff",
                ]
            ]
        )
        w = read("cases/wins__" + arm)
        s = read("cases/surplus_m__" + arm)
        keys = ["rid", "arm", "player_id", "season", "team_id", "cutoff"]
        z = s.merge(
            w[keys + ["actual", "prior_prediction", "label_at"]],
            on=keys,
            suffixes=("", "_wins"),
            validate="1:1",
        )
        assert len(z) == len(s)
        z = z.merge(
            legs[
                [
                    "arm",
                    "rid",
                    "cap",
                    "charge",
                    "lag_rate",
                    "lag_cost",
                    "fraction",
                    "phase",
                ]
            ],
            on=["arm", "rid"],
            validate="1:1",
        )
        z["closed"] = z[["label_at", "label_at_wins"]].max(axis=1)
        z["base"] = z["opponent.resolved_raw"]
        np.testing.assert_allclose(
            (z.actual_wins / 25 - z.charge) * z.cap / 1e6, z.actual, atol=0.00001
        )
        cols = [
            "lag_rate",
            "lag_cost",
            "fraction",
            "prior_prediction",
            "base",
            "quality",
            "distance8",
            "scale",
        ]
        for year in range(2019, 2027):
            h = z[z.season == year]
            t = z[(z.season < year) & (z.closed < h.cutoff.min())]
            x = t[cols].fillna(0)
            mean = x.mean()
            sd = x.std().clip(lower=0.001)
            idx = (
                NearestNeighbors(n_neighbors=min(100, len(t)))
                .fit(((x - mean) / sd).clip(-4, 4))
                .kneighbors(
                    ((h[cols].fillna(0) - mean) / sd).clip(-4, 4), return_distance=False
                )
            )
            for (_, v), ix in zip(h.iterrows(), idx):
                hist = t.iloc[ix]
                W = (
                    v.prior_prediction
                    + (hist.actual_wins - hist.prior_prediction).to_numpy()
                )
                S = v.base + (hist.actual - hist.base).to_numpy()
                # Scale by fixed 5 million per coordinate for the joint energy score.
                for method, ws in [("paired", W), ("independent", rng.permutation(W))]:
                    u = np.c_[ws, S / 5]
                    es = (
                        np.linalg.norm(u - [v.actual_wins, v.actual / 5], axis=1).mean()
                        - pdist(u).sum() / len(u) ** 2
                    )
                    outputs.append(
                        [
                            arm,
                            year,
                            v.rid,
                            method,
                            es,
                            np.mean((ws > 0) & (S > 0)),
                            int(v.actual_wins > 0 and v.actual > 0),
                            np.cov(ws, S)[0, 1],
                            t.closed.max(),
                            v.cutoff,
                        ]
                    )
                for k in [20, 25, 30]:
                    # Ex post scenario uses actual cap for scoring only, no roster feasibility claim.
                    actual = (v.actual_wins / k - v.charge) * v.cap / 1e6
                    scenario = S + (1 / k - 1 / 25) * W * v.cap / 1e6
                    m = score(scenario, np.ones(len(W)), actual, rng)
                    scenarios.append(
                        [
                            arm,
                            year,
                            v.rid,
                            k,
                            v.phase,
                            actual,
                            m["mean"],
                            m["positive"],
                            m["tail"],
                            m["crps"],
                            m["brier"],
                            m["coverage90"],
                        ]
                    )
    scoring.finish().to_csv(B / "combined_scores.csv", index=False)
    save(pd.concat(blocks), "arrival_joint")
    u = pd.DataFrame(
        outputs,
        columns="arm season rid method energy positive actual covariance through cutoff".split(),
    )
    assert (u.through < u.cutoff).all()
    u["brier"] = (u.positive - u.actual) ** 2
    save(u, "joint_cases")
    u.groupby(["arm", "method"]).agg(
        n=("rid", "size"),
        energy=("energy", "mean"),
        brier=("brier", "mean"),
        covariance=("covariance", "mean"),
    ).to_csv(B / "joint_summary.csv")
    q = pd.DataFrame(
        scenarios,
        columns="arm season rid divisor phase actual forecast positive tail crps brier covered".split(),
    )
    save(q, "scenario_cases")
    q.groupby(["arm", "divisor", "phase"]).agg(
        n=("rid", "size"),
        actual=("actual", "mean"),
        prediction=("forecast", "mean"),
        crps=("crps", "mean"),
        brier=("brier", "mean"),
        coverage=("covered", "mean"),
    ).to_csv(B / "stress.csv")
    s = rr.merge(
        q[q.divisor == 25],
        left_on=["panel", "season", "rid"],
        right_on=["arm", "season", "rid"],
        suffixes=("", "_account"),
        validate="m:1",
    )
    assert len(s) == len(rr)
    s["flag"] = s["mean"] > 0
    s["nonpositive"] = s.actual <= 0
    s.groupby(["panel", "method", "flag"]).agg(
        n=("rid", "size"),
        expected=("mean", "mean"),
        observed=("actual", "mean"),
        failed=("nonpositive", "sum"),
        positive=("positive", "mean"),
    ).to_csv(B / "screen.csv")
    s.groupby(["panel", "method", "phase"]).agg(
        n=("rid", "size"),
        crps=("crps", "mean"),
        coverage=("coverage90", "mean"),
        brier=("brier", "mean"),
    ).to_csv(B / "conditional.csv")


if __name__ == "__main__":
    run()
