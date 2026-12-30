"""Observed destinations and matched historical screens, with explicit unsupported alternatives."""

from .base import B, ROOT, ARMS, parent, read, save, csv
from veteran.skills_v10.portfolio import frontier
from veteran.intelligence.choice import options, fit, FIELDS
from scipy.special import softmax
from scipy.stats import norm
import numpy as np
import pandas as pd


def choice():
    f = options()
    rows = []
    probs = []
    for (arm, y), g in f.groupby(["arm", "season"]):
        if y < 2018:
            continue
        t = f[(f.arm == arm) & (f.season < y) & (f.day < g.day.min())]
        b = fit(t)
        u = g[FIELDS].values @ b
        # Dirichlet smoothing over prior destinations, 29 alternative clubs per leg
        freq = g.team_id.map(t[t.chosen == 1].team_id.value_counts()).fillna(0).values
        effects = np.log(freq + 30)
        designs = {
            "uniform": np.zeros_like(u),
            "pooled": u,
            "team": u + effects,
            "reported": u + effects + g.named.values * np.log(3),
        }
        for k, x in designs.items():
            p = softmax(x.reshape(-1, 29), axis=1)
            a = g.chosen.values.reshape(-1, 29)
            d = p[a == 1]
            rank = 1 + (p > d[:, None]).sum(1) + 0.5 * ((p == d[:, None]).sum(1) - 1)
            rows.append(
                [
                    arm,
                    y,
                    k,
                    len(d),
                    -np.log(d).mean(),
                    ((p - a) ** 2).sum(1).mean(),
                    rank.mean(),
                    np.clip(
                        (5 - (p > d[:, None]).sum(1)) / (p == d[:, None]).sum(1), 0, 1
                    ).mean(),
                    g.named.sum(),
                ]
            )
            probs.append(
                g[
                    ["leg", "arm", "trade_id", "team_id", "season", "chosen", "named"]
                ].assign(model=k, probability=p.ravel())
            )
        np.save(B / f"utility_{arm}_{y}.npy", b)
    save(pd.concat(probs), "destinations")
    csv(
        pd.DataFrame(
            rows, columns="arm season model n logloss brier rank top5 named".split()
        ),
        "choice",
    )
    d = ROOT / "veteran/results"
    for name in [
        "intel_retrieval",
        "intel_deals",
        "cba_trade_screens",
        "market_slates",
    ]:
        csv(pd.read_csv(d / (name + ".csv")), name)
    h = pd.read_csv(ROOT / "veteran/intelligence/signals.csv")
    h["evidence"] = h.signal.map(
        {"offer": "reported offer", "negotiations": "reported negotiation"}
    ).fillna("other signal")
    h["executable"] = "unknown"
    h["rejection"] = "unknown"
    csv(h, "signals")


def run():
    choice()
    rng = np.random.default_rng(10407)
    ef = parent("economic").merge(
        read("insertion")[["panel", "rid", "forecast", "spread"]],
        on=["panel", "rid"],
        validate="1:1",
    )
    ef["rank12"] = ef.forecast - 0.25 * ef.spread
    ef["sel_rank12"] = ef.groupby(["panel", "season"]).rank12.rank(
        method="first", ascending=False
    ) <= ef.groupby(["panel", "season"]).flag.transform("sum")
    save(ef, "recommendations")
    ef = ef.drop(columns=["forecast", "spread"])
    stats = []
    prob = []
    movement = []
    portfolio = []
    bounds = []
    density = []
    for arm in ARMS:
        e = ef[ef.panel == arm].copy()
        for k in ["platt", "stack", "phase_logit", "prob"]:
            p = e[k].clip(1e-6, 1 - 1e-6)
            from sklearn.linear_model import LogisticRegression

            m = LogisticRegression(C=1000).fit(
                np.log(p / (1 - p)).values[:, None], e.label
            )
            tab = e.groupby(pd.qcut(p, 10, duplicates="drop"), observed=True).agg(
                n=("rid", "size"), expected=(k, "mean"), observed=("label", "mean")
            )
            prob.append(
                [
                    arm,
                    k,
                    len(p),
                    ((e.label - p) ** 2).mean(),
                    -np.log(np.where(e.label, p, 1 - p)).mean(),
                    m.intercept_[0],
                    m.coef_[0, 0],
                    np.average(abs(tab.expected - tab.observed), weights=tab.n),
                ]
            )
        for k in [
            "mu",
            "platt",
            "stack",
            "phase_logit",
            "rank11",
            "rank12",
            "location",
        ]:
            for name, sel in [
                ("annual", e["sel_" + k]),
                (
                    "day",
                    e.groupby("move_date")[k].rank(method="first", ascending=False)
                    <= e.groupby("move_date").flag.transform("sum"),
                ),
                (
                    "budget",
                    e.groupby("season")[k].rank(method="first", ascending=False) <= 10,
                ),
            ]:
                z = e[sel]
                stats.append(
                    [
                        arm,
                        name,
                        k,
                        len(z),
                        z.mu.mean(),
                        z.actual.mean(),
                        (z.mu - z.actual).mean(),
                        z.label.mean(),
                        z.cost.sum(),
                    ]
                )
        for (a, b), h in e.groupby(["flag", "sel_rank11"]):
            movement.append(
                [arm, a, b, len(h), h.mu.mean(), h.actual.mean(), h.label.mean()]
            )
        g = read("insertion").query("panel==@arm")
        for name, z in [
            ("phase", g),
            ("V11", parent("insertion").query("panel==@arm")),
            ("V12", g),
        ]:
            mu = z["mean"] if name == "phase" else z.forecast
            s = (z.sd if name == "phase" else z.spread).clip(0.001)
            q = (z.actual - mu) / s
            crps = s * (
                q * (2 * norm.cdf(q) - 1) + 2 * norm.pdf(q) - 1 / np.sqrt(np.pi)
            )
            for phase, h in [("all", z)] + list(z.groupby("phase")):
                j = h.index
                qq = q.loc[j]
                ss = s.loc[j]
                density.append(
                    [
                        arm,
                        phase,
                        name,
                        len(j),
                        np.sqrt(np.mean((mu.loc[j] - h.actual) ** 2)),
                        crps.loc[j].mean(),
                        norm.cdf(qq).mean(),
                        *(
                            (abs(qq) <= norm.ppf(0.5 + w / 2)).mean()
                            for w in [0.5, 0.8, 0.9, 0.95]
                        ),
                        (2 * 1.645 * ss).mean(),
                        (qq < -1.645).mean(),
                    ]
                )
        for frac in [0.1, 0.3, 0.5, 1]:
            for size in [5, 10, 20]:
                val = e.loc[e.sel_rank11, "actual"].mean() * (1 - frac)
                bounds.append([arm, frac, size, val - frac * size, val + frac * size])
    z = ef.merge(
        read("insertion")[["panel", "rid", "forecast", "spread"]],
        on=["panel", "rid"],
        validate="1:1",
    )
    for key, h in z.groupby(["panel", "season", "team_id", "move_date"]):
        a = rng.standard_normal((512, len(h)))
        b = rng.standard_normal((512, 1))
        for rho in [0, 0.4, 0.8]:
            shocks = (np.sqrt(rho) * b + np.sqrt(1 - rho) * a) * h.spread.values
            shocks -= shocks.mean(0)
            for cap in [0.1, 0.2, 0.35]:
                for score in frontier(h, shocks, cap):
                    portfolio.append([*key, rho, cap, *score])
    f = pd.DataFrame(
        portfolio,
        columns="arm season team_id day rho cap policy feasible selected expected realized variance tail objective cost".split(),
    )
    assert (f.cost <= f.cap + 1e-9).all()
    save(f, "frontier")
    a = (
        f.groupby(["arm", "rho", "cap", "policy"])
        .agg(
            n=("day", "size"),
            choice=("feasible", lambda s: (s > 1).sum()),
            active=("selected", lambda s: (s > 0).sum()),
            legs=("selected", "sum"),
            expected=("expected", "sum"),
            realized=("realized", "sum"),
            cost=("cost", "sum"),
        )
        .reset_index()
    )
    csv(a, "policies")
    for k, r, cols in [
        ("probability", prob, "arm model n brier logloss intercept slope ece"),
        ("movement", movement, "arm before after n expected realized hit"),
        ("screens", stats, "arm mode model n expected realized optimism hit cost"),
        ("bounds", bounds, "arm fraction size low high"),
        (
            "density",
            density,
            "arm phase model n rmse crps pit c50 c80 c90 c95 width90 tail",
        ),
    ]:
        csv(pd.DataFrame(r, columns=cols.split()), k)


if __name__ == "__main__":
    run()
