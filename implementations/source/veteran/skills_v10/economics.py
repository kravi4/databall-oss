"""Chronological probability and dollar forecasts. All candidates are executed legs."""

import numpy as np
import pandas as pd
import pickle
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from scipy.stats import t as student
from scipy.special import logit
from veteran.skills_v8.risk import score
from .base import prior, read, ARMS, B, ROOT, save, csv


def run():
    rng = np.random.default_rng(10404)
    r = prior("risk").query("target=='surplus_m'")
    a = prior("recalibrated")
    prices = pd.read_csv(ROOT / "veteran/results/returns_players.csv")
    prices["rid"] = -prices.leg - 1
    rows = []
    scores = []
    screens = []
    dist = []
    bins = []
    for arm in ARMS:
        g = r.query("panel==@arm and method=='v8'").copy()
        u = r.query("panel==@arm and method=='phase'")[
            ["rid", "mean", "positive", "sd"]
        ].rename(columns={"mean": "mu", "positive": "phase_p", "sd": "scale"})
        f = read("cases/surplus_m__" + arm)
        g = g.merge(u, on="rid", validate="1:1").merge(
            f[
                [
                    "rid",
                    "team_id",
                    "move_date",
                    "v10_joint",
                    "v10_defense",
                    "v10_opportunity",
                    "opponent.resolved_raw",
                    "exposure",
                ]
            ],
            on="rid",
            validate="1:1",
        )
        g = g.merge(
            prices[prices.arm == arm][
                ["rid", "trade_id", "lag_cost", "lag_rate", "cap", "usd", "charge"]
            ],
            on="rid",
            validate="1:1",
        )
        g = g.merge(
            a[a.panel == arm]
            .pivot(index="rid", columns="method", values="forecast")
            .reset_index(),
            on="rid",
            how="left",
            validate="1:1",
        )
        g["label"] = (g.actual > 0).astype(int)
        g["logodds"] = logit(g.positive.clip(0.001, 0.999))
        phases = ["deadline", "draft", "offseason", "other"]
        for k in phases:
            g[k] = g.phase.eq(k) * 1.0
        g["feature"] = g.v10_joint - g["opponent.resolved_raw"]
        g["logscale"] = np.log(g.scale.clip(0.05))
        g["cost"] = g.lag_cost.fillna(0)
        tools = ["logodds"] + phases
        ext = ["feature", "logscale", "cost", "mu"]
        for y in range(2020, 2027):
            h = g[g.season == y]
            t = g[(g.season < y) & (g.label_at < h.cutoff.min())]
            assert t.label_at.max() < h.cutoff.min()
            sc = StandardScaler()
            x = sc.fit_transform(t[ext].fillna(0)).clip(-4, 4)
            z = sc.transform(h[ext].fillna(0)).clip(-4, 4)
            mod = LogisticRegression(C=0.25, max_iter=400).fit(t[tools], t.label)
            g.loc[h.index, "phase_logit"] = mod.predict_proba(h[tools])[:, 1]
            rich = LogisticRegression(C=0.25, max_iter=400).fit(
                np.c_[t[tools], x], t.label
            )
            g.loc[h.index, "stack"] = rich.predict_proba(np.c_[h[tools], z])[:, 1]
            m = Ridge(alpha=len(t) / 2).fit(np.c_[x, t[phases]], t.actual - t.mu)
            loc = h.mu + m.predict(np.c_[z, h[phases]])
            g.loc[h.index, "location"] = loc
            err = (t.actual - t.mu) / t.scale.clip(0.25)
            ratio = np.sqrt((err.pow(2).sum() + 80) / (len(t) + 80)).clip(0.6, 1.6)
            noise = student.ppf((np.arange(400) + 0.5) / 400, 5) * np.sqrt(0.6)
            with open(B / f"economics_{arm}_{y}.pkl", "wb") as file:
                pickle.dump((tools, ext, sc, mod, rich, m, ratio), file)
            for i, v in h.iterrows():
                q = t[t.phase == v.phase]
                raw = (q.actual - q.mu).to_numpy()
                locv = loc.loc[i]
                s = v.scale * ratio
                for k, atoms in [
                    ("student", locv + s * noise),
                    (
                        "empirical",
                        locv
                        + np.quantile(raw - raw.mean(), (np.arange(400) + 0.5) / 400),
                    ),
                ]:
                    d = score(atoms, np.ones(len(atoms)), v.actual, rng)
                    dist.append(
                        dict(
                            arm=arm,
                            season=y,
                            phase=v.phase,
                            model=k,
                            rid=v.rid,
                            actual=v.actual,
                            **d,
                        )
                    )
                    if k == "student":
                        g.loc[i, "student"] = d["positive"]
                        g.loc[i, "tail10"] = d["tail"]
            g.loc[h.index, "economic_through"] = str(t.label_at.max())
        g = g[g.season >= 2020].copy()
        assert len(g) == 834
        for k in [
            "v8",
            "phase_p",
            "platt",
            "beta",
            "isotonic",
            "partial",
            "phase_logit",
            "stack",
            "student",
        ]:
            p = g[k].clip(1e-6, 1 - 1e-6)
            assert p.notna().all()
            b = (p - g.label) ** 2
            ll = -np.log(np.where(g.label, p, 1 - p))
            fit = LogisticRegression(C=1000).fit(logit(p.values)[:, None], g.label)
            agg = (
                g.assign(pred=p)
                .groupby(pd.qcut(p, 10, duplicates="drop"), observed=True)
                .agg(n=("rid", "size"), pred=("pred", "mean"), obs=("label", "mean"))
                .reset_index(drop=True)
            )
            bins.append(agg.assign(arm=arm, model=k))
            gap = abs(agg.obs - agg.pred)
            scores.append(
                [
                    arm,
                    k,
                    len(g),
                    b.mean(),
                    ll.mean(),
                    fit.intercept_[0],
                    fit.coef_[0, 0],
                    np.average(gap, weights=agg.n),
                    gap.max(),
                ]
            )
        g["risk_adjusted"] = 0.75 * g.location + 0.25 * g.tail10
        g["flag"] = g.mu > 0
        for k in ["mu", "phase_logit", "stack", "platt", "location", "risk_adjusted"]:
            order = g.sort_values([k, "rid"], ascending=[False, True])
            pick = order.groupby("season").cumcount() < order.groupby(
                "season"
            ).flag.transform("sum")
            g["pick_" + k] = pick
            for cap in ["matched", 1, 5, 10, 25, "team", "positive"]:
                if cap == "matched":
                    h = order[pick]
                elif cap == "positive":
                    h = order[
                        order[k]
                        > (0.5 if k in ["phase_logit", "stack", "platt"] else 0)
                    ]
                elif cap == "team":
                    h = order.groupby(["season", "team_id"]).head(1)
                else:
                    h = order.groupby("season").head(cap)
                mu = h.location if k in ["location", "risk_adjusted"] else h.mu
                screens.append(
                    [
                        arm,
                        k,
                        cap,
                        len(h),
                        mu.mean(),
                        h.actual.mean(),
                        (h.actual <= 0).sum(),
                        (mu - h.actual).mean(),
                        (h.actual > 0).mean(),
                    ]
                )
        rows.append(g)
    z = pd.concat(rows)
    save(z, "economic")
    save(pd.concat(bins), "reliability")
    save(pd.DataFrame(dist), "distributions")
    csv(
        pd.DataFrame(
            scores, columns="arm model n brier logloss intercept slope ece mce".split()
        ),
        "probability",
    )
    csv(
        pd.DataFrame(
            screens,
            columns="arm model policy n forecast realized failed gap hit".split(),
        ),
        "screens",
    )
    print(pd.read_csv(B / "probability.csv").tail(9))


if __name__ == "__main__":
    run()
