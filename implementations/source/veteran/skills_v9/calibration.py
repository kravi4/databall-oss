"""Historical fold calibration using only earlier, closed forecast errors."""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression, Ridge
from veteran.validation.score import designs, holm
from .base import B, read, save, old


def losses(u, v, stage):
    a = u.pivot(index=["season", "rid"], columns="method", values=v)
    assert a.notna().all().all()
    z = []
    for k in a.columns:
        diff = (a[k] - a.v8).groupby(level=0).agg(["sum", "size", "mean"])
        w, s = designs(len(diff), 10000, 7401)
        draws = w @ diff["sum"].to_numpy() / (w @ diff["size"].to_numpy())
        d = diff["mean"].to_numpy()
        z.append(
            [
                stage,
                k,
                v,
                len(a),
                a.v8.mean(),
                a[k].mean(),
                *np.quantile(draws, [0.025, 0.975]),
                (d < 0).sum(),
                np.mean(abs(s @ d) >= abs(d.sum()) - 1e-12),
            ]
        )
    return z


def run():
    d = read("risk")
    d["outcome"] = (d.actual > 0).astype(int)
    d["bin"] = (d.positive * 10).clip(upper=9).astype(int)
    d.groupby(["target", "panel", "method", "bin"]).agg(
        n=("rid", "size"), pred=("positive", "mean"), observed=("outcome", "mean")
    ).to_csv(B / "reliability.csv")
    group = ["target", "panel", "method", "phase"]
    d.groupby(group).agg(
        n=("rid", "size"),
        crps=("crps", "mean"),
        bias=("mean", lambda x: (x - d.loc[x.index, "actual"]).mean()),
        coverage=("coverage90", "mean"),
        width=("width90", "mean"),
        brier=("brier", "mean"),
        crossing=("crossing", "mean"),
    ).to_csv(B / "conditional.csv")
    summary = []
    recal = []
    prob = []
    screen = []
    selection = []
    for (target, panel), f in d.groupby(["target", "panel"]):
        for metric in ["crps", "brier", "logloss"] + [
            k for k in d if k.startswith(("coverage", "width", "interval", "pinball"))
        ]:
            for row in losses(f, metric, "historical"):
                summary.append([target, panel, *row])
        if target != "surplus_m":
            continue
        for method, g in f.groupby("method"):
            for risk in [0, 0.1, 0.25, 0.5, 1]:
                utility = (1 - risk) * g["mean"] + risk * g["tail"]
                select = g[utility > 0]
                screen.append(
                    [
                        panel,
                        method,
                        risk,
                        len(g),
                        len(select),
                        select["mean"].mean(),
                        select.actual.mean(),
                        (select.actual <= 0).sum(),
                        select.positive.mean(),
                        (select.actual - select["mean"]).mean(),
                    ]
                )
            for k in [1, 5, 10, 25]:
                a = (
                    g.sort_values(
                        ["season", "mean", "rid"], ascending=[True, False, True]
                    )
                    .groupby("season")
                    .head(k)
                )
                selection.append(
                    [
                        panel,
                        method,
                        k,
                        len(a),
                        a["mean"].mean(),
                        a.actual.mean(),
                        (a.actual > 0).mean(),
                    ]
                )
        g = f.query("method=='v8'").copy()
        p = g.positive.clip(0.001, 0.999)
        g["l1"] = np.log(p)
        g["l2"] = -np.log(1 - p)
        g["logit"] = g.l1 + g.l2
        for y in range(2020, 2027):
            h = g[g.season == y]
            t = g[(g.season < y) & (g.label_at < h.cutoff.min())]
            est = {
                "v8": h.positive.values,
                "isotonic": IsotonicRegression(out_of_bounds="clip")
                .fit(t.positive, t.outcome)
                .predict(h.positive),
            }
            for name, cols in [("platt", ["logit"]), ("beta", ["l1", "l2"])]:
                est[name] = (
                    LogisticRegression(C=1)
                    .fit(t[cols], t.outcome)
                    .predict_proba(h[cols])[:, 1]
                )
            pool = Ridge(alpha=20).fit(t[["mean"]], t.actual)
            for ix, v in enumerate(h.itertuples()):
                q = t[t.phase == v.phase]
                w = len(q) / (len(q) + 80)
                eb = pool.intercept_ + pool.coef_[0] * v.mean
                for name, val in {
                    **{k: u[ix] for k, u in est.items()},
                    "partial": (1 - w) * est["platt"][ix]
                    + w * (q.outcome.sum() + 10 * v.positive) / (len(q) + 10),
                }.items():
                    val = np.clip(val, 1e-6, 1 - 1e-6)
                    prob.append(
                        [
                            panel,
                            y,
                            v.rid,
                            v.phase,
                            name,
                            v.actual,
                            v.outcome,
                            val,
                            (val - v.outcome) ** 2,
                            -np.log(val if v.outcome else 1 - val),
                            v.mean,
                            eb,
                            t.label_at.max(),
                            v.cutoff,
                        ]
                    )
                for nominal in [50, 80, 90, 95]:
                    alpha = 1 - nominal / 100
                    key = "width" + str(nominal)
                    for name, hist in [
                        ("identity", t),
                        ("global", t),
                        ("phase", q),
                        ("rolling", t[t.season >= y - 2]),
                        ("normalized", t),
                    ]:
                        scale = (
                            hist.sd.clip(lower=0.05) if name == "normalized" else 1.0
                        )
                        residual = (
                            (hist.actual - hist["mean"]).abs() - hist[key] / 2
                        ) / scale
                        j = int(np.ceil((len(hist) + 1) * (1 - alpha)))
                        if j > len(hist):
                            continue
                        corr = (
                            0
                            if name == "identity"
                            else np.partition(residual.to_numpy(), j - 1)[j - 1]
                        )
                        r = max(
                            0,
                            getattr(v, key) / 2
                            + corr * (max(v.sd, 0.05) if name == "normalized" else 1),
                        )
                        err = abs(v.actual - v.mean)
                        recal.append(
                            [
                                panel,
                                y,
                                v.rid,
                                v.phase,
                                nominal,
                                name,
                                len(hist),
                                err <= r,
                                2 * r,
                                2 * r + 2 / alpha * max(0, err - r),
                            ]
                        )
    z = pd.DataFrame(
        summary,
        columns="target panel stage method metric n base score low high better p_flip".split(),
    )
    z["adjusted"] = holm(z.p_flip)
    z.to_csv(B / "risk_scores.csv", index=False)
    pd.DataFrame(
        screen,
        columns="panel model penalty total chosen expected outcome failed probability residual".split(),
    ).to_csv(B / "screen.csv", index=False)
    pd.DataFrame(
        selection, columns="panel model k n expected observed hit_rate".split()
    ).to_csv(B / "topk.csv", index=False)
    a = pd.DataFrame(
        prob,
        columns="panel season rid phase method actual outcome forecast brier logloss raw eb through cutoff".split(),
    )
    assert (a.through < a.cutoff).all()
    save(a, "recalibrated")
    diag = []
    for (panel, name), z in a.groupby(["panel", "method"]):
        x = np.log(z.forecast / (1 - z.forecast))
        fit = LogisticRegression(C=1000).fit(x.to_numpy()[:, None], z.outcome)
        y = z.groupby(pd.qcut(z.forecast, 10, duplicates="drop"), observed=True).agg(
            n=("outcome", "size"), p=("forecast", "mean"), q=("outcome", "mean")
        )
        diag.append(
            [
                panel,
                name,
                len(z),
                z.brier.mean(),
                z.logloss.mean(),
                fit.intercept_[0],
                fit.coef_[0, 0],
                np.average(abs(y.p - y.q), weights=y.n),
                abs(y.p - y.q).max(),
            ]
        )
    pd.DataFrame(
        diag, columns="panel method n brier logloss intercept slope ece mce".split()
    ).to_csv(B / "probability.csv", index=False)
    b = pd.DataFrame(
        recal,
        columns="panel season rid phase nominal method train covered width score".split(),
    )
    save(b, "intervals")
    b.groupby(["panel", "nominal", "method"]).agg(
        n=("rid", "size"),
        coverage=("covered", "mean"),
        width=("width", "mean"),
        interval=("score", "mean"),
    ).to_csv(B / "conformal.csv")
    prev = old("risk").groupby(["panel", "target", "method"]).crps.mean().reset_index()
    prev.to_csv(B / "prior_risk.csv", index=False)


if __name__ == "__main__":
    run()
