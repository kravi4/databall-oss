"""Append studies 004–008 from the V8 release. No model invocation."""

from evidence import BASE, ROOT, graphic, table, write, labels, teal, orange, navy
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import hashlib, json

src = ROOT / "var/skills_v8/bench"
names = [
    "004-ability",
    "005-transfer",
    "006-opportunity",
    "007-risk",
    "008-integration",
]


def build(ix, name):
    d = BASE / name
    mat = d / "materials"
    (mat / "figures").mkdir(parents=True, exist_ok=True)
    ledger = {}
    excerpts = []

    def load(k):
        f = src / (k + ".csv")
        ledger[str(f.relative_to(ROOT))] = hashlib.sha256(f.read_bytes()).hexdigest()
        return pd.read_csv(f)

    def tab(k, g, cols, header):
        g = g[cols.split()].copy()
        excerpts.append(k + "\n" + g.to_csv(index=False))
        data = (
            table(header.split(), list(g.itertuples(index=False, name=None)))
            .replace(r"\small", r"\footnotesize")
            .replace("nan", "--")
        )
        write(d, k, data)

    coverage = ROOT / "var/skills_v5/bench/coverage.csv"
    ledger[str(coverage.relative_to(ROOT))] = hashlib.sha256(
        coverage.read_bytes()
    ).hexdigest()
    c = pd.read_csv(coverage).pivot(
        index="season", columns="arm", values=["games", "possessions"]
    )
    c.columns = ["_".join(k) for k in c.columns]
    tab(
        "population",
        c.reset_index(),
        "season games_full games_strict possessions_full possessions_strict",
        "End Games Trusted Possessions Trusted-pos.",
    )
    p = load("primary")
    q = p.query("scope=='incumbent'").copy()
    q["endpoint"] = q.target.map(labels)
    tab(
        "mainresults",
        q,
        "endpoint n base score low high p_flip",
        "Outcome Cases Control V8 Lower Upper Raw-p",
    )
    h = p.pivot(index="target", columns="scope", values="base").reset_index()
    h.target = h.target.map(labels)
    tab("history", h, "target V1 V2 V3 V4 V5 V6 V7", "Outcome V1 V2 V3 V4 V5 V6 V7")
    tab(
        "focused",
        load("focused"),
        "target n base score low high holm3",
        "Test Cases Control Test-loss Lower Upper Holm",
    )
    tab(
        "power",
        load("power"),
        "target years sd normal_mde minimum_p",
        "Endpoint Years SD MDE Resolution",
    )
    g = (
        load("cohorts")
        .query(
            "scope=='incumbent' and panel=='strict' and target.str.startswith('actual_pra__')",
            engine="python",
        )
        .copy()
    )
    g.target = g.target.str.replace("actual_pra__", "", regex=False)
    tab(
        "groupsv",
        g,
        "target n base score low high",
        "Group Rows Control V8 Lower Upper",
    )
    h = load("folds").query(
        "panel=='strict' and target=='relocation' and model=='incumbent.v8_joint'"
    )
    tab(
        "years",
        h,
        "season cases reference candidate delta",
        "End Cases Control V8 Change",
    )
    c = (
        load("comparisons")
        .query("scope=='incumbent' and panel=='strict' and target=='relocation'")
        .copy()
    )
    c.model = c.model.str.replace("incumbent.v8_", "", regex=False)
    tab("ablation", c, "model base score low high", "Block Control RMSE Lower Upper")
    a = load("risk_scores").query("panel=='strict' and metric=='crps'")
    o = load("rotation_scores").query("panel=='strict'")
    f, ax = plt.subplots(figsize=(6.4, 3.15))
    j, bx = plt.subplots(figsize=(6.4, 3.15))

    def bars(ax, g, x, y, lab):
        ax.barh(g[x], g[y], color=np.where(g[y] < 0, teal, orange))
        ax.set_xlabel(lab)
        ax.axvline(0, color=navy, lw=0.8)

    if ix == 4:
        z = load("registry")
        tab(
            "first",
            z,
            "metric eligible arrival_delta low high improved_tasks",
            "Signal Support Change Lower Upper Wins",
        )
        u = load("extensions").query("panel=='strict'")
        tab(
            "second",
            u,
            "model score delta low high",
            "Extension RMSE Change Lower Upper",
        )
        v = (
            load("transitions")
            .query("arm=='strict'")
            .groupby(["metric", "model"])
            .rmse.mean()
            .unstack()
            .reset_index()
        )
        tab(
            "third",
            v,
            "metric prior scalar dense rank2",
            "Signal Prior Scalar Dense Rank-two",
        )
        bars(
            ax, z, "metric", "arrival_delta", "Arrival RMSE change (PRA per team game)"
        )
        w = load("stability").query("arm=='strict'")
        for k, h in w[
            w.metric.isin(["quality", "spacing", "pressure", "logit3"])
        ].groupby("metric"):
            bx.plot(h.bin, h.correlation, marker="o", label=k)
        bx.set_xticks(range(4), ["1–1,000", "1,001–4,000", "4,001–10,000", ">10,000"])
        bx.set_ylabel("Adjacent filtered correlation")
        bx.legend(fontsize=8)
        bx.set_xlabel("Previous exposure in possessions")
    if ix == 5:
        w = load("trials").query("arm=='strict'")
        z = w.query("model=='ability' and trim==0")
        tab(
            "first",
            z,
            "outcome moves effect low high",
            "Outcome Movers Estimate Lower Upper",
        )
        u = w.query("outcome=='post25'")
        tab(
            "second",
            u,
            "model trim n moves ess effect low high",
            "Fit Trim Rows Moves ESS AIPW Lower Upper",
        )
        v = load("balance").query("arm=='strict' and model=='ability' and trim==0")
        tab("third", v, "input smd", "Variable Weighted-gap")
        for k, z in u.groupby("model"):
            ax.errorbar(
                z.trim,
                z.effect,
                yerr=[z.effect - z.low, z.high - z.effect],
                marker="o",
                label=k,
                capsize=3,
            )
        ax.set_xlabel("Minimum two-sided propensity")
        ax.set_ylabel("Adjusted 25-game PRA gap")
        ax.legend()
        bars(bx, v, "input", "smd", "Weighted gap / original sample SD")
    if ix == 6:
        z = o[o.target.isin(["arrivals", "all", "returning"])]
        v = z.pivot(index="model", columns="target", values="score").reset_index()
        tab(
            "first",
            v,
            "model all returning arrivals",
            "Model Overall Returning Incoming",
        )
        tab(
            "second",
            o.query("model=='budget'"),
            "target n base score low high",
            "Group Rows Anchor Budget Lower Upper",
        )
        h = (
            load("minutes_folds")
            .query("panel=='strict' and model=='budget'")
            .pivot(index="season", columns="target", values="delta")
            .reset_index()
        )
        tab(
            "third",
            h,
            "season all returning arrivals",
            "End Overall Returning Incoming",
        )
        for k in ["all", "returning", "arrivals"]:
            ax.plot(h.season, h[k], marker="o", label=k)
        ax.axhline(0, color=navy, lw=0.8)
        ax.legend()
        ax.set_ylabel("Budget minus control RMSE (minutes)")
        bars(
            bx,
            z.query("target=='arrivals'"),
            "model",
            "delta",
            "Incoming error change (minutes)",
        )
    if ix == 7:
        v = a.pivot(index="method", columns="target", values="score").reset_index()
        tab(
            "first",
            v,
            "method relocation wins surplus_m",
            "Distribution PRA Wins Surplus",
        )
        z = load("conditional").query(
            "panel=='strict' and method in ['quantile','local']"
        )
        tab(
            "second",
            z,
            "method phase n coverage crps brier",
            "Model Phase Cases Coverage CRPS Brier",
        )
        h = load("screen").query("panel=='strict' and flag==True")
        tab(
            "third",
            h,
            "method n expected observed failed",
            "Distribution Flagged Forecast Outcome Nonpositive",
        )
        bars(
            ax,
            a.query("target=='surplus_m'").assign(change=lambda d: d.score - d.base),
            "method",
            "change",
            "CRPS change (millions of dollars)",
        )
        r = load("reliability").query(
            "target=='surplus_m' and panel=='strict' and method in ['local','quantile']"
        )
        for k, v in r.groupby("method"):
            bx.scatter(v.pred, v.observed, s=8 + v.n * 0.45, label=k, alpha=0.8)
        bx.plot([0, 1], [0, 1], color=navy, lw=0.8)
        bx.legend()
        bx.set_xlabel("Predicted positive probability")
        bx.set_ylabel("Observed positive share")
    if ix == 8:
        z = load("combined_scores").query("panel=='strict'")
        tab(
            "first",
            z,
            "model score delta low high",
            "Combination RMSE Change Lower Upper",
        )
        v = load("joint_summary")
        tab(
            "second",
            v,
            "arm method n energy brier covariance",
            "History Pairing Cases Energy Brier Covariance",
        )
        u = load("stress").query("arm=='strict'")
        tab(
            "third",
            u,
            "phase divisor n actual prediction coverage",
            "Phase Divisor Rows Observed Predicted Coverage",
        )
        bars(
            ax,
            q,
            "endpoint",
            "relative",
            "Relative loss reduction (fraction, positive is better)",
        )
        for bar, v in zip(ax.patches, q.relative):
            bar.set_facecolor(teal if v > 0 else orange)
        for k, z in u.groupby("phase"):
            bx.plot(z.divisor, z.actual, marker="o", label=k)
        bx.set_xticks([20, 25, 30])
        bx.set_xlabel("Wins priced at one salary cap")
        bx.set_ylabel("Mean modeled surplus ($M)")
        bx.legend(fontsize=8)
    for fig, k in [(f, "forest"), (j, "diagnostic")]:
        fig.axes[0].tick_params(labelsize=8)
        graphic(d, k, fig)
    (d / "evidence.json").write_text(json.dumps(ledger, indent=2))
    (mat / "experimental_log.md").write_text(
        "Private retrospective results. Confidence limits refer to signed differences except for the trial estimates.\n\n"
        + "\n".join(excerpts)
    )


if __name__ == "__main__":
    for i, name in enumerate(names, 4):
        build(i, name)
