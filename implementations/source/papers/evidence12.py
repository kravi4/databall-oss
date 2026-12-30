"""Rebuild aggregate V12 exhibits from frozen evidence."""

import json
import hashlib
from evidence import BASE, ROOT, plt, graphic, teal, navy, orange, table, write, pd, np

B = ROOT / "var/skills_v12/bench"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


release = json.loads((B / "release.json").read_text())["hashes"]
for i, target in enumerate(["opponent", "rotation", "relocation", "surplus_m"], 25):
    d = next(BASE.glob(f"{i:03}-*"))
    m = d / "materials"
    (m / "figures").mkdir(parents=True, exist_ok=True)
    log = []
    files = {}

    def get(k):
        p = B / (k + ".csv")
        assert sha(p) == release[p.name]
        files[str(p.relative_to(ROOT))] = release[p.name]
        return pd.read_csv(p)

    def strict(k):
        return get(k).query("arm=='strict'")

    def tab(k, g, cols=None):
        if cols:
            g = g[cols.split()]
        log.append(
            "## "
            + k
            + "\n\n    "
            + g.to_csv(index=False).strip().replace("\n", "\n    ")
        )
        write(
            d,
            k,
            table(
                [s.replace("_", " ") for s in g], g.itertuples(index=False, name=None)
            ),
        )

    def graph(k, g, x, cols, label):
        fig, ax = plt.subplots(figsize=(7, 3.7))
        for col, c in zip(cols.split(), [teal, orange, navy]):
            ax.plot(g[x], g[col], ".-", color=c, label=col)
        ax.set_ylabel(label)
        ax.set_xlabel(x)
        ax.legend(frameon=False)
        ax.grid(axis="y", alpha=0.2)
        if g[x].dtype == "object":
            ax.tick_params(axis="x", rotation=30)
        graphic(d, k, fig)

    def weighted(g, keys, cols):
        w = g.copy()
        for col in cols.split():
            w[col] *= w.n
        w = w.groupby(keys)[["n"] + cols.split()].sum()
        for col in cols.split():
            w[col] /= w.n
        return w.reset_index()

    primary = get("primary")
    a = primary.query("scope=='incumbent'")
    tab("gate", get("focused"), "test arm n control score low high p")
    tab("support", strict("regular"), "season games possessions matchups unseen novel")
    tab("registry", get("registry"), "metric n halves lag peer corr gains")
    tab("head", a, "target n base score delta low high")
    tab("eleven", primary.query("scope=='V11'"), "target base score delta low high")
    tab(
        "best",
        get("adaptive").query("model=='v12_joint'").merge(a[["target", "panel"]]),
        "target base score delta low high",
    )
    tab("prior", primary.query("target==@target"), "scope base score delta low high")
    tab(
        "full",
        get("comparisons")
        .query("panel=='full' and model=='incumbent.v12_joint'")
        .merge(a[["target"]]),
        "target n base score delta low high",
    )
    t = get("metric_tests").query("target==@target").copy()
    t["metric"] = t.model.str.split("_", n=1).str[-1]
    tab(
        "metrics",
        t.pivot(index="metric", columns="scope", values="delta").reset_index(),
    )
    t = get("cohorts").query("model=='incumbent.v12_joint' and panel=='strict'").copy()
    for k, prefix in [("veterans", "actual_pra__"), ("minutes", "actual_min__")]:
        r = t[t.target.str.startswith(prefix)].copy()
        r.target = r.target.str.split("__").str[-1]
        tab(k, r, "target n base score low high")
    tab(
        "blocks",
        get("comparisons").query(
            "model.str.startswith('incumbent.v12_') and target==@target and panel=='strict'"
        ),
        "model score delta low high p_flip",
    )
    if i == 25:
        g = (
            get("tracking")
            .groupby("model")[["mae", "rmse", "p95", "gap"]]
            .mean()
            .reset_index()
        )
        tab("tracking", g)
        graph("forest", g, "model", "mae rmse gap", "Feet")
        t = (
            get("matching")
            .groupby(["model", "step"])[
                ["accuracy", "perfect", "kept", "correct", "logloss"]
            ]
            .mean()
            .reset_index()
        )
        tab("match", t)
        graph(
            "diagnostic",
            t.pivot(index="step", columns="model", values="perfect").reset_index(),
            "step",
            "hold velocity",
            "All ten matched",
        )
        tab(
            "video", get("video"), "model clips hits issued spans success precision_pct"
        )
        tab(
            "simex",
            get("simex")
            .groupby("noise")[["naive", "calibrated", "simex"]]
            .mean()
            .reset_index(),
        )
        tab("shot", strict("spatial").query("fold==0"), "model n brier bias logloss")
        tab(
            "broad",
            get("spatial").query("fold==0 and arm=='full'"),
            "model n brier bias logloss",
        )
        tab("within", get("within"))
        z = (
            strict("spatial")
            .query("fold>0")
            .pivot(index="fold", columns="model", values="brier")
            .reset_index()
        )
        tab("temporal", z, "fold mean corrected nearest attention integrate")
        graph(
            "mechanisms",
            z,
            "fold",
            "nearest attention corrected",
            "Later block Brier loss",
        )
    if i == 26:
        tab("pooled", strict("dynamics"), "model n brier logloss rmse tree hazard")
        for k, col in [("action", "brier"), ("hazard", "hazard"), ("reward", "tree")]:
            g = (
                strict("dynamic")
                .pivot(index="season", columns="model", values=col)
                .reset_index()
            )
            tab(k, g)
            if k != "reward":
                graph(
                    "forest" if k == "action" else "diagnostic",
                    g,
                    "season",
                    "static adaptive placebo",
                    col,
                )
        tab("entry", strict("entry"), "season n uniform fitted chance hit")
        tab("slopes", strict("entry"), "season rest usage start")
        graph(
            "mechanisms",
            strict("entry"),
            "season",
            "chance hit",
            "Conditional top choice frequency",
        )
        tab(
            "sub",
            weighted(
                strict("substitutions"),
                ["period", "shared"],
                "points prior three prior3",
            ),
        )
        tab("rotation", strict("rotation"), "new model n base score low high")
    if i == 27:
        tab(
            "cal",
            strict("calibration"),
            "season crps pit cover80 cover90 cover95 width90",
        )
        tab("binary", strict("calibration"), "season losschance lossiso coverC d")
        tab("seq", get("sequential"))
        tab(
            "drift",
            strict("drift").sort_values("mmd", ascending=False).head(12),
            "season feature n mmd shift rmse",
        )
        tab(
            "fullcal",
            get("overall"),
            "arm crps pit cover50 cover90 width90 losschance lossiso",
        )
        graph(
            "diagnostic",
            strict("calibration"),
            "season",
            "cover90 coverC",
            "Central coverage",
        )
        graph(
            "mechanisms",
            strict("calibration"),
            "season",
            "losschance lossiso",
            "Win Brier loss",
        )
    if i in [27, 28]:
        tab("year", strict("yearly"), "season n V11 form control simple candidate")
        tab("stress", strict("robust"), "period control model base score low high")
        tab(
            "annual",
            strict("ablate"),
            "season candidate schedule netOnly tactic basic adjusted",
        )
        tab("controls", strict("controls"), "model n base score low high p")
        graph(
            "forest",
            strict("ablate"),
            "season",
            "candidate schedule basic",
            "Margin RMSE in points",
        )
    if i == 28:
        for k, versions in [("early", range(1, 6)), ("late", range(6, 12))]:
            tab(
                k,
                primary[primary.scope.isin(["V" + str(v) for v in versions])]
                .pivot(index="target", columns="scope", values="base")
                .reset_index(),
            )
        tab("bridge", strict("bridge"), "model n base score low high p")
        tab(
            "density",
            strict("density").query("phase=='all'"),
            "model n rmse crps c80 c90 width90",
        )
        tab(
            "windows",
            strict("density").query("model=='V12'"),
            "phase n rmse crps pit c90 width90",
        )
        tab("market", strict("economic_screen"), "model n overlap base score low high")
        for k, mode in [("annualpick", "annual"), ("day", "day"), ("budget", "budget")]:
            tab(
                k,
                strict("screens").query("mode==@mode"),
                "model n expected realized optimism hit cost",
            )
        tab(
            "portfolio",
            strict("policies").query("cap==.2"),
            "rho policy active legs expected realized",
        )
        tab("choice", weighted(strict("choice"), ["model"], "logloss brier rank top5"))
        graph(
            "diagnostic",
            strict("screens").query("mode=='annual'"),
            "model",
            "expected realized",
            "Mean millions per leg",
        )
        graph(
            "mechanisms",
            strict("policies")
            .query("cap==.2")
            .pivot(index="rho", columns="policy", values="realized")
            .reset_index(),
            "rho",
            "robust mean tail",
            "Realized total in millions",
        )

    def cases(k):
        p = B / (k + ".parquet")
        assert sha(p) == release[p.name]
        files[str(p.relative_to(ROOT))] = release[p.name]
        return pd.read_parquet(p)

    if i == 25:
        h = cases("shots").query("arm=='strict'").copy()
        for kind, group in [("transfer", h.fold == 0), ("local", h.fold > 0)]:
            t = h[group].copy()
            for k in ["ambiguity", "uncertainty", "mass"]:
                t["bin"] = pd.qcut(t[k], 5, labels=False)
                for c in ["pmean", "pattention", "pcorrected", "pintegrate"]:
                    t[c + "loss"] = (t[c] - t.target) ** 2
                z = (
                    t.groupby("bin")
                    .agg(
                        n=("target", "size"),
                        mean=(k, "mean"),
                        rate=("target", "mean"),
                        raw=("pmeanloss", "mean"),
                        soft=("pattentionloss", "mean"),
                        clock=("pcorrectedloss", "mean"),
                        noise=("pintegrateloss", "mean"),
                    )
                    .reset_index()
                )
                tab(kind + k, z)
            t["bin"] = pd.qcut(t.pattention, 10, labels=False)
            tab(
                kind + "reliability",
                t.groupby("bin")
                .agg(
                    n=("target", "size"),
                    observed=("target", "mean"),
                    soft=("pattention", "mean"),
                    mean=("pmean", "mean"),
                    near=("pnearest", "mean"),
                )
                .reset_index(),
            )
    if i == 26:
        e = cases("entries").query("arm=='strict'").copy()
        e["hit"] = e.actual == e.predicted
        e["surprise"] = -np.log(e.prob)
        e["bench"] = e.n.clip(upper=9)
        e["uniform"] = 1 / e.n
        for name, col in [("bench", "bench"), ("timing", "bucket")]:
            e["bucket"] = (e.step // 10).clip(upper=10)
            tab(
                name,
                e.groupby(col)
                .agg(
                    n=("hit", "size"),
                    top=("hit", "mean"),
                    chance=("uniform", "mean"),
                    surprise=("surprise", "mean"),
                )
                .reset_index(),
            )
        z = cases("simulated").query("arm=='strict' and new==1").copy()
        for k in ["model", "adapted", "sim"]:
            z[k] = (z[k] - z.actual) ** 2
        tab(
            "rotannual",
            z.groupby("season")[["model", "adapted", "sim"]]
            .mean()
            .pow(0.5)
            .reset_index(),
        )
        z = cases("displacement").query("arm=='strict'")
        tab(
            "displaced",
            z.groupby("season")[
                ["reserve", "incoming", "others", "unknown", "fallback"]
            ]
            .mean()
            .reset_index(),
        )
        h = cases("entries").query("arm=='strict'")
        tab(
            "hazardfull",
            get("dynamic").query("arm=='full' and model=='adaptive'"),
            "season n brier rmse tree hazard",
        )
    if i == 27:
        h = cases("monitor").query("arm=='strict'").copy()
        h["bin"] = pd.qcut(h.chance, 10, labels=False)
        h["tail"] = h.pit < 0.05
        h["upper"] = h.pit > 0.95
        tab(
            "reliability",
            h.groupby("bin")
            .agg(
                n=("win", "size"),
                prob=("chance", "mean"),
                actual=("win", "mean"),
                iso=("iso", "mean"),
                loss=("losschance", "mean"),
            )
            .reset_index(),
        )
        tab(
            "tails",
            h.groupby("season")[["tail", "upper", "cover50", "width90"]]
            .mean()
            .reset_index(),
        )
        h["bin"] = pd.qcut(h.candidate.abs(), 10, labels=False)
        tab(
            "conditional",
            h.groupby("bin")
            .agg(
                n=("win", "size"),
                cover=("cover90", "mean"),
                bias=("res", "mean"),
                score=("crps", "mean"),
                delta=("d", "mean"),
            )
            .reset_index(),
        )
    if i == 28:
        z = cases("recommendations").query("panel=='strict'").copy()
        tab(
            "overlap",
            z.groupby(["flag", "sel_rank12"])
            .agg(
                n=("rid", "size"),
                expected=("mu", "mean"),
                realized=("actual", "mean"),
                hit=("label", "mean"),
            )
            .reset_index(),
        )
        z = z[z.sel_rank12]
        tab(
            "selected",
            z.groupby("season")
            .agg(
                n=("rid", "size"),
                expected=("mu", "mean"),
                realized=("actual", "mean"),
                cost=("cost", "sum"),
                hit=("label", "mean"),
            )
            .reset_index(),
        )
        z = cases("insertion").query("panel=='strict'")
        tab(
            "coverage",
            z.groupby("phase")
            .agg(
                n=("rid", "size"),
                observed=("known", "sum"),
                effect=("effect", "mean"),
                mcse=("mcse", "mean"),
                spread=("spread", "mean"),
            )
            .reset_index(),
        )
    (d / "experiment.json").write_text(
        json.dumps(
            dict(
                release=sha(B / "release.json"),
                plan=json.loads((B / "lock.json").read_text()),
                target=target,
            ),
            indent=2,
        )
    )
    (d / "evidence.json").write_text(json.dumps(files, indent=2))
    (m / "experimental_log.md").write_text("# Aggregate results\n\n" + "\n\n".join(log))
    (d / "review.md").write_text(
        "Private working paper. Review "
        + target
        + " support, temporal assumptions and all negative results. Rebuild from the root with var/tools/paper-orchestra/.venv/bin/python papers/build.py --v12. Figure source lives in papers/evidence12.py. Extract source.zip into an empty directory and run tectonic main.tex. No external review or submission."
    )
