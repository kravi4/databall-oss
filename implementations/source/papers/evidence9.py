"""Aggregate-only manuscript exhibits. Freeze source before generation."""

import json, hashlib
from evidence import BASE, ROOT, table, graphic, write, plt, teal, orange, navy, pd, np

B = ROOT / "var/skills_v9/bench"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
release = json.loads((B / "release.json").read_text())["hashes"]
for i, (phase, target, panel) in enumerate(
    [
        ("4Q", "relocation", "strict"),
        ("4R", "surplus_m", "strict"),
        ("4S", "net_rating", "strict_subset"),
        ("V9", "removal", "strict"),
    ],
    10,
):
    d = next(BASE.glob(f"{i:03}-*"))
    m = d / "materials"
    (m / "figures").mkdir(parents=True, exist_ok=True)
    log = []
    files = {}

    def get(k):
        p = B / (k + ".csv")
        assert release[p.name] == sha(p)
        files[str(p.relative_to(ROOT))] = release[p.name]
        return pd.read_csv(p)

    def exhibit(k, g, fields=None):
        if fields:
            g = g[fields.split()]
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
                [str(k).replace("_", " ") for k in g],
                g.itertuples(index=False, name=None),
            ),
        )

    def plot(g, x, y, names, label, k="diagnostic"):
        fig, ax = plt.subplots(figsize=(7.1, 3.24))
        for c, col, name in zip([teal, orange, navy], y, names):
            ax.plot(g[x], g[col], ".-", color=c, label=name, ms=7)
        ax.legend(frameon=False)
        ax.set_ylabel(label)
        ax.set_xlabel(x)
        ax.grid(axis="y", alpha=0.18)
        graphic(d, k, fig)

    a = get("primary")
    c = get("comparisons")
    r = get("focused")
    b = get("annual")
    b = b[b.phase == phase]
    if i < 13:
        exhibit("years", b, "season n base score delta omit")
        exhibit("robust", get("clusters").query("phase==@phase"), "cluster n low high")
        plot(
            b,
            "season",
            ["delta", "omit"],
            ["One season", "All other seasons"],
            "Change in loss",
            "forest",
        )
    else:
        exhibit("robust", get("clusters"))
        exhibit("years", get("power"))
        z = a[a.scope == "incumbent"].copy()
        fig, ax = plt.subplots(figsize=(7, 3.6))
        ax.errorbar(
            100 * z.delta / z.base,
            z.target,
            xerr=[100 * (z.delta - z.low) / z.base, 100 * (z.high - z.delta) / z.base],
            color=teal,
            fmt="o",
        )
        ax.axvline(0, color=orange)
        ax.set_xlabel("Relative change in RMSE (%)")
        graphic(d, "forest", fig)
    exhibit("gate", r, "target n base score low high holm3")
    exhibit("prior", a[a.target == target], "scope base score delta low high")
    z = c[(c.panel == panel) & (c.target == target) & (c.scope == "incumbent")].copy()
    z["model"] = z.model.str.split("v9_").str[-1]
    exhibit("ablate", z, "model score delta low high p_flip")
    q = get("metric_tests").query("target==@target").copy()
    q["signal"] = q.model.str.split("_", n=1).str[-1]
    exhibit(
        "lab", q.pivot(index="signal", columns="scope", values="delta").reset_index()
    )
    u = get("cohorts").query("panel==@panel and model=='incumbent.v9_joint'").copy()
    u = u[u.target.str.startswith(("actual_pra" if i == 10 else target) + "__")].copy()
    u.target = u.target.str.split("__").str[-1]
    exhibit("veterans", u, "target n base score low high")
    if i == 10:
        z = get("joint_scores").query(
            "panel=='strict' and target.str.startswith('pra')", engine="python"
        )
        exhibit("hurdles", z[z.target == "pra25"], "model n score delta low high")
        g = z.pivot(index="target", columns="model", values="score").reset_index()
        g["games"] = g.target.str[3:].astype(int)
        g = g.sort_values("games")
        exhibit("horizons", g, "games direct independent paired copula integrated")
        plot(
            g,
            "games",
            ["paired", "independent", "direct"],
            ["Paired", "Independent", "Direct"],
            "Arrival RMSE",
        )
        exhibit(
            "responses",
            get("nonlinear").query("arm=='strict'"),
            "signal used rmse low high",
        )
        exhibit(
            "controls",
            get("placebo").query("arm=='strict'"),
            "season chance drop_unknown same lead reverse shuffle",
        )
        exhibit(
            "reliability",
            get("split")
            .query("arm=='strict'")
            .pivot(index="metric", columns="bin", values="reliability")
            .reset_index(),
        )
        exhibit(
            "transfer", get("transfer").query("arm=='strict'"), "cohort model n rmse"
        )
        exhibit("permutation", get("permutation"), "metric mean std min max")
    if i == 11:
        z = get("conditional").query(
            "panel=='strict' and method in ['phase','v8'] and target=='surplus_m'"
        )
        exhibit("cover", z, "method phase n crps coverage width brier")
        exhibit(
            "decisions",
            get("screen").query("panel=='strict' and model in ['phase','v8']"),
            "model penalty chosen expected outcome failed",
        )
        exhibit(
            "ranking",
            get("topk").query("panel=='strict' and model in ['phase','v8']"),
            "model k n expected observed hit_rate",
        )
        exhibit(
            "prob",
            get("probability").query("panel=='strict'"),
            "method n brier logloss slope ece",
        )
        exhibit(
            "ranks",
            get("conformal").query("panel=='strict'"),
            "nominal method n coverage width interval",
        )
        z = get("risk_scores").query("panel=='strict' and target=='surplus_m'")
        exhibit("density", z[z.metric == "crps"], "method score low high p_flip")
        exhibit("scores", z[z.method == "phase"], "metric base score low high")
        a = get("reliability").query(
            "panel=='strict' and method=='phase' and target=='surplus_m'"
        )
        plot(
            a,
            "pred",
            ["observed", "pred"],
            ["Empirical", "Ideal"],
            "Positive proportion",
        )
    if i == 12:
        z = get("replay").query("arm=='strict'")
        for key in ["game", "unit"]:
            exhibit(
                key,
                z[z.level == key],
                "season n anchor_rmse raw_rmse rmse wasserstein energy",
            )
        z = z[z.level == "game"]
        plot(
            z,
            "season",
            ["anchor_rmse", "raw_rmse", "rmse"],
            ["League", "Cycles", "With defense"],
            "Team points RMSE",
        )
        exhibit("events", z, "season turnover pred_to three pred_three ft pred_ft")
        exhibit("repeats", z, "season possessions actual expected repeat pred_repeat")
        exhibit(
            "changes",
            get("hazard").query("arm=='strict'"),
            "season n length observed forecast anchor score",
        )
    if i == 13:
        z = a[a.scope == "incumbent"].copy()
        exhibit(
            "invent",
            get("regular").query("arm=='strict'"),
            "season games matchups possessions unseen novel",
        )
        exhibit("register", get("registry"), "metric n lag strongest correlation gains")
        exhibit("stress", get("stress"), "panel phase n known effect base score")
        exhibit("strict", z, "target n base score delta low high")
        full = c[
            (c.panel == "full")
            & c.target.isin(z.target)
            & (c.model == "incumbent.v9_joint")
        ]
        exhibit("full", full, "target n base score delta low high")
        ad = get("adaptive")
        exhibit(
            "champions",
            ad.merge(z[["target", "panel"]], on=["target", "panel"]).query(
                "model=='v9_joint'"
            ),
            "target base score low high",
        )
        for name, group in [
            ("early", ["V1", "V2", "V3", "V4"]),
            ("late", ["V5", "V6", "V7", "V8"]),
        ]:
            exhibit(
                name,
                a[a.scope.isin(group)]
                .pivot(index="target", columns="scope", values="base")
                .reset_index(),
            )
        plot(
            get("annual")
            .pivot(index="season", columns="phase", values="delta")
            .reset_index(),
            "season",
            ["4Q", "4R", "4S"],
            ["PRA", "CRPS", "Rating"],
            "Change in native loss units",
        )
    from supplement9 import supplement

    def loadcase(k):
        p = B / (k + ".parquet")
        digest = release[str(p.relative_to(B))]
        assert digest == sha(p)
        files[str(p.relative_to(ROOT))] = digest
        return pd.read_parquet(p)

    supplement(i, loadcase, exhibit)
    (d / "evidence.json").write_text(json.dumps(files, indent=2))
    (m / "experimental_log.md").write_text(
        "# " + phase + " historical experiments\n\n" + "\n\n".join(log) + "\n"
    )
    (d / "review.md").write_text(
        f"# {phase} review\n\nRun var/tools/paper-orchestra/.venv/bin/python papers/build.py --v9 from the private checkout. Figure and table code is in papers/evidence9.py. For a standalone build unpack source.zip and run tectonic main.tex. Bibliography is embedded. Review conditional sampling, timing, cohort definitions and adverse results before citing. No external submission or authorship approval. Evidence hashes cover input tables. The library manifest covers the final files.\n"
    )
    (d / "experiment.json").write_text(
        json.dumps(
            dict(
                phase=phase,
                target=target,
                panel=panel,
                release=sha(B / "release.json"),
                plan=json.loads((B / "lock.json").read_text()),
                builder=sha(BASE / "evidence9.py"),
            ),
            indent=2,
        )
    )
