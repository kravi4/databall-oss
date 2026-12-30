"""Aggregate-only manuscript exhibits. Freeze source before generation."""

import json, hashlib
from evidence import BASE, ROOT, table, graphic, write, plt, teal, orange, navy, pd, np

B = ROOT / "var/skills_v10/bench"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
release = json.loads((B / "release.json").read_text())["hashes"]
for i, (phase, target, panel) in enumerate(
    [
        ("4T", "net_rating", "strict_subset"),
        ("4U", "rotation", "strict"),
        ("4V", "surplus_m", "strict"),
        ("V10", "removal", "strict"),
    ],
    15,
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
    if i < 18:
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
    exhibit("gate", r, "phase n base score low high holm")
    exhibit("prior", a[a.target == target], "scope base score delta low high")
    z = c[(c.panel == panel) & (c.target == target) & (c.scope == "incumbent")].copy()
    z["model"] = z.model.str.split("v10_").str[-1]
    exhibit("ablate", z, "model score delta low high p_flip")
    q = get("metric_tests").query("target==@target").copy()
    q["signal"] = q.model.str.split("_", n=1).str[-1]
    exhibit(
        "lab", q.pivot(index="signal", columns="scope", values="delta").reset_index()
    )
    u = get("cohorts").query("panel==@panel and model=='incumbent.v10_joint'").copy()
    u = u[u.target.str.startswith(("actual_min" if i == 16 else target) + "__")].copy()
    u.target = u.target.str.split("__").str[-1]
    exhibit("veterans", u, "target n base score low high")

    def strict(k):
        return get(k).query("arm=='strict'")

    def pivot(k, v):
        return strict(k).pivot(index="season", columns="model", values=v).reset_index()

    s = strict("secondary")
    if i == 15:
        exhibit(
            "official",
            get("accounting").groupby("reconciliation").sum().reset_index(),
            "reconciliation sides possessions raw_error unexplained official_error",
        )
        for ep in ["margin", "scoring"]:
            exhibit(ep, s[s.endpoint == ep], "model n base score low high")
        exhibit("ahead", pivot("pregame_scores", "margin"))
        exhibit(
            "plays",
            strict("events").groupby("model").mean(numeric_only=True).reset_index(),
            "model points rim three line giveaway repeatshot setup",
        )
        exhibit(
            "dist",
            strict("shots").groupby("model").mean(numeric_only=True).reset_index(),
            "model category conversion points selection suppression",
        )
        z = pivot("margins", "margin")
        exhibit("contrast", z, "season expected reverse def10 scale adapt")
        plot(
            z,
            "season",
            ["expected", "reverse", "def10"],
            ["V9", "Reversed", "New defense"],
            "Conditional margin RMSE",
        )
        exhibit("shoot", pivot("shots", "points"))
    if i == 16:
        for k, h in strict("rotation_scores").groupby("cohort"):
            exhibit(k, h, "model n bias mae rmse")
        exhibit("cost", s.query("endpoint=='incoming'"), "model n base score low high")
        exhibit("gap", strict("reserves"))
        for mask, h in strict("filter_scores").groupby("mask"):
            exhibit(
                "activity" + mask, h, "season n active filter10 persistence expanding"
            )
        exhibit("windows", strict("horizons"), "kind window n inc paired update")
        z = strict("hazard")
        exhibit("hazards", z, "season n observed anchor previous score forecast")
        plot(
            z,
            "season",
            ["anchor", "previous", "score"],
            ["Anchor", "V9", "Clock"],
            "Lineup transition Brier",
        )
    if i == 17:
        exhibit(
            "probs",
            strict("probability"),
            "model brier logloss intercept slope ece mce",
        )
        exhibit("sign", s[s.endpoint == "sign"], "model n base score low high")
        exhibit(
            "risk",
            strict("density"),
            "model crps tail coverage80 width80 coverage95 width95",
        )
        exhibit(
            "phase",
            strict("conditional_sign").query("model in ['platt','phase_logit']"),
            "phase model n actual forecast brier selected",
        )
        exhibit(
            "matched",
            strict("screens").query("policy=='matched'"),
            "model n forecast realized failed gap hit",
        )
        exhibit("switches", get("movement").query("panel=='strict'"))
        exhibit("markets", strict("alternatives"))
        for j, x in enumerate([0.1, 0.2, 0.35]):
            exhibit(
                ["small", "medium", "large"][j],
                strict("policies").query("rho==0.4 and limit10==@x"),
                "policy choice active players expected realized tail",
            )
        g = (
            strict("policies")
            .query("rho==0.4")
            .pivot(index="limit10", columns="policy", values="realized")
            .reset_index()
            .rename(columns={"limit10": "Share"})
        )
        plot(
            g,
            "Share",
            ["mean", "robust", "tail"],
            ["Mean", "Robust", "Tail"],
            "Observed total ($M)",
        )
    if i == 18:
        exhibit("register", get("registry"), "metric n halves lag peer corr gains")
        exhibit("stress", get("stress"), "panel phase n known effect base score")
        exhibit(
            "variance",
            strict("attribution"),
            "phase health load skill first second last",
        )
        exhibit("insert", s[s.endpoint == "insertion"], "model n base score low high")
        exhibit(
            "stats",
            get("fitstats").query("model=='v10_joint'"),
            "target n used bias mae rmse r2",
        )
        exhibit("nine", a[a.scope == "V9"], "target base score delta low high")
        exhibit(
            "arrive",
            get("cohorts").query(
                "panel=='strict' and model=='incumbent.v10_joint' and target.str.endswith('__arrivals')",
                engine="python",
            ),
            "target n base score low high",
        )
        z = a[a.scope == "incumbent"].copy()
        exhibit("strict", z, "target n base score delta low high")
        full = c[
            (c.panel == "full")
            & c.target.isin(z.target)
            & (c.model == "incumbent.v10_joint")
        ]
        exhibit("full", full, "target n base score delta low high")
        ad = get("adaptive")
        exhibit(
            "champions",
            ad.merge(z[["target", "panel"]], on=["target", "panel"]).query(
                "model=='v10_joint'"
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
            ["4T", "4U", "4V"],
            ["Rating", "Minutes", "Brier"],
            "Change in native loss units",
        )

    def cases(k):
        p = B / (k + ".parquet")
        assert release[p.name] == sha(p)
        files[str(p.relative_to(ROOT))] = release[p.name]
        return pd.read_parquet(p)

    def rmse(v):
        return float(np.sqrt(np.mean(v**2)))

    def paired(s):
        y = s.groupby("season").sum(numeric_only=True)
        w = np.random.default_rng(10410).multinomial(
            len(y), np.ones(len(y)) / len(y), 10000
        )
        h = w @ y.values
        return np.quantile(h[:, 1] / h[:, 0] - h[:, 3] / h[:, 2], [0.025, 0.975])

    rows = []
    if i == 15:
        g = cases("official_games")
        for (arm, season), h in g.sort_values(["game_id", "team"]).groupby(
            ["arm", "season"]
        ):
            for key in ["epv", "expected", "reverse", "def10", "adapt"]:
                e = (h[key] - h.pts).values.reshape(-1, 2)
                rows.append(
                    [
                        arm,
                        season,
                        key,
                        len(e),
                        rmse(e.mean(1)),
                        rmse(e[:, 0] - e[:, 1]),
                        rmse(e),
                    ]
                )
        t = pd.DataFrame(
            rows, columns="arm season model games common margin team".split()
        )
        exhibit(
            "errors",
            t.groupby(["arm", "model"]).mean().reset_index(),
            "arm model common margin team",
        )
        exhibit(
            "common",
            t[t.arm == "strict"]
            .pivot(index="season", columns="model", values="common")
            .reset_index(),
        )
        exhibit(
            "wider",
            get("secondary").query("arm=='full' and endpoint=='margin'"),
            "model n base score low high",
        )
        exhibit(
            "shotsupport",
            strict("shots").query("model=='transport'"),
            "season n category conversion selection suppression error",
        )
        exhibit(
            "quality",
            get("regular").query("arm=='strict'"),
            "season games possessions matchups unseen novel",
        )
    if i == 16:
        g = cases("rotations").query("arm=='strict'").copy()
        g["bin"] = pd.cut(
            g.route,
            [-np.inf, 5, 15, 25, np.inf],
            labels=["low", "bench", "regular", "high"],
        )
        for (new, k), h in g.groupby(["new", "bin"], observed=True):
            rows.append(
                [
                    new,
                    k,
                    len(h),
                    h.actual.mean(),
                    h.route.mean(),
                    h.balanced.mean(),
                    rmse(h.balanced - h.actual) - rmse(h.route - h.actual),
                ]
            )
        exhibit(
            "ranges",
            pd.DataFrame(
                rows, columns="new role n actual route balanced change".split()
            ),
        )
        exhibit(
            "work",
            get("cohorts")
            .query(
                "panel=='strict' and model=='incumbent.v10_joint' and target.str.startswith('actual_pra__')",
                engine="python",
            )
            .assign(target=lambda x: x.target.str.split("__").str[-1]),
            "target n base score low high",
        )
    if i == 17:
        g = cases("economic").query("panel=='strict'")
        exhibit(
            "bins",
            cases("reliability").query(
                "arm=='strict' and model in ['platt','phase_logit']"
            ),
            "model n pred obs",
        )
        for name in ["phase_logit", "platt", "stack", "location"]:
            for field in ["value", "gap"]:
                a = g["pick_" + name]
                f = g["location"] if name == "location" else g.mu
                x = g.actual if field == "value" else f - g.actual
                y = g.actual if field == "value" else g.mu - g.actual
                z = pd.DataFrame(
                    dict(
                        season=g.season,
                        n=a.astype(int),
                        u=x * a,
                        m=g.flag.astype(int),
                        v=y * g.flag,
                    )
                )
                rows.append([name, field, x[a].mean() - y[g.flag].mean(), *paired(z)])
        exhibit(
            "gaps",
            pd.DataFrame(rows, columns="ranking measure change low high".split()),
        )
        exhibit(
            "cuts",
            strict("screens").query(
                "model in ['mu','phase_logit'] and policy!='matched'"
            ),
            "model policy n forecast realized gap",
        )
        exhibit(
            "correlation",
            strict("policies").query("limit10==0.2"),
            "rho policy active players realized tail",
        )
    if i == 18:
        g = cases("insertion")
        for (arm, known), h in g.groupby(["panel", "known"]):
            rows.append(
                [
                    arm,
                    known,
                    len(h),
                    h.effect.mean(),
                    h.mcse.mean(),
                    np.sqrt(h.sq0.mean()),
                    np.sqrt(h.sq1.mean()),
                ]
            )
        exhibit(
            "missing",
            pd.DataFrame(rows, columns="arm linked n delta mcse base score".split()),
        )
        h = (
            g[g.panel == "strict"]
            .groupby("season")
            .agg(
                n=("rid", "size"),
                linked=("known", "sum"),
                effect=("effect", "mean"),
                base=("sq0", "mean"),
                score=("sq1", "mean"),
            )
            .reset_index()
        )
        h[["base", "score"]] = np.sqrt(h[["base", "score"]])
        exhibit("yearly", h)
        exhibit(
            "conditions",
            get("comparisons")
            .query(
                "target=='net_rating' and model in ['incumbent.v10_defense','incumbent.v10_joint']"
            )
            .assign(model=lambda x: x.model.str.split("_").str[-1]),
            "panel model n base score low high",
        )
        exhibit(
            "veteran",
            get("cohorts")
            .query(
                "panel=='strict' and model=='incumbent.v10_joint' and target.str.startswith('actual_pra__')",
                engine="python",
            )
            .assign(target=lambda x: x.target.str.split("__").str[-1]),
            "target n base score low high",
        )
    assert all("\\midrule\n\\bottomrule" not in p.read_text() for p in d.glob("*.tex"))

    (d / "evidence.json").write_text(json.dumps(files, indent=2))
    (m / "experimental_log.md").write_text(
        "# " + phase + " historical experiments\n\n" + "\n\n".join(log) + "\n"
    )
    (d / "review.md").write_text(
        f"# {phase} review\n\nRun var/tools/paper-orchestra/.venv/bin/python papers/build.py --v10 from the private checkout. Figure and table code is in papers/evidence10.py. For a standalone build unpack source.zip and run tectonic main.tex. Bibliography is embedded. Review conditional sampling, timing, cohort definitions and adverse results before citing. No external submission or authorship approval. Evidence hashes cover input tables. The library manifest covers the final files.\n"
    )
    (d / "experiment.json").write_text(
        json.dumps(
            dict(
                phase=phase,
                target=target,
                panel=panel,
                release=sha(B / "release.json"),
                plan=json.loads((B / "lock.json").read_text()),
                builder=sha(BASE / "evidence10.py"),
            ),
            indent=2,
        )
    )
