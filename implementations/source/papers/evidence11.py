"""Aggregate-only manuscript exhibits. Freeze source before generation."""

import json, hashlib
from evidence import BASE, ROOT, table, graphic, write, plt, teal, orange, navy, pd, np

B = ROOT / "var/skills_v11/bench"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
release = json.loads((B / "release.json").read_text())["hashes"]
for i, (phase, target, panel) in enumerate(
    [
        ("4W", "net_rating", "strict_subset"),
        ("4X", "rotation", "strict"),
        ("4Y", "surplus_m", "strict"),
        ("V11", "removal", "strict"),
    ],
    21,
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
    if i < 24:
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
    z["model"] = z.model.str.split("v11_").str[-1]
    exhibit("ablate", z, "model score delta low high p_flip")
    q = get("metric_tests").query("target==@target").copy()
    q["signal"] = q.model.str.split("_", n=1).str[-1]
    exhibit(
        "lab", q.pivot(index="signal", columns="scope", values="delta").reset_index()
    )
    u = get("cohorts").query("panel==@panel and model=='incumbent.v11_joint'").copy()
    u = u[u.target.str.startswith(("actual_min" if i == 22 else target) + "__")].copy()
    u.target = u.target.str.split("__").str[-1]
    exhibit("veterans", u, "target n base score low high")

    def strict(k):
        return get(k).query("arm=='strict'")

    def pivot(k, v):
        return strict(k).pivot(index="season", columns="model", values=v).reset_index()

    s = strict("secondary")

    def case(k):
        p = B / (k + ".parquet")
        assert sha(p) == release[p.name]
        files[str(p.relative_to(ROOT))] = release[p.name]
        return pd.read_parquet(p)

    def weighted(g, cols, by=["model"]):
        c = cols.split()
        x = g.copy()
        x[c] = x[c].mul(x.n, axis=0)
        x = x.groupby(by)[["n"] + c].sum()
        x[c] = x[c].div(x.n, axis=0)
        return x.reset_index()

    def mean(g, by):
        return g.groupby(by).mean(numeric_only=True).reset_index()

    def wide(g, col):
        return g.pivot(index="season", columns="model", values=col).reset_index()

    def comp(ep):
        exhibit(ep, s[s.endpoint == ep], "model n base score delta low high")

    exhibit("register", get("registry"), "metric n halves lag peer corr gains")
    exhibit(
        "special",
        get("specialist").query("target==@target"),
        "metric n base score shuffled",
    )
    exhibit(
        "support",
        get("regular").query("arm=='strict'"),
        "season games possessions matchups unseen novel",
    )
    v = get("cohorts").query("model=='incumbent.v11_joint' and panel=='strict'").copy()
    v = v[v.target.str.startswith("actual_pra__")]
    v.target = v.target.str.split("__").str[-1]
    exhibit("arrivals", v, "target n base score low high")
    z = a[a.scope == "incumbent"].copy()
    exhibit("strict", z, "target n base score delta low high")
    exhibit(
        "full",
        c[
            (c.panel == "full")
            & c.target.isin(z.target)
            & (c.model == "incumbent.v11_joint")
        ],
        "target n base score delta low high",
    )
    exhibit("ten", a[a.scope == "V10"], "target base score delta low high")
    exhibit(
        "winner",
        get("adaptive")
        .merge(z[["target", "panel"]], on=["target", "panel"])
        .query("model=='v11_joint'"),
        "target base score delta low high",
    )
    if i == 21:
        comp("margin")
        comp("pregame")
        exhibit("geometry", get("geometry"))
        exhibit(
            "link",
            get("coord_support")
            .groupby("season")
            .agg(
                games=("game_id", "size"),
                frames=("frames", "sum"),
                shots=("shots", "sum"),
                linked=("linked", "sum"),
            )
            .reset_index(),
        )
        exhibit("track", mean(get("reconstruction"), "model"), "model mae rmse p95")
        exhibit("distance", strict("spatial"), "model n brier logloss bias low high")
        exhibit(
            "broader",
            get("spatial").query("arm=='full'"),
            "model n brier logloss bias low high",
        )
        exhibit("entropy", strict("entropy"), "group n entropy switch hit base score")
        u = strict("within")
        exhibit("shift", weighted(u, "brier bias gap"))
        u = u.pivot(index="fold", columns="model", values="brier").reset_index()
        exhibit("fold", u)
        plot(
            u,
            "fold",
            ["location", "nearest", "uniform"],
            ["Location", "Nearest", "Average gap"],
            "Later Game Pulse Brier",
        )
        h = strict("events")
        exhibit(
            "events",
            weighted(h, "category logloss conversion rmse selection suppression"),
        )
        exhibit(
            "zones",
            h[h.model == "context"],
            "season n attempts category conversion selection suppression",
        )
        exhibit("losses", wide(h, "rmse"))
        g = case("margins").query("arm=='strict'")
        exhibit(
            "prematch",
            g.assign(
                **{
                    k: (g[k] - g.pts) ** 2
                    for k in ["team_pre", "pre", "model", "reverse"]
                }
            )
            .groupby("season")[["team_pre", "pre", "model", "reverse"]]
            .mean()
            .pow(0.5)
            .reset_index(),
        )
    if i == 22:
        for k in ["incoming", "returning", "overall"]:
            comp(k)
        h = strict("activity")
        for mask in ["known", "ledger"]:
            exhibit(
                mask, weighted(h[h["mask"] == mask], "observed forecast brier logloss")
            )
        exhibit(
            "minutes", mean(strict("feedback"), "model"), "model minutes slope logodds"
        )
        exhibit("staff", get("staff"))
        z = strict("hazard")
        for split in ["all", "stable", "change"]:
            exhibit(
                split, weighted(z[z.split == split], "observed forecast brier logloss")
            )
        z = wide(z[z.split == "all"], "brier")
        exhibit("trend", z)
        plot(
            z,
            "season",
            ["age", "clock", "coach"],
            ["Age", "Clock", "Coach"],
            "Next lineup Brier",
        )
        h = strict("rotation_scores").assign(mse=lambda g: g.rmse**2)
        h = weighted(h, "bias mae mse mcse", ["new", "model"])
        h["rmse"] = np.sqrt(h.mse)
        exhibit("sim", h, "new model n bias mae rmse mcse")
        x = case("displacement").query("arm=='strict'")
        exhibit(
            "usage",
            mean(x, "season"),
            "season reserve incoming others unknown total fallback",
        )
        exhibit(
            "activity",
            wide(
                strict("activity").query(
                    "mask=='known' and model in ['v10','active11','feedback','last']"
                ),
                "brier",
            ),
        )
    if i == 23:
        comp("screen")
        comp("sign")
        exhibit("prob", strict("probability"), "model n brier logloss slope ece")
        exhibit("bins", strict("bins"), "model bin n expected observed")
        exhibit("choice", weighted(strict("choice"), "logloss brier rank top5"))
        exhibit("dest", wide(strict("choice"), "logloss"))
        exhibit("moves", strict("movement"), "before after n expected realized hit")
        for k in ["annual", "day", "budget"]:
            exhibit(
                "pick" + k,
                strict("screens").query("mode==@k"),
                "model n expected realized optimism hit cost",
            )
        exhibit(
            "time",
            strict("sequential")
            .groupby("model")[["eligible", "selected", "value", "cost"]]
            .sum()
            .reset_index(),
        )
        exhibit(
            "outside",
            strict("outside").query("model=='robust'"),
            "version outside n value adjusted",
        )
        exhibit("bounds", strict("bounds"), "fraction size low high")
        exhibit(
            "same",
            strict("equal")
            .groupby(["version", "model"])[["n", "cost", "value"]]
            .sum()
            .reset_index(),
        )
        exhibit(
            "deals",
            get("intel_deals")
            .groupby("season")
            .agg(
                deals=("trade_id", "size"),
                picks=("picks", "sum"),
                missing=("incomplete_picks", "sum"),
                salary=("unknown_salary", "sum"),
            )
            .reset_index(),
        )
        exhibit(
            "legal",
            get("cba_trade_screens")
            .groupby("season")
            .agg(sides=("trade_id", "size"), complete=("complete", "sum"))
            .reset_index(),
        )
        g = (
            strict("bins")
            .pivot(index="bin", columns="model", values="observed")
            .reset_index()
        )
        plot(
            g,
            "bin",
            ["platt", "prob"],
            ["Platt", "Risk stack"],
            "Observed fraction above zero",
        )
    if i in [23, 24]:
        exhibit(
            "policies",
            strict("policies").query("rho==.4"),
            "cap model active legs expected realized".replace("model", "policy"),
        )
        exhibit(
            "correlation",
            strict("policies").query("cap==.2"),
            "rho policy active legs expected realized",
        )
        exhibit(
            "density",
            strict("density").query("phase=='all'"),
            "model n rmse crps c80 c90 c95 width90",
        )
        exhibit("linked", strict("linked"), "phase model n base score low high")
    if i == 24:
        for k, group in [
            ("first", ["V1", "V2", "V3", "V4", "V5"]),
            ("second", ["V6", "V7", "V8", "V9", "V10"]),
        ]:
            exhibit(
                k,
                a[a.scope.isin(group)]
                .pivot(index="target", columns="scope", values="base")
                .reset_index(),
            )
        exhibit(
            "stats",
            get("fitstats").query("model=='v11_joint'"),
            "target n used bias mae rmse r2",
        )
        exhibit("stress", get("stress"), "panel phase n known effect se score")
        exhibit(
            "phases",
            strict("density").query("model=='V11'"),
            "phase n rmse crps pit c90 width90",
        )
        g = case("insertion").query("panel=='strict'").copy()
        g["load"] = g.health_load - g.health
        g["skill"] = g.sd_effect**2 - g.health_load
        g["last"] = g.sd_effect**2 - g.efficiency_load
        exhibit("variance", mean(g, "phase"), "phase health load skill efficiency last")
        exhibit("missing", mean(g, "known"), "known effect mcse sd spread sq0 sq1")
        t = g.groupby("season")[["sq0", "sq1"]].mean().pow(0.5).reset_index()
        exhibit("yearly", t)
        plot(t, "season", ["sq0", "sq1"], ["Phase", "Insertion"], "Surplus RMSE ($M)")

    fig, axs = plt.subplots(3, 1, figsize=(7.1, 7.3))
    def lines(ax, g, key, fields, title):
        for color, (col, label) in zip([teal, orange, navy], fields.items()):
            ax.plot(g[key], g[col], ".-", color=color, label=label)
        ax.set_title(title, loc="left", fontsize=10)
        ax.grid(axis="y", alpha=.2)
        ax.legend(frameon=False, fontsize=8, loc="center left", bbox_to_anchor=(1, .5))
        ax.tick_params(labelsize=8)
    if i == 21:
        g = mean(get("reconstruction"), "model")
        axs[0].barh(g.model, g.rmse, color=teal)
        axs[0].set_title("Recovery RMSE in feet under simulated errors",loc="left",fontsize=10)
        g = get("geometry")
        lines(axs[1],g,"season",{"entropy":"Ambiguity","change":"Nearest change"},"Two provider snapshots")
        axs[1].set_xticks([2016,2026])
        for line in axs[1].lines:
            line.set_linestyle("none")
        lines(axs[2],strict("events").query("model=='context'"),"season",{"selection":"Selection","suppression":"Conversion"},"Absolute first-shot contributions in points")
    if i == 22:
        g = case("history").query("arm=='strict' and known and season>=2018").copy()
        g["bin"] = 10 * (g.mid.clip(0,100)//10)
        lines(axs[0],mean(g[["bin","active","active11"]],"bin"),"bin",{"active":"Observed","active11":"Filter"},"Participation by prior three-day load (bin start, minutes)")
        g = weighted(case("hazards").query("arm=='strict' and age<20"), "observed forecast", ["age"])
        g[["observed","forecast"]] = (1-g[["observed","forecast"]]).cumprod()
        lines(axs[1],g,"age",{"observed":"Observed","forecast":"Clock"},"Pooled survival by offensive transition")
        lines(axs[2],mean(case("displacement").query("arm=='strict'"),"season"),"season",{"incoming":"Incoming","others":"Others","unknown":"Reserve"},"Paired displacement in minutes")
    if i == 23:
        g=get("intel_deals").groupby("season").agg(total=("trade_id","size"),gap=("unknown_salary","sum")).reset_index()
        lines(axs[0],g,"season",{"total":"Trades","gap":"Salary flags"},"Trade inventory and missing salary counts")
        g=strict("policies").query("rho==.4 and cap==.2").sort_values("legs")
        lines(axs[1],g,"legs",{"expected":"Expected","realized":"Realized"},"Portfolio totals in millions by selected legs")
        lines(axs[2],strict("bounds").query("size==10"),"fraction",{"low":"Lower","high":"Upper"},"Value bounds in millions by unsupported share")
    if i == 24:
        g=strict("density").query("phase=='all'")
        lines(axs[0],g,"model",{"c80":"80%","c90":"90%","c95":"95%"},"Empirical interval coverage")
        g=get("stress").query("panel=='strict'")
        lines(axs[1],g,"phase",{"known":"Known","n":"All"},"Coverage of previous player profiles")
        g=strict("policies").query("cap==.2").pivot(index="rho",columns="policy",values="realized").reset_index()
        lines(axs[2],g,"rho",{"mean":"Mean","robust":"Robust","tail":"Tail"},"Realized millions by assumed correlation")
    graphic(d,"mechanisms",fig)

    (d / "evidence.json").write_text(json.dumps(files, indent=2))
    (m / "experimental_log.md").write_text(
        "# " + phase + " historical experiments\n\n" + "\n\n".join(log) + "\n"
    )
    (d / "review.md").write_text(
        f"# {phase} review\n\nRun var/tools/paper-orchestra/.venv/bin/python papers/build.py --v11 from the private checkout. Figure and table code is in papers/evidence11.py. For a standalone build unpack source.zip and run tectonic main.tex. Bibliography is embedded. Review conditional sampling, timing, cohort definitions and adverse results before citing. No external submission or authorship approval. Evidence hashes cover input tables. The library manifest covers the final files.\n"
    )
    (d / "experiment.json").write_text(
        json.dumps(
            dict(
                phase=phase,
                target=target,
                panel=panel,
                release=sha(B / "release.json"),
                plan=json.loads((B / "lock.json").read_text()),
                builder=sha(BASE / "evidence11.py"),
            ),
            indent=2,
        )
    )
