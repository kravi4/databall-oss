"""Private V13 tables from versioned derived outputs."""

import json, hashlib
from evidence import BASE, ROOT, plt, graphic, table, pd, np

B = ROOT / "var/skills_v13/bench"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build():
    release = json.loads((B / "release.json").read_text())["hashes"]
    for number in range(30, 34):
        d = next(BASE.glob(f"{number:03}-*"))
        m = d / "materials"
        (m / "figures").mkdir(parents=True, exist_ok=True)
        files = {}
        log = []

        def get(k):
            p = B / (k + ".csv")
            assert sha(p) == release[p.name]
            files[str(p.relative_to(ROOT))] = sha(p)
            return pd.read_csv(p)

        def strict(k):
            return get(k).query("arm=='strict'")

        def tab(name, z, cols):
            a = z[cols.split()]
            log.append("## " + name + "\n\n" + a.to_csv(index=False))
            (d / (name + ".tex")).write_text(
                table(
                    [k.replace("_", " ") for k in a.columns],
                    a.itertuples(index=False, name=None),
                )
            )

        f = strict("focus")
        tab("focus", f, "hypothesis n base score delta low high holm")
        g = get("primary")
        v = g[g.scope == "incumbent"].copy()
        for name in ["V12", "V6"]:
            v[name] = v.target.map(g[g.scope == name].set_index("target").base)
        tab("bench", v, "target n base V6 V12 score")
        reg = get("regular").pivot(
            index="season", columns="arm", values=["games", "possessions"]
        )
        reg.columns = ["games full", "games strict", "poss full", "poss strict"]
        reg.columns = ["games", "strict", "poss", "trusted"]
        tab("sample", reg.reset_index(), "season games strict poss trusted")
        tab("power", get("power"), "years rho shift nominal first_holm")
        yr = strict("focus_year")
        fig, axes = plt.subplots(1, 3, figsize=(10, 3.1))
        for ax, (h, z) in zip(axes, yr.groupby("hypothesis")):
            delta = z.score - z.base
            ax.bar(z.season, delta, color=np.where(delta < 0, "#00796b", "#bd5d28"))
            ax.axhline(0, lw=0.7, color="black")
            ax.set_title(h)
            ax.tick_params(axis="x", rotation=45)
        axes[0].set_ylabel("RMSE change in target units")
        graphic(d, "forest", fig)
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
        a, b = axes
        if number == 30:
            t = strict("strength").query("start==2019")
            tab("first", t, "model n base score low high p")
            z = strict("annual").query("model in ['basic','h1','schedule','ou']")
            tab(
                "second",
                z.pivot(index="season", columns="model", values="rmse").reset_index(),
                "season basic h1 schedule ou",
            )
            for name, r in z.groupby("model"):
                a.plot(r.season, r.rmse, label=name)
            a.legend()
            a.set_ylabel("Margin RMSE")
            b.barh(t.model, t.score - t.base, color="#00796b")
            b.set_xlabel("RMSE relative to basic")
        elif number == 31:
            z = get("registry")
            tab("first", z, "metric n halves lag peer corr gains")
            t = strict("extra").query("variant=='profile'")
            tab("second", t, "metric n base score low high holm")
            a.barh(z.metric, z.halves, color="#00796b")
            a.set_xlabel("Alternating game correlation")
            b.barh(t.metric, 100 * (1 - t.score / t.base), color="#193d55")
            b.set_xlabel("Next season gain (%)")
        elif number == 32:
            t = strict("extra").query("variant=='interactions'")
            tab("first", t, "metric n base score low high")
            z = strict("rotations")
            tab("second", z, "method n mae gain risk missing")
            tab("horizons", strict("attrition"), "horizon n linked pra games observed")
            s = (
                strict("screen")
                .groupby(["model", "penalty"])[["selected", "total_m", "negative"]]
                .sum()
                .reset_index()
            )
            tab("finance", s, "model penalty selected total_m negative")
            a.barh(z.method, z.mae, color="#193d55")
            a.set_xlabel("Minutes MAE")
            for k, r in s.groupby("model"):
                b.plot(r.penalty, r.total_m, "o-", label=k)
            b.legend(fontsize=8)
            b.set_xlabel("Downside penalty")
            b.set_ylabel("Selected total ($M)")
        else:
            t = strict("distribution").query("year==0 and model=='h1'")
            tab("first", t, "level coverage width upper lower")
            z = strict("distribution").query("level==.9 and model=='h1'")
            tab("second", z, "year n brier logloss crps intercept slope")
            u = strict("reliability").query("model=='h1'")
            a.plot([0, 1], [0, 1], "--", color="grey")
            a.plot(u.probability, u.frequency, "o-", color="#00796b")
            a.set_xlabel("Forecast")
            a.set_ylabel("Observed win rate")
            b.bar(u.bin, u.pit, color="#193d55")
            b.set_xlabel("PIT decile")
            b.set_ylabel("Games")
        graphic(d, "diagnostic", fig)
        (m / "experimental_log.md").write_text("\n".join(log))
        (d / "evidence.json").write_text(json.dumps(files, indent=2))
        (d / "experiment.json").write_text(
            json.dumps(
                dict(
                    release=sha(B / "release.json"),
                    plan=sha(B / "lock.json"),
                    historical=True,
                    live=0,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    build()
