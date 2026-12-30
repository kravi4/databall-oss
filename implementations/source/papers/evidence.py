"""Make manuscript exhibits directly from frozen aggregate tables."""

from pathlib import Path
import hashlib, json, shutil
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
import pandas as pd
import numpy as np

BASE = Path(__file__).resolve().parent
ROOT = BASE.parent
dirs = [BASE / name for name in ("001-foundations", "002-transfer", "003-latent")]
labels = {
    "expansion": "Role expansion",
    "removal": "Peer absence",
    "unseen": "First lineup",
    "rotation": "Rotation",
    "relocation": "Arrival PRA",
    "opponent": "New defense",
    "net_rating": "Net rating",
    "surplus_m": "Surplus",
    "wins": "Wins proxy",
}
plt.rcParams.update(
    {
        "font.size": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "axes.edgecolor": "#9da8ad",
        "axes.labelcolor": "#183340",
        "text.color": "#183340",
        "xtick.color": "#183340",
        "ytick.color": "#183340",
    }
)
teal = "#007a75"
navy = "#193c59"
orange = "#bc4b24"


def table(cols, rows):
    def cell(x):
        if isinstance(x, (float, np.floating)):
            return f"{x:.5f}"
        return str(x).replace("_", " ").replace("%", r"\%")

    return "\n".join(
        [
            r"\begin{center}\small\setlength{\tabcolsep}{4pt}\begin{tabular}{l"
            + "r" * (len(cols) - 1)
            + r"}\toprule",
            " & ".join(cols) + r"\\ \midrule",
            *[" & ".join(map(cell, r)) + r"\\" for r in rows],
            r"\bottomrule\end{tabular}\end{center}",
        ]
    )


def write(d, k, data):
    (d / (k + ".tex")).write_text(data + "\n")


def graphic(d, k, fig):
    fig.tight_layout()
    fig.savefig(d / (k + ".pdf"), bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(
        d / "materials" / "figures" / (k + ".png"), dpi=165, bbox_inches="tight"
    )
    plt.close(fig)


def build(d, v):
    m = d / "materials"
    (m / "figures").mkdir(parents=True, exist_ok=True)
    ledger = {}

    def load(k):
        path = ROOT / f"var/skills_v{v}/bench/{k}.csv"
        ledger[str(path.relative_to(ROOT))] = hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        return pd.read_csv(path)

    path = ROOT / "var/skills_v5/bench/coverage.csv"
    ledger[str(path.relative_to(ROOT))] = hashlib.sha256(path.read_bytes()).hexdigest()
    c = pd.read_csv(path).set_index(["season", "arm"])
    write(
        d,
        "ledger",
        table(
            ["End", "Games", "Strict", "Possessions", "Strict poss.", "Stage"],
            [
                [
                    y,
                    *[
                        f"{c.loc[(y, a), k]:,}"
                        for k in ["games", "possessions"]
                        for a in ["full", "strict"]
                    ],
                    "Development" if y < 2018 else "Evaluation",
                ]
                for y in range(2015, 2027)
            ],
        ),
    )
    z = load("primary")
    z["name"] = z.target.map(labels)
    a = z.query("scope=='incumbent'").copy()
    a["gain"] = -100 * a.delta / a.base
    write(
        d,
        "effects",
        table(
            [
                "Endpoint",
                "Cases",
                "Control",
                "Candidate",
                r"$\Delta$",
                "Lower",
                "Upper",
            ],
            [
                [r.name, f"{r.n:,}", r.base, r.score, r.delta, r.low, r.high]
                for r in a.itertuples()
            ],
        ),
    )
    scopes = ["V" + str(i) for i in range(1, v)]
    p = z.pivot(index="name", columns="scope", values="base")
    write(
        d,
        "prior",
        table(["Endpoint"] + scopes, [[k, *r[scopes]] for k, r in p.iterrows()]),
    )
    z["adj"] = z["holm_30" if v == 5 else "adjusted"]
    write(
        d,
        "tests",
        table(
            [
                "Endpoint",
                "Better years",
                r"$p_{\rm flip}$",
                r"$p_{\rm Holm}$",
                "Gain (\\%)",
            ],
            [
                [
                    r.name,
                    str(r.years_better) + "/9",
                    r.p_flip,
                    r.adj,
                    -100 * r.delta / r.base,
                ]
                for r in z[z.scope == "incumbent"].itertuples()
            ],
        ),
    )
    fig, ax = plt.subplots(figsize=(6.3, 3.15))
    a = a.sort_values("gain")
    for i, r in enumerate(a.itertuples()):
        ax.plot(
            [-100 * r.high / r.base, -100 * r.low / r.base], [i, i], lw=1.7, color=navy
        )
        ax.scatter(r.gain, i, color=teal if r.gain > 0 else orange, s=31, zorder=3)
    ax.axvline(0, color="#7d8d93", ls="--", lw=0.8)
    ax.axvline(0.5, color=teal, ls=":", lw=1)
    ax.set_yticks(range(len(a)), a.name)
    ax.set_xlabel(
        "Reduction in loss relative to the control (%)   •   positive favors the candidate"
    )
    ax.grid(axis="x", alpha=0.15)
    graphic(d, "forest", fig)
    k = {5: "ensemble", 6: "joint", 7: "joint"}[v]
    folds = load("folds")
    f = folds[
        (folds.model == f"incumbent.v{v}_{k}")
        & folds.panel.isin(["strict", "strict_subset"])
        & folds.target.isin(a.target)
    ]
    pivot = f.pivot(index="season", columns="target", values="delta")
    write(
        d,
        "annual",
        table(
            ["Year"]
            + [labels[x] for x in ["relocation", "rotation", "removal", "expansion"]],
            [
                [y, *r[["relocation", "rotation", "removal", "expansion"]]]
                for y, r in pivot.iterrows()
            ],
        ),
    )
    cohorts = load("cohort_tests" if v == 5 else "cohorts")
    h = cohorts[
        (cohorts.model == f"incumbent.v{v}_{k}")
        & (cohorts.panel == "strict")
        & cohorts.target.str.startswith("actual_pra__")
    ]
    write(
        d,
        "groups",
        table(
            ["Arrival group", "Cases", "Control", "Candidate", "Lower", "Upper"],
            [
                [
                    r.target.split("__")[1].replace("large_projected_role_", "role "),
                    r.n,
                    r.base,
                    r.score,
                    r.low,
                    r.high,
                ]
                for r in h.itertuples()
            ],
        ),
    )
    fig, ax = plt.subplots(figsize=(6.4, 2.9))
    if v == 5:
        q = (
            load("duration")
            .query("panel=='strict'")
            .pivot(index="minimum", columns="model", values="rmse")
        )
        for c, col in zip(["refit_V4", "v5_ensemble", "v5_pair"], [navy, teal, orange]):
            ax.plot(
                q.index,
                q.anchor - q[c],
                marker="o",
                ms=4,
                label=c.replace("_", " "),
                color=col,
            )
        ax.set_xticks(q.index)
        ax.set_xlabel("Minimum first-game lineup possessions")
        ax.set_ylabel("Control RMSE − model RMSE")
        write(
            d,
            "duration",
            table(
                ["Minimum", "Control", "V4", "V5 mean", "V5 pair"],
                [
                    [i, r.anchor, r.refit_V4, r.v5_ensemble, r.v5_pair]
                    for i, r in q.iterrows()
                ],
            ),
        )
    elif v == 6:
        q = load("stability").query("arm=='strict'")
        for c, col in zip(["opoints", "othree", "dpoints"], [teal, navy, orange]):
            f = q[q.feature == c]
            ax.plot(
                range(4),
                f.correlation,
                marker="o",
                label={
                    "opoints": "Offense",
                    "othree": "Three volume",
                    "dpoints": "Defense",
                }[c],
                color=col,
            )
        ax.set_xticks(range(4), ["<1,000", "1,000–3,999", "4,000–9,999", "10,000+"])
        ax.set_xlabel("Earlier window exposure (possessions)")
        ax.set_ylabel("Two-year correlation")
        h = load("trials_strict").query("sample=='all'")
        write(
            d,
            "trials",
            table(
                ["Outcome", "Movers", "Adjusted", "Lower", "Upper", "Matched"],
                [
                    [r.outcome, r.treated, r.aipw, r.low, r.high, r.paired]
                    for r in h.itertuples()
                ],
            ),
        )
        h = load("conditional_scores").query("model!='v6_joint'")
        write(
            d,
            "risk",
            table(
                ["Outcome", "Bank", "Cases", "CRPS", "Width", "Coverage"],
                [
                    [labels[r.target], r.style, r.n, r.crps, r.width, r.coverage]
                    for r in h.itertuples()
                ],
            ),
        )
    else:
        q = load("rotation_audit").query(
            "panel=='strict' and target in ['all_anchor','arrivals_anchor','returning_anchor']"
        )
        for i, (c, col) in enumerate(
            zip(["base_only", "hurdle", "projected"], [navy, teal, orange])
        ):
            h = q[q.model == c]
            ax.bar(
                np.arange(3) + (i - 1) * 0.23,
                h.base - h.score,
                width=0.22,
                color=col,
                label=["Roster only", "Two-part", "Capped"][i],
            )
        ax.set_xticks(range(3), ["All", "Incoming", "Returning"])
        ax.set_ylabel("RMSE reduction (minutes)")
        write(
            d,
            "audit",
            table(
                ["Group", "Cases", "Control", "Roster", "Role", "Both", "Capped"],
                [
                    [
                        s.split("_")[0],
                        int(g.n.iloc[0]),
                        g.base.iloc[0],
                        *[
                            g.set_index("model").loc[k, "score"]
                            for k in ["base_only", "role_only", "hurdle", "projected"]
                        ],
                    ]
                    for s, g in q.groupby("target")
                ],
            ),
        )
        h = load("risk_scores").query("panel=='strict' and metric=='crps'")
        write(
            d,
            "risk",
            table(
                ["Outcome", "Model", "Local", "Test", "Lower", "Upper", "Better"],
                [
                    [
                        labels[r.target],
                        r.method,
                        r.reference,
                        r.candidate,
                        r.low,
                        r.high,
                        r.years_lower,
                    ]
                    for r in h.itertuples()
                ],
            ),
        )
        dec = load("decisions").query("panel=='strict' and method=='local'")
        write(
            d,
            "screen",
            table(
                [
                    "Penalty",
                    "Flagged",
                    "Abstain",
                    "Mean",
                    "Lower",
                    "Upper",
                    "Nonpositive",
                ],
                [
                    [
                        r.penalty,
                        r.flagged,
                        r.abstain,
                        *[
                            x if pd.notna(x) else "--"
                            for x in [r.mean_label, r.low, r.high, r.nonpositive]
                        ],
                    ]
                    for r in dec.itertuples()
                ],
            ),
        )
        load("routing")
        load("rotation_scores")
        load("adaptive")
    ax.axhline(0, lw=0.7, color="#667580")
    ax.grid(axis="y", alpha=0.16)
    ax.legend(loc="best", frameon=False, ncol=3, fontsize=8)
    graphic(d, "diagnostic", fig)
    (d / "evidence.json").write_text(json.dumps(ledger, indent=2))
    (m / "experimental_log.md").write_text(
        "Historical exploratory comparisons. Lower RMSE wins. No deployment. Evidence by scope follows.\n\n"
        + z.to_csv(index=False)
        + ("\nDownside screen\n" + dec.to_csv(index=False) if v == 7 else "")
        + "\nSubgroups\n"
        + cohorts[cohorts.target.str.startswith("actual_pra__")]
        .query("scope=='incumbent' and panel=='strict'")
        .to_csv(index=False)
    )


if __name__ == "__main__":
    for d, v in zip(dirs, [5, 6, 7]):
        build(d, v)

    from evidence19 import build as build_tracking19
    build_tracking19()

if __name__ == "__main__":
    from evidence20 import build as build_tracking20
    build_tracking20()

if __name__ == "__main__":
    from evidence21 import build as build_tracking21
    build_tracking21()

if __name__ == "__main__":
    from evidence22 import build as build_tracking22
    build_tracking22()

if __name__ == "__main__":
    from evidence23 import build as build_tracking23
    build_tracking23()

if __name__ == "__main__" and (ROOT / "var/skills_v13/bench/release.json").exists():
    from evidence13 import build as build_v13
    build_v13()

if __name__ == "__main__":
    from evidence24 import build as build_tracking24
    build_tracking24()

if __name__ == "__main__":
    from evidence25 import build as build_tracking25
    build_tracking25()

if __name__ == "__main__":
    from evidence26 import build as build_tracking26
    build_tracking26()

if __name__ == "__main__":
    from evidence27 import build as build_tracking27
    build_tracking27()

if __name__ == "__main__" and (ROOT / "var/history_ab_r2/sha256.json").is_file():
    from evidence_history import build as build_history
    build_history()

def build_private_teammates_061():
    """Manual only, following BI17 session and rights checks."""
    import subprocess
    directory = ROOT / "basketball_intelligence/bi17"
    subprocess.run([str(ROOT / ".venv/bin/python"), "-B", "eligibility.py"], cwd=directory, check=True)
    subprocess.run([str(ROOT / "var/tools/paper-orchestra/.venv/bin/python"), "-B",
                    str(ROOT / "papers/evidence61.py")], cwd=directory, check=True)

def build_private_shotmix_063():
    """Manual BI18 only with current local authorization."""
    import subprocess
    subprocess.run([str(ROOT / "var/tools/paper-orchestra/.venv/bin/python"), "-B",
                    str(ROOT / "papers/evidence63.py")], cwd=ROOT / "basketball_intelligence/bi18", check=True)

def build_private_advantage_064():
    """Manual use only in an authorized local BI19 session."""
    import subprocess
    subprocess.run([str(ROOT / "var/tools/paper-orchestra/.venv/bin/python"), "-B",
                    str(ROOT / "papers/evidence64.py")], cwd=ROOT / "basketball_intelligence/bi19", check=True)

def build_private_discovery_065():
    """Manual BI20 aggregate exhibits, only during an authorized local run."""
    import subprocess
    subprocess.run([str(ROOT / "var/tools/paper-orchestra/.venv/bin/python"), "-B",
                    str(ROOT / "papers/evidence65.py")], cwd=ROOT / "basketball_intelligence/bi20", check=True)

def build_private_scout_068():
    """Manual exhibit rebuild in an authorized local BI21 session."""
    import subprocess
    subprocess.run([str(ROOT / "var/tools/paper-orchestra/.venv/bin/python"), "-B",
                    str(ROOT / "papers/evidence68.py")], cwd=ROOT / "basketball_intelligence/bi21", check=True)

def build_private_collective_069():
    """Manual local BI22 exhibit rebuild under renewed private authority."""
    import subprocess
    subprocess.run([str(ROOT / "var/tools/paper-orchestra/.venv/bin/python"), "-B",
                    str(ROOT / "papers/evidence69.py")], cwd=ROOT / "basketball_intelligence/bi22", check=True)
