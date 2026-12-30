"""Generate study 044 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint15"
ev = s / "evidence"
d = base / "044-transfer"


def load(k):
    return json.loads((ev / (k + ".json")).read_text())


def write(name, labels, rows):
    table = [
        r"{\small\begin{tabular}{l"
        + "r" * (len(labels) - 1)
        + r"}\toprule "
        + " & ".join(labels)
        + r"\\\midrule"
    ]
    table.extend(" & ".join(row) + r"\\" for row in rows)
    table.append(r"\bottomrule\end{tabular}}")
    (d / (name + ".tex")).write_text("\n".join(table))


names = ["original", "follow", "transfer", "hard", "zone", "C"]
tab = {n: load(n) for n in names}


def values(q):
    return [
        f"{z:.3f}" if i < 3 else f"{100*z:.2f}" if i < 6 else f"{z/5:.2f}"
        for i, z in enumerate(q)
    ]


write(
    "cold",
    "Panel N Prior New ADE FDE PriorPct NewPct".split(),
    [
        [
            n,
            str(v["n"]),
            values(v["metrics"]["prior"])[0],
            *values(v["metrics"]["ABCDEF"])[:3],
            values(v["metrics"]["prior"])[4],
            values(v["metrics"]["ABCDEF"])[4],
        ]
        for n, v in tab.items()
    ],
)
write(
    "risk",
    "Panel Hit Whole Viol. First Radius Cover Fallback Sec".split(),
    [
        [
            n,
            *values(v["metrics"]["ABCDEF"])[3:],
            f"{v['radius']:.1f}",
            f"{100*v['coverage']:.1f}",
            f"{100*v['fallback']:.1f}",
            f"{v['seconds']:.1f}",
        ]
        for n, v in tab.items()
    ],
)
write(
    "deltas",
    ["Panel", "Lower ft", "Upper ft", "Lower pp", "Upper pp"],
    [
        [n]
        + [
            f"{v['paired']['prior'][i][j]*(100 if j else 1):.3f}"
            for j in (0, 1)
            for i in (0, 1)
        ]
        for n, v in tab.items()
    ],
)
rows = []
for key in [
    "prior",
    "extended",
    "adapted",
    "geo",
    "diffusion",
    "physical",
    *list(tab["C"]["metrics"])[:17],
]:
    rows.append(
        [key]
        + [
            values(tab[n]["metrics"][key])[j]
            for n in ["original", "transfer", "C"]
            for j in (0, 4)
        ]
    )
write("paths", ["Menu", "A ft", "A pct", "B ft", "B pct", "C ft", "C pct"], rows)
write(
    "context",
    ["Estimate", "Transfer ft", "Pct", "Zone ft", "Pct", "C ft", "Pct"],
    [
        [key]
        + [
            values(tab[n]["metrics"][key])[j]
            for n in ["transfer", "zone", "C"]
            for j in (0, 4)
        ]
        for key in [
            "ABCDEF",
            "team",
            "signature",
            "historyABCDF",
            "historyABDEF",
            "historyABCDEF",
        ]
    ],
)
diag = load("diagnostics")
write(
    "probes",
    ["Model", "Probe pct", "Rank", "SD", "RMSE"],
    [
        [k]
        + [
            f"{sum(row[i] for row in diag[k])/3*(100 if not i else 1):.3f}"
            for i in range(4)
        ]
        for k in ["base", "B", "AB"]
    ],
)
write(
    "history",
    ["Seed", "True", "Shuffled", "Empty", "One step", "Max drift"],
    [
        [k]
        + [values(v[a])[0] for a in ["correct", "shuffled", "empty", "step"]]
        + [f"{v['permutationMax']:.6f}"]
        for k, v in diag["support"].items()
    ],
)
write(
    "pairs",
    ["Panel", "Mode", "ft", "Whole", "PI ft", "IDF1", "Switch", "Close N", "ID close"],
    [
        [
            n,
            m,
            values(v["metrics"])[0],
            values(v["metrics"])[4],
            f"{v['identity'][0]:.2f}",
            f"{100*v['identity'][1]:.1f}",
            str(v["identity"][2]),
            str(v["cross"]),
            f"{100*v['crossID'][1]:.1f}" if v["crossID"] else "--",
        ]
        for n in ["original", "transfer"]
        for m, v in load(n + "pair").items()
    ],
)
files = [
    *s.glob("*.py"),
    *s.glob("*.sh"),
    *s.glob("locked/*.py"),
    s / "plan.md",
    s / "protocol.md",
    *(s.parent / "sprint14").glob("*.py"),
    s / "requirements.lock",
    *ev.glob("*.json"),
    base / "evidence44.py",
    s.parent / "sprint10/pilot.py",
    s.parent / "sprint10/sim.py",
    *[s.parent / "sprint11" / f for f in ("eval11.py", "model.py", "inputs.py")],
    *(s.parent / "sprint12").glob("*.py"),
    *(s.parent / "sprint13").glob("*.py"),
]
(d / "evidence.json").write_text(
    json.dumps(
        {
            str(p.relative_to(base.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in files
        },
        indent=2,
    )
)
(d / "materials/experimental_log.md").write_text(
    "# Study 044\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text() for p in files if p.suffix in [".md", ".json"]
    )
)
