"""Generate study 050 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint21"
ev = s / "evidence"
d = base / "050-persistence"


def load(k):
    return json.loads((ev / (k + ".json")).read_text())


def write(name, labels, rows):
    table = [
        r"{\footnotesize\begin{tabular}{l"
        + "r" * (len(labels) - 1)
        + r"}\toprule "
        + " & ".join(labels)
        + r"\\\midrule"
    ]
    table.extend(" & ".join(row) + r"\\" for row in rows)
    table.append(r"\bottomrule\end{tabular}}")
    (d / (name + ".tex")).write_text("\n".join(table))


a = load("I")
b = load("tail")


def num(x):
    return f"{x:.3f}"


def pct(x):
    return f"{100*x:.2f}"


def pair(m):
    return [num(m[0]), pct(m[4])]


keys = ["prior", "old", "xx", "all"]
write(
    "cold",
    ["Panel", "N", "17 ft", "17 H", "19 ft", "19 H", "20 ft", "20 H", "21 ft", "21 H"],
    [
        [name, str(y["n"])] + sum([pair(y["metrics"][k]) for k in keys], [])
        for name in ["original", "transfer", "zone", "hard", "follow", "I"]
        for y in [load(name)]
    ],
)
write(
    "menus",
    ["Arm", "R", "H", "Tail", "Fixed", "ADE", "FDE", "Breaches"],
    [
        [
            k,
            *pair(m),
            num(b["values"][k][0]),
            num(b["values"][k][1]),
            num(m[1]),
            num(m[2]),
            pct(m[5]),
        ]
        for k, m in a["metrics"].items()
    ],
)
write(
    "joint",
    ["Players", "Cold", "Pre", "Earlier", "Both", "Wrong", "Swap", "Rule", "XX"],
    [
        [str(i)]
        + [
            pct(a["joint"][str(i) + "-" + k]["named"])
            for k in [
                "cold",
                "pre",
                "support",
                "both",
                "shuffled",
                "swap",
                "heuristic",
                "XX",
            ]
        ]
        for i in range(1, 6)
    ],
)
write(
    "regret",
    ["Players", "R", "Strict", "IDF1", "Oracle", "Regret"],
    [
        [
            str(i),
            num(v["rmse"]),
            pct(v["strict"]),
            pct(v["identity"][1]),
            pct(v["oracle"]),
            pct(v["regret"]),
        ]
        for i in range(1, 6)
        for v in [a["joint"][str(i) + "-pre"]]
    ],
)
write(
    "calls",
    ["Action", "17 R", "17 H", "19 R", "19 H", "20 R", "20 H", "21 R", "21 H"],
    [
        [label] + sum([pair(a["match"]["by"][str(i)][k]) for k in keys], [])
        for i, label in enumerate(["Switch", "Trap", "Rotate", "Help"], 1)
    ],
)
files = [
    *(s.parent / "sprint20").glob("*.py"),
    *(s.parent / "sprint19").glob("*.py"),
    base.parent / "world_model/transforms.py",
    *(s.parent / "sprint18").glob("*.py"),
    *(s.parent / "sprint17").glob("*.py"),
    *(s.parent / "sprint16").glob("*.py"),
    *(s.parent / "sprint15").glob("*.py"),
    *s.glob("*.py"),
    *s.glob("*.sh"),
    *s.glob("locked/*.py"),
    s / "plan.md",
    s / "protocol.md",
    *(s.parent / "sprint14").glob("*.py"),
    s / "requirements.lock",
    *[p for p in ev.glob("*.json") if p.name != "smoke.json"],
    base / "evidence50.py",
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
    "# Study 050\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text() for p in files if p.suffix in [".md", ".json"]
    )
)
