"""Generate study 047 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint18"
ev = s / "evidence"
d = base / "047-adaptive"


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


a = load("F")
b = load("tail")


def num(x):
    return f"{x:.3f}"


def pct(x):
    return f"{100*x:.2f}"


def pair(m):
    return [num(m[0]), pct(m[4])]


keys = ["prior", "base", "BCDEF"]
write(
    "cold",
    ["Panel", "N", "17 ft", "17 H", "Direct ft", "Direct H", "18 ft", "18 H"],
    [
        [name, str(y["n"])] + sum([pair(y["metrics"][k]) for k in keys], [])
        for name in ["original", "transfer", "zone", "hard", "follow", "F"]
        for y in [load(name)]
    ],
)
write(
    "menus",
    ["Arm", "R", "H", "Tail", "Fixed", "Median", "P90", "P99"],
    [
        [k, *pair(m), *[num(b["values"][k][i]) for i in (0, 1, 3, 4, 6)]]
        for k, m in a["metrics"].items()
    ],
)
write(
    "quality",
    ["Arm", "ADE", "FDE", "Hit", "Violation", "First (s)"],
    [
        [k, num(v[1]), num(v[2]), pct(v[3]), pct(v[5]), num(v[6] / 5)]
        for k in keys + ["causal", "lag", "back", "adaptive"]
        for v in [a["metrics"][k]]
    ],
)
diag = a["diagnostic"]
write(
    "actions",
    ["Action", "Truth", "Calls", "Recall"],
    [
        [
            k,
            str(sum(diag["confusion"][i])),
            str(sum(row[i] for row in diag["confusion"])),
            pct(diag["recall"][i]),
        ]
        for i, k in enumerate(["Base", "Help", "Switch", "Trap", "Rotate", "Closeout"])
    ],
)
write(
    "joint",
    ["Hidden", "Return", "R", "IDF1", "Swaps", "Close plays", "Close IDF1"],
    [
        [
            k[0],
            k[2],
            num(v["metrics"][0]),
            pct(v["id"][1]),
            str(v["id"][2]),
            str(v["close"]),
            pct(v["closeID"][1]) if v["closeID"] else "--",
        ]
        for k, v in a["joint"].items()
    ],
)
files = [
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
    *ev.glob("*.json"),
    base / "evidence47.py",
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
    "# Study 047\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text() for p in files if p.suffix in [".md", ".json"]
    )
)
