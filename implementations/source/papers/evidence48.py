"""Generate study 048 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint19"
ev = s / "evidence"
d = base / "048-equivariance"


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


a = load("G")
b = load("tail")


def num(x):
    return f"{x:.3f}"


def pct(x):
    return f"{100*x:.2f}"


def pair(m):
    return [num(m[0]), pct(m[4])]


keys = ["prior", "old", "all"]
write(
    "cold",
    ["Panel", "N", "17 ft", "17 H", "18 ft", "18 H", "19 ft", "19 H"],
    [
        [name, str(y["n"])] + sum([pair(y["metrics"][k]) for k in keys], [])
        for name in ["original", "transfer", "zone", "hard", "follow", "G"]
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
    ["Hidden", "Return", "R", "IDF1", "Swaps", "Crossed", "Cross IDF1"],
    [
        [
            k[0],
            k[2],
            num(v["rmse"]),
            pct(v["identity"][1]),
            str(v["identity"][2]),
            str(v["cross"]),
            pct(v["crossID"][1]) if v["crossID"] else "--",
        ]
        for k, v in a["gaps"].items()
    ],
)
files = [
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
    *ev.glob("*.json"),
    base / "evidence48.py",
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
    "# Study 048\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text() for p in files if p.suffix in [".md", ".json"]
    )
)
