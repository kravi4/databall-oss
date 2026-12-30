"""Generate study 045 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint16"
ev = s / "evidence"
d = base / "045-behavior"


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


names = ["original", "follow", "transfer", "hard", "zone", "D"]
tabs = {n: load(n) for n in names}
a = tabs["D"]


def num(v):
    return f"{v:.3f}"


def pct(v):
    return f"{100*v:.2f}"


def pair(v):
    return [num(v[0]), pct(v[4])]


write(
    "cold",
    "Source N Prior Whole New Whole ADE FDE".split(),
    [
        [
            n,
            str(v["n"]),
            *pair(v["metrics"]["prior"]),
            *pair(v["metrics"]["BCDEF"]),
            *map(num, v["metrics"]["BCDEF"][1:3]),
        ]
        for n, v in tabs.items()
    ],
)
write(
    "quality",
    "Source Hit Viol. First Cover Fallback Regret Worse Sec".split(),
    [
        [
            n,
            pct(v["metrics"]["BCDEF"][3]),
            pct(v["metrics"]["BCDEF"][5]),
            num(v["metrics"]["BCDEF"][6] / 5),
            pct(v["coverage"]),
            pct(v["fallback"]),
            num(v["regret"]),
            pct(v["worse"]),
            f"{v['seconds']:.1f}",
        ]
        for n, v in tabs.items()
    ],
)
write(
    "menus",
    ["Menu", "A ft", "Pct", "B ft", "Pct", "D ft", "Pct"],
    [
        [k]
        + [
            z
            for n in ["original", "transfer", "D"]
            for z in pair(tabs[n]["metrics"][k])
        ]
        for k in tabs["original"]["metrics"]
    ],
)
write(
    "past",
    "Estimate RMSE Whole ADE FDE Hit".split(),
    [
        [k, *pair(v), num(v[1]), num(v[2]), pct(v[3])]
        for k, v in a["metrics"].items()
        if k.startswith("past") or k in ["directC", "signature", "scrambled", "BCDEF"]
    ],
)
write(
    "joint",
    ["Slots", "Gap", "History", "Feet", "Pct", "IDF1", "Close", "Switch", "NLL"],
    [
        [
            *k.split("-"),
            *pair(v["metrics"]),
            pct(v["id"][1]),
            str(v["close"]),
            str(v["id"][2]),
            num(v["nll"]),
        ]
        for k, v in a["joint"].items()
    ],
)
write(
    "delta",
    ["Control", "Low ft", "High ft", "Low pp", "High pp"],
    [
        [k, num(v[0][0]), num(v[1][0]), pct(v[0][1]), pct(v[1][1])]
        for k, v in a["paired"].items()
    ],
)
labels = ["Initiate", "Receive", "Screen", "Cut", "Fake"]
write(
    "actions",
    ["Role"] + labels,
    [[k] + list(map(str, row)) for k, row in zip(labels, a["confusion"])],
)
files = [
    *(s.parent / "sprint15").glob("*.py"),
    *s.glob("*.py"),
    *s.glob("*.sh"),
    *s.glob("locked/*.py"),
    s / "plan.md",
    s / "protocol.md",
    *(s.parent / "sprint14").glob("*.py"),
    s / "requirements.lock",
    *ev.glob("*.json"),
    base / "evidence45.py",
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
    "# Study 045\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text() for p in files if p.suffix in [".md", ".json"]
    )
)
