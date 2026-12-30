"""Generate study 055 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint26"
ev = s / "evidence"
d = base / "055-reacquisition"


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


a = load("results")["arms"]
for name, keys in [
    ("primary", "XXV rate2 rate5 rate10 rate25"),
    (
        "ablation",
        "jersey raw noflow linear camera independent alternate rate25 live lag shuffle",
    ),
    ("policy", "uniform17 random17 random27 random41 deadline17 learned17"),
]:
    write(
        name,
        ["Arm", "Whole", "Named", "Feet", "Rotation", "IDF1", "CPU s"],
        [
            [k]
            + [f"{x*(1 if j==2 else 100):.2f}" for j, x in enumerate(a[k]["metrics"])]
            + [f"{a[k]['cost']:.1f}"]
            for k in keys.split()
        ],
    )
j = load("results")
write(
    "gaps",
    ["FPS", "Recall", "Error", "Seen/s", "P95 gap", "Switches", "Return"],
    [
        [
            k[4:],
            f"{v['recall']*100:.2f}",
            f"{v['error']:.2f}",
            f"{q['freq']:.2f}",
            f"{q['gaps'][1]:.2f}",
            str(q["switches"]),
            f"{q['latency']:.2f}",
        ]
        for k, v in j["pixel"].items()
        for q in [j["diag"][k]]
    ],
)
files = [
    *sorted(s.glob("*.py")),
    s / "plan.md",
    s / "requirements.lock",
    *sorted(ev.glob("*.json")),
    *sorted(ev.glob("*.sha256")),
    base / "evidence55.py",
    base.parent / "tracking/v27/geometry21.py",
    s.parent / "sprint25/model25.py",
    s.parent / "sprint25/vision25.py",
    s.parent / "sprint24/metrics24.py",
    s.parent / "sprint24/recover24.py",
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
    "# Study 055\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text()
        for p in files
        if p.suffix in [".md", ".json"] and p.name != "seal.json"
    )
)
