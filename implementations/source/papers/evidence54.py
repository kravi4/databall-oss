"""Generate study 054 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint25"
ev = s / "evidence"
d = base / "054-fusion"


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
    (
        "primary",
        "oracle8 noise8 swap8 oracle16 noise16 swap16 camera world sync fullLinear full",
    ),
    (
        "remove",
        "syncRaw rawLinear raw forwardLinear forward fullLinear full syncHybrid noDefense noReference live lag5",
    ),
]:
    write(
        name,
        ["Arm", "Whole", "Named", "Feet", "Rotation", "IDF1"],
        [
            [k]
            + [f"{x*(1 if j==2 else 100):.2f}" for j, x in enumerate(a[k]["metrics"])]
            for k in keys.split()
        ],
    )
write(
    "budget",
    ["Policy", "Whole", "Named", "Feet", "CPU s", "Wins/s", "Wins/frame"],
    [
        [k]
        + [f"{x*(1 if j==2 else 100):.2f}" for j, x in enumerate(v["metrics"][:3])]
        + [f"{v[q]:.4f}" for q in ["cpu", "hitsPerSecond", "hitsPerFrame"]]
        for k, v in a.items()
        if k.startswith(("learned", "random", "uniform"))
    ],
)
write(
    "gaps",
    ["Over (s)", "Through (s)", "Pairs", "Whole", "Rate (pct)"],
    [
        [str(l), str(h), str(n), str(w), f"{100*w/n:.2f}"]
        for l, h, n, w in load("audit")["gaps"]
    ],
)
files = [
    *sorted(s.glob("*.py")),
    s / "plan.md",
    s / "requirements.lock",
    *sorted(ev.glob("*.json")),
    *sorted(ev.glob("*.sha256")),
    base / "evidence54.py",
    base.parent / "tracking/v27/geometry21.py",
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
    "# Study 054\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text()
        for p in files
        if p.suffix in [".md", ".json"] and p.name != "seal.json"
    )
)
