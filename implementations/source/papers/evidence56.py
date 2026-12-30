"""Generate study 056 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint27"
ev = s / "evidence"
d = base / "056-initialization"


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
    ("primary", "XXVI XXVIoracle rate2 rate5 rate10 rate25 oracle"),
    (
        "ablation",
        "jersey identityOnly frontOnly noTemporalCamera noRepair noFlow noAppearance linear rate25",
    ),
    ("timing", "single preceding rate25 live lag"),
]:
    write(
        name,
        ["Arm", "Whole", "Named", "Feet", "Rotation", "IDF1", "Stress"],
        [
            [k]
            + [f"{x*(1 if j==2 else 100):.2f}" for j, x in enumerate(a[k]["metrics"])]
            + [f"{a[k]['stress']*100:.2f}"]
            for k in keys.split()
        ],
    )
j = load("results")
write(
    "start",
    ["Start", "Seen", "Hit", "Feet", "Ball", "Offset", "Ambig.", "Brier"],
    [
        [k]
        + [
            f"{v[x]*factor:.3f}"
            for x, factor in zip(
                ["seen", "hit", "rmse", "ball", "latency", "ambiguous", "brier"],
                [100, 100, 1, 1, 1, 100, 1],
            )
        ]
        for k, v in j["initial"].items()
    ],
)
write(
    "compute",
    ["Arm", "CPU s", "P95 feet", "Coverage", "Width", "Gained", "Lost"],
    [
        [
            k,
            f"{v['cost']:.2f}",
            f"{v['tail']:.2f}",
            f"{100*v['coverage']:.2f}",
            f"{v['width']:.2f}",
            str(v["repair"]),
            str(v["damage"]),
        ]
        for k, v in a.items()
        if k.startswith("rate")
    ],
)
files = [
    *sorted(s.glob("*.py")),
    s / "plan.md",
    s / "requirements.lock",
    *sorted(ev.glob("*.json")),
    *sorted(ev.glob("*.sha256")),
    base / "evidence56.py",
    base.parent / "tracking/v27/geometry21.py",
    s.parent / "sprint25/model25.py",
    s.parent / "sprint25/vision25.py",
    base.parent / "tracking/v27/features21.py",
    *[
        s.parent / "sprint26" / (f + ".py")
        for f in ["sim26", "bench", "pixels", "track", "learn"]
    ],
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
    "# Study 056\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text()
        for p in files
        if p.suffix in [".md", ".json"] and p.name != "seal.json"
    )
)
