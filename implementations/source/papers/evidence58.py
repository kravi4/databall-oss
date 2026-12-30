"""Generate study 058 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint29"
ev = s / "evidence"
d = base / "058-calibration"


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


z = load("results")
c = load("camera")["camera"]


def f(x):
    return f"{x:.2f}"


for name, keys in [
    ("primary", "live integrated hybrid ABCDEF BC hybridBC ABCDEFG"),
    ("changes", "A B C D E F AB ABC ABCD ABCDE ABCDEF"),
    ("remove", "BCDEF ACDEF ABDEF ABCEF ABCDF ABCDE ABCDEF"),
]:
    write(
        name,
        ["Arm", "Whole", "Named", "Feet", "Gain", "Fixed", "Lost", "Tail", "Switches"],
        [
            [k]
            + [f(x[t]) for t in ["whole", "named", "rmse", "gain"]]
            + [str(int(x[t])) for t in ["repair", "damage"]]
            + [f(x["tail"]), str(x["switches"])]
            for k in keys.split()
            for x in [z[k]]
        ],
    )
write(
    "camera",
    ["Arm", "Median", "P95", "Bad pct", "Foot", "Count", "Late", "Censored"],
    [
        [
            k,
            f(q["p50"]),
            f(q["p95"]),
            f(100 * q["catastrophic"]),
            f(q["foot_rmse"]),
            str(q["accepted"]),
            str(q["late"]),
            str(q["censored"]),
        ]
        for k, q in c.items()
    ],
)
write(
    "intervals",
    ["Outcome", "Estimate", "95 pct", "Adjusted", "Paired difference"],
    [
        [n, f(z["ABCDEF"][k])]
        + [
            "[" + f(z["ABCDEF"][a][0][j]) + ", " + f(z["ABCDEF"][a][1][j]) + "]"
            for a in ("ci", "simultaneous", "delta_ci")
        ]
        for j, (n, k) in enumerate(
            [("Whole", "whole"), ("Named", "named"), ("RMSE", "rmse")]
        )
    ],
)
files = [
    s / "reproduce.sh",
    *[
        s.parent / "sprint27" / (k + ".py")
        for k in ["sim", "percept", "run", "recover"]
    ],
    *sorted(s.glob("*.py")),
    s / "plan.md",
    s / "requirements.lock",
    *sorted(ev.glob("*.json")),
    *sorted(ev.glob("*.sha256")),
    base / "evidence58.py",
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
    "# Study 058\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text()
        for p in files
        if p.suffix in [".md", ".json"] and p.name != "seal.json"
    )
)
