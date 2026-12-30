"""Generate study 057 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint28"
ev = s / "evidence"
d = base / "057-oracles"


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
a = z["rate25"]["arms"]
b = z["frontOnly"]["arms"]


def f(x):
    return f"{x:.2f}"


def bounds(c):
    return "[" + f(c[2]) + ", " + f(c[3]) + "]"


letters = "ABCDEFG"
write(
    "primary",
    ["Source", "Whole", "Named", "RMSE", "Gain", "Adjusted interval", "Fixed", "Lost"],
    [
        [
            k,
            f(100 * q["whole"]),
            f(100 * q["named"]),
            f(q["rmse"]),
            f(q["delta"]),
            bounds(q["ci"]),
            str(q["fix"]),
            str(q["hurt"]),
        ]
        for k in ["base", *letters, "ABCDEFG"]
        for q in [a[k]]
    ],
)
write(
    "effects",
    [
        "Source",
        "Hybrid",
        "Fixed",
        "Lost",
        "Integrated share",
        "Hybrid share",
        "Drop cost",
    ],
    [
        [
            k,
            f(100 * b[k]["whole"]),
            str(b[k]["fix"]),
            str(b[k]["hurt"]),
            f(z["rate25"]["shapley"][i]),
            f(z["frontOnly"]["shapley"][i]),
            f(a[letters]["delta"] - a[letters.replace(k, "")]["delta"]),
        ]
        for i, k in enumerate(letters)
    ],
)
write(
    "steps",
    ["Sources", "Whole", "P95", "Tail", "Rotation", "Hybrid whole", "Hybrid tail"],
    [
        [
            k,
            f(100 * a[k]["whole"]),
            f(a[k]["p95"]),
            f(a[k]["tail"]),
            f(100 * a[k]["rotation"]),
            f(100 * b[k]["whole"]),
            f(b[k]["tail"]),
        ]
        for k in ["base"] + [letters[:i] for i in range(1, 8)]
    ],
)
write(
    "gaps",
    ["Seconds", "Returns", "Points", "Before", "After", "Hit change"],
    [
        [
            name,
            str(q["events"]),
            str(q["points"]),
            *[f(x) for x in (q["rmse"] or [0, 0])],
            str(q["hits"][1] - q["hits"][0]),
        ]
        for name, q in zip(
            ["up to 0.2", "0.2 to 0.5", "0.5 to 1", "over 1"], load("failure")["gaps"]
        )
    ],
)
write(
    "selection",
    ["Scope", "Successes", "Whole", "Named", "RMSE", "Tail"],
    [
        [
            k,
            str(q["n"]),
            f(q["whole"] * 100),
            f(q["named"] * 100),
            f(q["rmse"]),
            f(q["tail"]),
        ]
        for k, q in z["selection"].items()
    ],
)
files = [
    ev / "clips.csv",
    s / "reproduce.sh",
    s / "READINESS.md",
    base.parent / "tracking/v27/manifests/acquisition.csv",
    *[
        s.parent / "sprint27" / (k + ".py")
        for k in ["sim", "percept", "run", "recover"]
    ],
    *sorted(s.glob("*.py")),
    s / "plan.md",
    s / "requirements.lock",
    *sorted(ev.glob("*.json")),
    *sorted(ev.glob("*.sha256")),
    base / "evidence57.py",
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
    "# Study 057\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text()
        for p in files
        if p.suffix in [".md", ".json"] and p.name != "seal.json"
    )
)
