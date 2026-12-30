"""Generate study 062 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint32"
ev = s / "evidence"
d = base / "062-identity-s"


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


def fmt(v):
    return f"{v:.2f}"


z = load("results")
for name, keys in dict(
    primary="R B C D E F BC BCD BCDE BCDEF",
    remove="R CDEF BDEF BCEF BCDF BCDE BCDEF",
    oracles="R BCDEF OracleID OracleBoth OracleAll",
).items():
    rows = []
    for tag in keys.split():
        r = z[tag]
        rows.append(
            [
                tag,
                *[fmt(r[k]) for k in ("whole", "named", "rmse", "drift", "tail")],
                str(r["switches"]),
                f'{r["repair"]}/{r["damage"]}',
            ]
        )
    write(
        name,
        ["Arm", "Whole", "Named", "RMSE", "Drift", "Tail", "Switch", "Fix/loss"],
        rows,
    )
a = load("audit")
write(
    "strata",
    ["Subset", "Count", "R", "BCD", "BCDF", "BCDEF"],
    [
        [k, str(n), *[fmt(z[t]["groups"][k]) for t in ["R", "BCD", "BCDF", "BCDEF"]]]
        for k, n in a["groups"].items()
        if n
    ],
)
r = z["BCDEF"]
write(
    "intervals",
    ["Endpoint", "Marginal", "Adjusted", "Adjusted change"],
    [
        [
            k,
            *[
                f"{r[x][0][j]:.3f} to {r[x][1][j]:.3f}"
                for x in ("ci", "adjusted", "adjusted_delta")
            ],
        ]
        for j, k in [(0, "Whole"), (3, "Named"), (4, "RMSE")]
    ],
)
write(
    "digits",
    ["Method", "Crop group", "N", "Top 1", "Top 2", "Entropy", "Brier"],
    [
        [
            ["Old", "MLP", "Pooled"][j // 3],
            ["All", "Clear", "Difficult"][j % 3],
            str(int(v[0])),
            fmt(v[1] * 100),
            fmt(v[2] * 100),
            f"{v[3]:.3f}",
            f"{v[4]:.3f}",
        ]
        for j, v in enumerate(a["crops"])
    ],
)
files = [
    *[
        s.parent / "sprint31" / (k + ".py")
        for k in ["common", "arena", "anchor", "bundle", "paths", "lines"]
    ],
    *sorted(ev.glob("*.npz")),
    s / "finish.sh",
    *[
        s.parent / "sprint30" / (k + ".py")
        for k in ["reconstruct", "geometry", "stimulus", "bounds", "prior", "trial"]
    ],
    ev / "line.npy",
    ev / "revision",
    s / "launch.sh",
    *[s.parent / "sprint29" / (k + ".py") for k in ["model", "panel", "visual"]],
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
    base / "evidence62.py",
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
    "# Study 062\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text()
        for p in files
        if p.suffix in [".md", ".json"] and p.name != "seal.json"
    )
)
