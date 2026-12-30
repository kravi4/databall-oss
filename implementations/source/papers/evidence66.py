"""Generate study 062 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint33"
ev = s / "evidence"
d = base / "066-selection-t"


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
a = load("audit")
for name, keys in dict(
    primary="BCDEF C F Direct BCEF Rank Selective Interior Boundary Local Ungated Full",
    oracles="Center Causal BCDEF Full OracleID OracleBoth OracleAll",
).items():
    rows = []
    for k in keys.split():
        v = z[k]
        rows.append(
            [
                k,
                *[
                    fmt(v[j]) if v[j] is not None else "--"
                    for j in ("whole", "named", "rmse", "long", "drift", "tail")
                ],
                str(v["switches"]),
            ]
        )
    write(
        name, ["Arm", "Whole", "Named", "RMSE", "Long", "Drift", "Tail", "Switch"], rows
    )
write(
    "strata",
    ["Subset", "N", "BCDEF", "Direct", "Selective", "Full", "Diameter"],
    [
        [
            k,
            str(n),
            *[fmt(z[t]["groups"][k]) for t in ["BCDEF", "Direct", "Selective", "Full"]],
            fmt(a["uncertainty"][k][2]),
        ]
        for k, n in a["groups"].items()
        if n
    ],
)
w = z["Full"]
write(
    "intervals",
    ["Outcome", "Estimate", "Marginal", "Adjusted", "Adjusted change"],
    [
        [
            k,
            fmt(w[k]),
            *[
                f"{w[j][0][i]:.2f} to {w[j][1][i]:.2f}"
                for j in ("ci", "adjusted", "adjusted_delta")
            ],
        ]
        for i, k in enumerate(["whole", "drift", "tail", "named", "rmse", "long"])
    ],
)
u = load("comparisons")
write(
    "repairs",
    ["Comparator", "Fix", "Loss", "Paired change interval", "Extreme"],
    [
        [
            k,
            str(u[k]["gain"]),
            str(u[k]["loss"]),
            f'{u[k]["delta"][0][0]:.2f} to {u[k]["delta"][1][0]:.2f}',
            str(z[k]["extreme"]),
        ]
        for k in "BCDEF Direct Rank Selective Interior Boundary Local Ungated Full".split()
    ],
)
files = [
    *sorted((s.parent / "sprint32").glob("*.py")),
    s.parent / "sprint28/ready.py",
    s.parent / "sprint28/READINESS.md",
    s.parent / "sprint20/CLEARANCE.md",
    s / "develop.sh",
    s / "READINESS.md",
    ev / "clips.csv",
    *sorted((ev / "pilot").glob("*")),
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
    base / "evidence66.py",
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
    "# Study 066\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text()
        for p in files
        if p.suffix in [".md", ".json"] and p.name != "seal.json"
    )
)
