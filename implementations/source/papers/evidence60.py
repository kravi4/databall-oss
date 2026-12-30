"""Generate study 060 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint31"
ev = s / "evidence"
d = base / "060-transfer-r"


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


f = load("factor")
for key in ["cells", "effects"]:
    write(
        key,
        ["CDI", "Whole", "Named", "RMSE", "Drift", "Tail", "Over 20"],
        [[k, *map(fmt, v)] for k, v in f[key].items()],
    )
z = load("results")
for name, keys in dict(
    primary="Q C D E F CD CDE CDEF", remove="Q DEF CEF CDF CDE CDEF"
).items():
    rows = []
    for tag in keys.split():
        r = z[tag]
        rows.append(
            [
                tag,
                *[fmt(r[k]) for k in ("whole", "drift", "tail", "named", "rmse")],
                str(r["switches"]),
                f'{r["repair"]}/{r["damage"]}',
            ]
        )
    write(
        name,
        ["Arm", "Whole", "Drift", "Tail", "Named", "RMSE", "Switch", "Fix/loss"],
        rows,
    )
write(
    "strata",
    ["Subset", "Count", "Q", "CD", "CDE", "CDEF"],
    [
        [k, str(n), *[fmt(z[t]["groups"][k]) for t in ["Q", "CD", "CDE", "CDEF"]]]
        for k, n in load("audit")["groups"].items()
        if n
    ],
)
r = z["CDEF"]
write(
    "intervals",
    ["Endpoint", "Marginal", "Adjusted", "Adjusted change"],
    [
        [
            k,
            *[
                f"{r[x][0][j]:.2f} to {r[x][1][j]:.2f}"
                for x in ("ci", "adjusted", "adjusted_delta")
            ],
        ]
        for j, k in enumerate(["Whole", "Drift", "Tail"])
    ],
)
write(
    "geometry",
    ["Camera", "P95 ft", "Run P95", "Delay P95", "Censored"],
    [
        [
            k,
            fmt(v["p95"]),
            fmt(v["duration"][1]),
            fmt(v["delay"][1]),
            str(v["censored"]),
        ]
        for k, v in load("camera").items()
    ],
)
files = [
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
    base / "evidence60.py",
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
    "# Study 060\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text()
        for p in files
        if p.suffix in [".md", ".json"] and p.name != "seal.json"
    )
)
