"""Generate study 059 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint30"
ev = s / "evidence"
d = base / "059-global"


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
for name, keys in dict(
    primary="PABCDE PABCDEF ABCDE oracleBC oraclehybridBC oracleABCDEFG",
    changes="plain A B C D E AB ABC ABCD ABCDE",
    remove="BCDE ACDE ABDE ABCE ABCD ABCDE",
    lag="L0 L200 L500 L1000 L2000 ABCDE",
).items():
    rows = []
    for tag in keys.split():
        r = z[tag]
        rows.append(
            [
                tag,
                *[f"{r[k]:.2f}" for k in ("whole", "named", "rmse", "tail")],
                str(r["switches"]),
                f'{r["repair"]}/{r["damage"]}',
            ]
        )
    write(name, ["Arm", "Whole", "Named", "RMSE", "Tail", "Switches", "Fix/loss"], rows)
write(
    "groups",
    ["Subset", "N", "P five", "P six", "Q offline", "Q causal"],
    [
        [
            k,
            str(n),
            *[f'{z[t]["groups"][k]:.2f}' for t in ("PABCDE", "PABCDEF", "ABCDE", "L0")],
        ]
        for k, n in load("audit")["groups"].items()
        if n
    ],
)
r = z["ABCDE"]
write(
    "intervals",
    ["Metric", "Marginal", "Joint", "Paired delta"],
    [
        [
            k,
            *[
                f"{r[x][0][j]:.3f} to {r[x][1][j]:.3f}"
                for x in ("ci", "simultaneous", "delta_ci")
            ],
        ]
        for j, k in enumerate(["Whole", "Named", "RMSE"])
    ],
)
files = [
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
    base / "evidence59.py",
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
    "# Study 059\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text()
        for p in files
        if p.suffix in [".md", ".json"] and p.name != "seal.json"
    )
)
