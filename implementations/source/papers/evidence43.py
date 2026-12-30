"""Generate study 043 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint14"
ev = s / "evidence"
d = base / "043-identity"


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


for k, name in [
    ("original0", "original"),
    ("transfer0", "transfer"),
    ("follow", "follow"),
]:
    a = load(k)
    rows = []
    for arm, v in a.items():
        if not isinstance(v, list):
            continue
        rows.append(
            [arm]
            + [
                f"{u:.3f}" if i < 3 else f"{100*u:.2f}" if i < 6 else f"{u/5:.2f}"
                for i, u in enumerate(v)
            ]
        )
    write(name, "System RMSE ADE FDE Hit Whole Viol. First".split(), rows)
rows = []
cal = []
for key, label in zip(
    [
        "original0",
        "original1",
        "original2",
        "hard0",
        "transfer0",
        "transfer1",
        "transfer2",
        "zone0",
    ],
    [
        "Original",
        "Moderate",
        "Severe",
        "Broken plays",
        "Independent",
        "Moderate B",
        "Severe B",
        "Zone",
    ],
):
    a = load(key)
    m = a["diag"]
    vals = [a["final"], a["zeroShot"], a["ABCDEF"], load("portable")[key][0]]
    rows.append([label] + [f"{v[0]:.2f}/{100*v[4]:.1f}" for v in vals])
    cal.append(
        [label, str(m["count"])]
        + [f"{m[k]:.3f}" for k in ("energy", "diversity", "coverage", "width")]
    )
write("panels", ["Panel", "S13", "Source", "Routed", "Extended"], rows)
write("cal", ["Panel", "Episodes", "Energy", "Spread", "Cover", "Width"], cal)
for k in ["original", "transfer"]:
    a = load("joint" + k)
    rows = []
    for arm, v in a.items():
        if arm.startswith("prob"):
            continue
        m, (p, f, c) = v
        rows.append(
            [arm, f"{m[0]:.2f}", f"{p:.2f}", f"{f:.3f}", str(c), f"{m[4]*100:.2f}"]
        )
    write(k + "joint", ["Mode", "RMSE", "Set", "IDF1", "Switches", "Whole"], rows)
files = [
    *s.glob("*.py"),
    *s.glob("*.sh"),
    *s.glob("locked/*.py"),
    s / "plan.md",
    s / "protocol.md",
    s / "follow.md",
    s / "requirements.lock",
    *ev.glob("*.json"),
    base / "evidence43.py",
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
    "# Study 043\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text() for p in files if p.suffix in [".md", ".json"]
    )
)
