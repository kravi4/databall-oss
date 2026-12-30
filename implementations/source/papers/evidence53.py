"""Generate study 053 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint24"
ev = s / "evidence"
d = base / "053-observability"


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


a = load("results")
b = load("analysis")


def panel(name, keys, which="hidden"):
    write(
        name,
        ["Arm", "Whole", "Named", "Feet", "Rotation", "IDF1", "Common"],
        [
            [k]
            + [f"{v*(1 if j==2 else 100):.2f}" for j, v in enumerate(a[k][which])]
            + [f"{a[k]['common'][0]*100:.2f}"]
            for k in keys
        ],
    )


panel("curve", ["u" + str(i) for i in range(1, 17)])
panel("frozen", ["XXI", "XXII", "XXIII"], "odd")
panel(
    "oracle",
    "XXIII static dynamic estimated links class time actor timed joint shift wrong missing both".split(),
)
panel(
    "timing",
    "initial last u1 live4 lag4 u4 live8 lag8 u8 live16 lag16 u16 camera".split(),
)
write(
    "stress",
    ["Fixes", "Uniform", "Risk", "Event", "Random", "Noise", "Swap", "Repair"],
    [
        [str(m)]
        + [
            f"{100*a[k+str(m)]['common'][0]:.2f}"
            for k in ["u", "risk", "event", "random", "noise", "swap", "repair"]
        ]
        for m in [2, 4, 6, 7, 8, 10, 12, 16]
    ],
)
files = [
    *(s.parent / "sprint23").glob("*.py"),
    *(s.parent / "sprint22").glob("*.py"),
    *(s.parent / "sprint21").glob("*.py"),
    *(s.parent / "sprint20").glob("*.py"),
    *(s.parent / "sprint19").glob("*.py"),
    base.parent / "world_model/transforms.py",
    *(s.parent / "sprint18").glob("*.py"),
    *(s.parent / "sprint17").glob("*.py"),
    *(s.parent / "sprint16").glob("*.py"),
    *(s.parent / "sprint15").glob("*.py"),
    *s.glob("*.py"),
    *s.glob("*.sh"),
    *s.glob("locked/*.py"),
    s / "plan.md",
    *(s.parent / "sprint14").glob("*.py"),
    s / "requirements.lock",
    *[p for p in ev.glob("*.json") if p.name != "smoke.json"],
    base / "evidence53.py",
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
    "# Study 053\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text() for p in files if p.suffix in [".md", ".json"]
    )
)
