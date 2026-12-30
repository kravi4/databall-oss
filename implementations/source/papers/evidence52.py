"""Generate study 052 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint23"
ev = s / "evidence"
d = base / "052-generative"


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


def panel(name, keys):
    rows = []
    for key in keys.split():
        r = a[key]
        rows.append(
            [
                {
                    "119": "XIX",
                    "121": "XXI",
                    "1full": "XXII",
                    "221": "XXI pair",
                    "2full": "XXII pair",
                }.get(key, key),
                f"{r['rmse']:.3f}",
                *[f"{100*r[k]:.2f}" for k in ["named", "strict", "rotation"]],
                f"{100*r['idf']:.2f}" if "idf" in r else "--",
                f"{r['first']/5:.2f}",
                f"{100*r['speed']:.2f}",
            ]
        )
    write(
        name, ["Arm", "Feet", "Named", "Whole", "Rotate", "IDF1", "Time", "Fast"], rows
    )


panel("primary", "s19 s21 s22 s23 21game 22game full")
panel(
    "memory",
    "21cold 22cold 23cold 21pre 22pre 23pre three full swap shuffled reset lag0 lag5",
)
panel("choices", "fixed unconditional BC BCD D E F noB noC noD noE noF full")
write(
    "generators",
    ["Arm", "Named", "Whole", "Best", "All", "Gap", "Spread", "Energy"],
    [
        [k] + [f"{v*(100 if j<5 else 1):.2f}" for j, v in enumerate(row)]
        for k, row in a["samples"].items()
    ],
)
files = [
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
    base / "evidence52.py",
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
    "# Study 052\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text() for p in files if p.suffix in [".md", ".json"]
    )
)
