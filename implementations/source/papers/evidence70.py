from pathlib import Path
import hashlib, json

p = Path(__file__).resolve().parent
d = p / "070-ten"
s = p.parent / "foundation/sprint35"
e = s / "evidence"
r = json.loads((e / "stress.json").read_text())
names = ["Sprint33", "BCD", "Full"]
for name, keys in [
    ("primary", "complete whole pair named long rmse ade fde"),
    ("quality", "idf1 drift coverage ball_support ball_rmse cpu"),
]:
    cols = keys.split()
    rows = [
        r"{\footnotesize\begin{tabular}{l"
        + "r" * len(cols)
        + r"}\toprule Model & "
        + " & ".join(k.replace("ball_", "ball ") for k in cols)
        + r"\\\midrule"
    ]
    for label in names:
        z = r[label]
        rows.append(
            label
            + " & "
            + " & ".join(
                (
                    "--"
                    if z[k] is None
                    else str(z[k]) if k == "complete" else f"{z[k]:.2f}"
                )
                for k in cols
            )
            + r"\\"
        )
    rows.append(r"\bottomrule\end{tabular}}")
    (d / (name + ".tex")).write_text("\n".join(rows))
files = [
    Path(__file__),
    e / "revision",
    e / "environment.txt",
    *s.glob("*.py"),
    *s.glob("*.sh"),
    s / "plan.md",
    s / "CLEARANCE.md",
    *e.glob("*.json"),
    *e.glob("*.sha256"),
    e / "tests.log",
    e / "pending.csv",
    e / "synthetic.mp4",
    e / "failure.png",
    s.parent / "sprint34/SHA256SUMS",
]
(d / "evidence.json").write_text(
    json.dumps(
        {
            str(k.relative_to(p.parent)): hashlib.sha256(k.read_bytes()).hexdigest()
            for k in sorted(files)
        },
        indent=2,
    )
)
(d / "materials/experimental_log.md").write_text(
    (s / "plan.md").read_text()
    + (e / "tests.log").read_text()
    + (e / "stress.json").read_text()
)
