"""Build synthetic study 041 from saved aggregate evidence."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
d = base / "041-dynamic"
s = base.parent / "foundation/sprint12"
ev = s / "evidence"
r = json.loads((ev / "results.json").read_text())
names = dict(
    ten="Sprint 10",
    eleven="Sprint 11",
    priorD="Prior D",
    reTen="Refit 10",
    reEleven="Refit 11",
    reD="Refit D",
    new="All seven",
)
rows = [
    r"{\small\begin{tabular}{lrrrrrrr}\toprule Model & RMSE & ADE & FDE & Hit & Whole & Viol. & First\\\midrule"
]
for k, v in r["zero"].items():
    if not isinstance(v, list) or len(v) != 7:
        continue
    rows.append(
        names.get(k, k)
        + " & "
        + " & ".join(
            f"{a:.3f}" if j < 3 else f"{a*100:.2f}" if j < 6 else f"{a/5:.2f}"
            for j, a in enumerate(v)
        )
        + r"\\"
    )
rows.append(r"\bottomrule\end{tabular}}")
(d / "table.tex").write_text("\n".join(rows))
(d / "materials/experimental_log.md").write_text(
    "# Study 041\n\n"
    + (s / "plan.md").read_text()
    + "\n"
    + (ev / "results.json").read_text()
    + "\n"
    + (ev / "follow.json").read_text()
)
files = [
    *s.glob("*.py"),
    s / "plan.md",
    s / "supplement.md",
    s / "requirements.lock",
    *ev.glob("*.json"),
    ev / "fits.jsonl",
    base / "evidence41.py",
    s.parent / "sprint10/pilot.py",
    s.parent / "sprint10/sim.py",
    *[
        s.parent / "sprint11" / f
        for f in ("eval11.py", "model.py", "inputs.py", "refit.py")
    ],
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
