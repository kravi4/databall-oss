"""Build Study 039 tables from frozen synthetic results."""

import json, hashlib
from pathlib import Path

base = Path(__file__).resolve().parent
d = base / "039-synthetic"
s = base.parent / "foundation/sprint10"
ev = s / "evidence"
tables = []
for mode, a in zip(
    ["Reconstruction", "Forecast"],
    json.loads((ev / "results.json").read_text())["test"],
):
    tables.append(
        r"\textbf{"
        + mode
        + r"}\par\smallskip {\small\begin{tabular}{lrrrrrrr}\toprule Method & RMSE & ADE & FDE & Hit & Whole & Track & Viol.\\\midrule"
    )
    for k, r in a["metrics"].items():
        values = [
            r[j]
            for j in ["rmse", "ade", "fde", "hit", "continuity", "track", "violation"]
        ]
        tables.append(
            k
            + " & "
            + " & ".join(
                f"{v:.3f}" if j < 3 else f"{100*v:.1f}" for j, v in enumerate(values)
            )
            + r"\\"
        )
    tables.append(r"\bottomrule\end{tabular}}\par\medskip")
(d / "results.tex").write_text("\n".join(tables))
(d / "materials/experimental_log.md").write_text(
    "# Synthetic point reconstruction\n\n"
    + (ev / "score.log").read_text()
    + "\n\n"
    + (ev / "train.log").read_text().replace(str(s), "foundation/sprint10")
)
files = [
    *s.glob("*.py"),
    s / "plan.md",
    s / "requirements.lock",
    *ev.glob("*.json"),
    base / "evidence39.py",
]
(d / "evidence.json").write_text(
    json.dumps(
        {
            str(p.relative_to(base.parent)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(files)
        },
        indent=2,
    )
)
