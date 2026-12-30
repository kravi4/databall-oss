"""Rebuild study 040 from local synthetic summaries."""

from pathlib import Path
import hashlib, json

p = Path(__file__).resolve().parent
s = p.parent / "foundation/sprint11"
ev = s / "evidence"
d = p / "040-relational"
r = json.loads((ev / "summary.json").read_text())
rows = []
for key, caption in [("0", "Single invisible player"), ("future", "Ten-step forecast")]:
    rows.append(
        r"\textbf{"
        + caption
        + r"}\par {\small\begin{tabular}{lrrrrrr}\toprule Arm & RMSE & ADE & FDE & Hit & Whole & Viol.\\\midrule"
    )
    for k, v in r[key].items():
        if "@" in k or k in ["paired", "perseed"]:
            continue
        rows.append(
            k
            + " & "
            + " & ".join(
                f"{x:.3f}" if j < 3 else f"{x*100:.2f}" for j, x in enumerate(v)
            )
            + r"\\"
        )
    rows.append(r"\bottomrule\end{tabular}}\par\medskip")
(d / "results.tex").write_text("\n".join(rows))
(d / "materials/experimental_log.md").write_text(
    "# Study 040\n\n"
    + (ev / "summary.json").read_text()
    + "\n\n"
    + (ev / "challenge.json").read_text()
)
files = [
    *s.glob("*.py"),
    s / "plan.md",
    s / "requirements.lock",
    *ev.glob("*.json"),
    ev / "history.jsonl",
    p / "evidence40.py",
    p.parent / "foundation/sprint10/pilot.py",
]
(d / "evidence.json").write_text(
    json.dumps(
        {
            str(f.relative_to(p.parent)): hashlib.sha256(f.read_bytes()).hexdigest()
            for f in sorted(files)
        },
        indent=2,
    )
)
