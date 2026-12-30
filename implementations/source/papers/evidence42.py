from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint13"
ev = s / "evidence"
d = base / "042-temporal"
names = dict(
    integrated="Sprint 12",
    temporal="Temporal",
    refit12="Refit 12",
    refitT="Refit T",
    ABCDEF="All six",
)


def table(src, out):
    r = json.loads((ev / (src + ".json")).read_text())
    rows = [
        r"{\small\begin{tabular}{lrrrrrrr}\toprule Model & RMSE & ADE & FDE & Hit & Whole & Viol. & First\\\midrule"
    ]
    for k, v in r.items():
        if len(v) != 7:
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
    (d / (out + ".tex")).write_text("\n".join(rows))


for a, b in zip(
    ["panel3", "panel4", "stress", "more", "ensemble"],
    ["primary", "adverse", "stress", "more", "ensemble"],
):
    table(a, b)
files = [
    *s.glob("*.py"),
    *s.glob("*.sh"),
    s / "plan.md",
    s / "decision.md",
    s / "supplement.md",
    s / "ensemble.md",
    s / "requirements.lock",
    *ev.glob("*.json"),
    base / "evidence42.py",
    s.parent / "sprint10/pilot.py",
    s.parent / "sprint10/sim.py",
    *[s.parent / "sprint11" / f for f in ("eval11.py", "model.py", "inputs.py")],
    *(s.parent / "sprint12").glob("*.py"),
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
    "# Study 042\n\n"
    + "\n".join(
        p.read_text()
        for p in files
        if p.suffix in [".md", ".json"] and p.name != "refit.json"
    )
)
