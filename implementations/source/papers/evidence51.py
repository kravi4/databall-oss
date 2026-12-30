"""Generate study 051 exhibits from the local aggregate results."""

from pathlib import Path
import json, hashlib

base = Path(__file__).resolve().parent
s = base.parent / "foundation/sprint22"
ev = s / "evidence"
d = base / "051-branching"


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


a=load("results")
def panel(name,keys):
 rows=[]
 for key in keys.split():
  r=a[key]
  rows.append([{'119':'XIX','121':'XXI','1full':'XXII','221':'XXI pair','2full':'XXII pair'}.get(key,key[1:]),f"{r['rmse']:.3f}",*[f"{100*r[k]:.2f}" for k in ['named','strict','rotation']], f"{100*r['idf']:.2f}" if 'idf' in r else '--',f"{r['first']/5:.2f}",f"{100*r['speed']:.2f}"])
 write(name,['Arm','Feet','Named','Whole','Rotate','IDF1','Time','Fast'],rows)
panel('primary','119 121 1full 221 2full')
panel('memory','221cold 2cold 2prior3 2prior 2wrong 2swap 2full 2game3 2game 221game 2corrupt 2return')
panel('choices','2hold 2simpleMean 2BMean 2CMean 2DMean 2EMean 2simple 2B 2BC 2causal 2lag 2static 2local 2mean 2mse 2threshold 2peak 2full')
files = [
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
    base / "evidence51.py",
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
    "# Study 051\n\n"
    + "\n".join(
        p.name + "\n" + p.read_text() for p in files if p.suffix in [".md", ".json"]
    )
)
