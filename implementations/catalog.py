"""Rebuild the paper-to-code index and check source integrity without importing jobs."""

from pathlib import Path
import hashlib
import json
import argparse

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "source"
PLAYER = {
    5: (1, "model benchmark"),
    6: (2, "tactics destinations"),
    7: (3, "opportunity routing"),
    8: (4, "states trial rotation risk combined"),
    9: (10, "joint calibration simulate integrate"),
    10: (15, "defense rotation economics integrate"),
    11: (21, "spatial coaching market integrate"),
    12: (25, "measurement dynamics monitor integrate"),
    13: (30, "strength features transfer live"),
}
TRACK = [9, 14, 19, 20, 29, 34, 35, 36, 37]
BI = [61, 63, 64, 65, 68, 69]
WORLD = [*range(39, 61), 62, 66, 67, 70]
MODULES = """sim score
model eval11
learn assignment
model13 evaluate
identity score14
infer15 bench15
joint16 bench16
forecast17 bench17
filter18 bench18
model19 bench19
joint20 bench20
identity21 bench21
fit22 scoring22
infer23 bench23
recover24 metrics24
model25 bench25
track score
recover run
factor score
model score
reconstruct score
arena metrics
identity results32
recover33 score33
joint34 score34
harness stress""".splitlines()


def mapping(i):
    if i in TRACK:
        v = 19 + TRACK.index(i)
        return f"tracking/v{v}", f"run{v} evaluate", str(v), "Tracking"
    if i in BI:
        k = BI.index(i)
        return (
            f"basketball_intelligence/bi{17 + k}",
            [
                "study analyze",
                "shots pairs",
                "shooting chain",
                "analysis search",
                "fit rank",
                "collective transfer",
            ][k],
            str(i),
            "Teammates",
        )
    if i in WORLD:
        k = WORLD.index(i)
        return f"foundation/sprint{k + 10}", MODULES[k], str(i), "Simulation"
    if i == 38:
        return "warehouse/history_ab", "models bench", "_history", "History"
    for v, (first, files) in PLAYER.items():
        names = files.split()
        if first <= i < first + (1 if v < 8 else len(names)):
            methods = files if v < 8 else names[i - first] + " bench"
            if i in (31, 32):
                methods = "features bench transfer"
            if i == 28:
                methods = "market integrate bench"
            return f"veteran/skills_v{v}", methods, "" if v < 8 else str(v), "Player"
    raise ValueError(i)


def fingerprint(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def build():
    studies = json.loads((ROOT.parent / "research/studies.json").read_text())
    recorded = json.loads((ROOT / "recorded.json").read_text())
    rows = []
    md = [
        "# Find the implementation behind a paper",
        "",
        "[Replay 70 evaluations](replay.md) · [CSV recipes](recipes.md) · [Quickstart](README.md) · [Own-data guide](inputs.md) · [Machine-readable map](studies.json) · [Research library](../research/README.md)",
        "",
        "Open the paper number for the manuscript, the directory for the complete published module set and the filenames for key algorithms. Exhibit scripts transform intermediate results into manuscript materials. They can require external inputs and directory scaffolding.",
        "",
        "The final column counts source references checked against that paper’s original evidence ledger. Shared files are counted for each reference. A dash means the mapping follows the release and exhibit code. No paper is marked independently replicated by this check.",
        "",
        "| Study | Source directory | Start reading | Exhibits | Hash matches |",
        "|---|---|---|---|---:|",
    ]
    for i in range(1, 71):
        sid = f"{i:03}"
        s = studies[i - 1]
        if s["id"] != sid:
            raise ValueError(sid)
        d, names, code, group = mapping(i)
        files = [f"{d}/{n}.py" for n in names.split()]
        exhibit = f"papers/evidence{code}.py"
        links = []
        for p in files + [exhibit]:
            if not (SRC / p).is_file():
                raise ValueError(p)
            links.append(f"[{Path(p).stem}](source/{p})")
        refs = recorded.get(sid, {})
        for k, h in refs.items():
            if fingerprint(SRC / k) != h:
                raise ValueError((sid, k))
        if i >= 39 and not refs:
            raise ValueError(sid)
        rows.append(
            dict(
                id=sid,
                title=s["title"],
                area=group,
                directory=d,
                algorithms=files,
                exhibits=exhibit,
                matched_references=len(refs),
            )
        )
        md.append(
            f"| [{sid}](../research/studies/{sid}/main.pdf) {s['title'].replace('|', '∣')} | [{d}](source/{d}/) | {' · '.join(links[:-1])} | {links[-1]} | {len(refs) or '—'} |"
        )
    print(
        len(rows),
        "studies,",
        sum(len(x) for x in recorded.values()),
        "matched source references",
    )
    return {
        "INDEX.md": "\n".join(md) + "\n",
        "studies.json": json.dumps(rows, indent=2, ensure_ascii=False) + "\n",
    }


def inventory():
    lines = []
    for p in sorted(SRC.rglob("*")):
        if not p.is_file() or "__pycache__" in p.parts:
            continue
        if p.is_symlink() or p.suffix not in {".py", ".sql", ".json"}:
            raise ValueError(p)
        if p.suffix == ".py":
            compile(p.read_text(), str(p), "exec")
        if p.suffix == ".json":
            json.loads(p.read_text())
        lines.append(f"{fingerprint(p)}  {p.relative_to(ROOT)}\n")
    print(len(lines), "source files")
    return "".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for filename, data in {**build(), "SHA256SUMS": inventory()}.items():
        path = ROOT / filename
        if args.write:
            path.write_text(data)
        if path.read_text() != data:
            raise SystemExit(f"Check {filename}")
