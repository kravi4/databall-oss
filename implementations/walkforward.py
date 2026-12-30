# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "pandas==2.2.3", "scipy==1.17.0"]
# ///
"""Archived V5–V13 walk-forward experiments on prepared feature panels."""

from pathlib import Path
import argparse, ast, hashlib, json, sys
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "source"
sys.path.insert(0, str(SOURCE))
from veteran.validation.score import Scores
from veteran.validation.snapshot import require
from veteran.skills_v2.learner import fit

LOCK = {
    k: v
    for v, k in (s.split("  ") for s in (ROOT / "SHA256SUMS").read_text().splitlines())
}


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def contract(v):
    # Load only numerical definitions. No historical locks, file reads or job calls.
    root = SOURCE / f"veteran/skills_v{v}"

    def read(name):
        p = root / name
        require(digest(p) == LOCK[str(p.relative_to(ROOT))], name)
        return p.read_text()

    env = dict(
        PLAN=json.loads(read("plan.json")), require=require, np=np, pd=pd, fit=fit
    )

    def definitions(file, names):
        nodes = ast.parse(read(file + ".py")).body
        for key in names.split():
            (node,) = [
                a
                for a in nodes
                if getattr(a, "name", None) == key
                or isinstance(a, ast.Assign)
                and ast.unparse(a.targets[0]) == key
            ]
            exec(compile(ast.Module([node], type_ignores=[]), file, "exec"), env)

    if v == 5:
        definitions("model", "HEADS ALL")
        definitions("data", "OLD")
    elif v == 6:
        definitions("tactics", "K")
        definitions("features", "T G H ALL")
    elif v == 7:
        definitions("features", "J K ALL")
    else:
        definitions("base", {8: "M N ALL", 9: "Q S ALL"}.get(v, "T U V ALL"))
    definitions("benchmark" if v == 5 else "bench", "MODELS project score")
    fields = (
        env["ALL"]
        if v == 5
        else list(
            dict.fromkeys(
                c
                for group in env["MODELS"].values()
                for c in group
                if c != f"missing{v}"
            )
        )
    )
    return env, fields


def synthetic(v, fields):
    r = np.random.default_rng(5100 + v)
    n = 540
    year = 2018 + np.arange(n) // 60
    x = r.normal(size=(n, len(fields)))
    prior = r.normal(105, 4, n)
    y = prior + 2 * x[:, 0] + r.normal(0, 5, n)
    g = pd.DataFrame(
        dict(
            case_id=np.arange(n),
            season=year,
            cutoff=[f"{i}-01-01" for i in year],
            snapshot=[f"{i - 1}-12-01" for i in year],
            label_at=[f"{i}-06-01" for i in year],
            actual=y,
            prior=prior,
            w=r.integers(1, 15, n),
            released=0,
        )
    )
    return pd.concat([g, pd.DataFrame(x, columns=fields)], axis=1)


def run(v, dest, src):
    e, fields = contract(v)
    template = synthetic(v, fields)
    dest.mkdir(mode=0o700)
    file = (src or dest) / f"v{v}.csv"
    if src is None:
        template.to_csv(file, index=False)
    g = pd.read_csv(file, dtype={"case_id": str})
    require(
        set(g) == set(template) and g.case_id.is_unique and not g.case_id.isna().any(),
        "schema or identity",
    )
    for c in ["snapshot", "cutoff", "label_at"]:
        g[c] = pd.to_datetime(g[c], utc=True, errors="raise")
    require(
        (g.snapshot <= g.cutoff).all() and (g.label_at > g.cutoff).all(),
        "case chronology",
    )
    require(
        g.released.isin([0, 1]).all()
        and g.w.gt(0).all()
        and set(g.season) == set(range(2018, 2027)),
        "folds or weights",
    )
    require(
        np.isfinite(g[["prior", "actual", "w"]]).all().all()
        and not np.isinf(g[fields].to_numpy(float)).any(),
        "nonfinite data",
    )
    g["released"] = g.released.astype(bool)
    g = g.sort_values(["season", "case_id"]).reset_index(drop=True)
    a = Scores(dest, e["PLAN"])
    if v == 5:
        g = e["project"](g, "prior", "w", "rmse", "unseen")
        e["score"](
            a,
            g,
            "unseen",
            "full",
            {"incumbent": ("prior", None)},
            ["case_id"],
            "w",
            save=False,
        )
        used = g["v5_joint_used"]
    else:
        if v >= 12:
            g[f"missing{v}"] = g[e["ALL"]].isna().sum(axis=1)
        a.clock(g, "unseen.full")
        for name, cols in e["MODELS"].items():
            pred, support, end = e["project"](
                g, cols, "prior", "w", "rmse", "unseen", name == "shuffle"
            )
            key = f"v{v}_" + name
            g[key] = pred
            g[key + "_used"] = support
            g[key + "_through"] = end
            a.support.append(["full", "unseen", name, len(g), support.sum()])
        e["score"](
            a, g, "unseen", "full", {"incumbent": "prior"}, "w", "rmse", save=False
        )
        used = g[f"v{v}_joint_used"]
    require(used.any(), "no supported joint predictions")
    a.finish().to_csv(dest / "comparisons.csv", index=False)
    g.to_csv(dest / "predictions.csv", index=False)
    return dict(
        input_sha256=digest(file),
        version=v,
        features=fields,
        cases=len(g),
        supported=int(used.sum()),
        plan_sha256=digest(SOURCE / f"veteran/skills_v{v}/plan.json"),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", required=True, type=Path)
    args = p.parse_args()
    path = args.out.resolve()
    require(
        ROOT.parent not in path.parents and not path.exists(),
        "use fresh output outside repository",
    )
    path.mkdir(mode=0o700)
    results = {str(v): run(v, path / f"v{v}", args.inputs) for v in range(5, 14)}
    (path / "manifest.json").write_text(
        json.dumps(
            dict(mode="own" if args.inputs else "synthetic", versions=results), indent=2
        )
    )
    (path / "SHA256SUMS").write_text(
        "".join(
            f"{digest(f)}  {f.relative_to(path)}\n"
            for f in sorted(path.rglob("*"))
            if f.is_file()
        )
    )
