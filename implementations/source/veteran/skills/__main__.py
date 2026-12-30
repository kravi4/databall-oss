"""Replay the five-metric historical study against a fixed research release."""

import json
import shutil
from importlib.metadata import version
from pathlib import Path
import pandas as pd
from threadpoolctl import threadpool_limits
from veteran.validation.snapshot import ROOT, STORE, digest, uid, verify, require
from veteran.validation.run import check, database
from veteran.validation.report import report
from .profiles import profiles
from .measurement import coordinates, gravity, reliability
from .benchmark import run

HERE = Path(__file__).resolve().parent
WORK = ROOT / "var/skills"


def inputs(plan):
    base = STORE / "vintages" / plan["vintage"]
    archive = STORE / "runs" / plan["vintage"]
    verify(base, base.name)
    check(archive)
    geo = ROOT / "var/tracking/geometry.parquet"
    games = sorted(pd.read_parquet(geo, columns=["game_id"]).game_id.unique())
    files = [
        geo,
        base / "manifest.json",
        archive / "release.json",
        HERE / "plan.json",
        ROOT / "var/court/chains.parquet",
        ROOT / "var/court/linked.parquet",
        ROOT / "var/footage/basketball.jsonl.gz",
    ]
    files.extend(ROOT / f"var/court/frames/{g}.npz" for g in games[::20])
    for folder in ("validation", "statrapm", "skills", "tracking", "shotvalue"):
        files.extend(
            p
            for p in (ROOT / "veteran" / folder).glob("*.py")
            if not p.name.startswith("test")
        )
    return dict(
        files={str(p.relative_to(ROOT)): digest(p) for p in files},
        packages={
            p: version(p)
            for p in ["numpy", "scipy", "pandas", "duckdb", "scikit-learn", "pyarrow"]
        },
    )


def main():
    plan = json.loads((HERE / "plan.json").read_text())
    manifest = inputs(plan)
    key = uid(manifest)
    base = STORE / "vintages" / plan["vintage"]
    archive = STORE / "runs" / plan["vintage"]
    final = WORK / "runs" / key
    if final.exists():
        check(final)
        print("verified", final)
        return
    out = WORK / "staging" / key
    out.mkdir(exist_ok=True, parents=True)
    print(out, flush=True)
    (out / "registration.json").write_text(
        json.dumps(dict(vintage=key, plan=plan, inputs=manifest), indent=2)
    )
    shutil.copyfile(archive / "seasons.csv", out / "seasons.csv")
    geo = coordinates(ROOT, out)
    data = gravity(profiles(base, out), geo, out)
    reliability(data, out)
    print("scoring", flush=True)
    scores = run(base, archive, out, plan, data)
    require(
        len(scores) == 12 * len(scores[["target", "panel"]].drop_duplicates()),
        "incomplete grid",
    )
    require(inputs(plan) == manifest, "changed inputs")
    database(out, manifest, plan)
    report(out)
    html = out / "index.html"
    html.write_text(
        html.read_text()
        .replace(
            "Which forecasts held up?", "Five player metrics against the incumbents"
        )
        .replace(
            "The shot-game panel uses nine aggregate annual errors weighted by team sides.",
            "Targets beginning with prior_ use the original reference. Permuted is a negative control.",
        )
        .replace("e.g. tracking", "e.g. opportunity")
    )
    hashes = {str(p.relative_to(out)): digest(p) for p in out.rglob("*") if p.is_file()}
    (out / "release.json").write_text(json.dumps(dict(hashes=hashes), indent=2))
    check(out)
    final.parent.mkdir(exist_ok=True, parents=True)
    out.rename(final)
    print("published", final, len(scores))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
