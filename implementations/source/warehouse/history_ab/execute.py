from pathlib import Path
import sys, shutil, json, subprocess, datetime, platform, time
from .verify import preflight, digest
from .run import start
from . import bench, models, validation, state
import pandas as pd, duckdb
from importlib.metadata import version

HERE = Path(__file__).parent


def execute(out):
    tick = time.monotonic()
    if out.exists():
        raise FileExistsError("Use a new release directory")
    source = Path("var/history_ab_inputs/ids.csv")
    assert (
        digest(source)
        == "a4d478fd370b2bd9a066fe8af1cae7e51474412d02087ebe16f8fe72782581b0"
    )
    meta = dict(
        time=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        python=sys.version,
        platform=platform.platform(),
        versions={
            p: version(p)
            for p in ["duckdb", "pandas", "scipy", "numpy", "scikit-learn", "pyarrow"]
        },
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        status=subprocess.check_output(
            ["git", "status", "--porcelain"], text=True
        ).splitlines(),
        hashes={
            str(p): digest(p)
            for p in [
                source,
                Path("var/databall.duckdb"),
                Path("veteran/results/projection_players.csv"),
                Path("catalog/data/files.csv"),
                Path("research/releases/v13/release.json"),
                Path("var/skills_v12/bench/release.json"),
            ]
        },
        verified=preflight(),
    )
    start(out)
    shutil.copytree(HERE, out / "src", ignore=shutil.ignore_patterns("__pycache__"))
    with duckdb.connect(str(out / "history.duckdb")) as db:
        db.execute(
            "set threads=3; set memory_limit='2GB'; set timezone='UTC'; attach 'var/databall.duckdb' as h (read_only)"
        )
        cw = pd.read_csv(source, encoding="latin1", dtype=str)
        db.execute((HERE / "checks.sql").read_text())
        models.stats(db, out)
        models.reporting(db, out)
        models.model(db, out)
        state.simulate(out)
        validation.controls(db, out)
        bench.downstream(db, out)
        validation.validate(db, out)
        for f in ["benchmark", "models", "thresholds", "integrity", "variants"]:
            db.execute(
                f"create table study_{f} as from read_csv_auto(?)",
                [str(out / (f + ".csv"))],
            )
        db.sql(
            "select table_name from information_schema.tables where table_catalog=current_database() order by 1"
        ).df().to_csv(out / "inventory.csv", index=False)
    meta["seconds"] = time.monotonic() - tick
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    files = {
        str(p.relative_to(out)): digest(p)
        for p in sorted(out.rglob("*"))
        if p.is_file()
    }
    (out / "sha256.json").write_text(json.dumps(files, indent=2))
    print("Sealed", out, len(files))


if __name__ == "__main__":
    execute(Path(sys.argv[1]))
