"""Content-addressed input tree. Never write to the collector or the research results."""

from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import sys
from importlib.metadata import version

ROOT = Path(__file__).resolve().parents[2]
STORE = ROOT / "var/validation"


def digest(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def uid(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    ).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def inputs():
    patterns = [
        "research/NBA-Veteran-Metrics-v2.csv",
        "research/pilot/*.csv",
        "ingest/nbafeeds/__init__.py",
        "ingest/nbafeeds/load.py",
        "warehouse/build.py",
        "research/pilot/contracts.py",
        "research/pilot/veterans.py",
        "research/NBA-Veteran-Fit-v2.md",
        "research/NBA-Veteran-Fit-v2.tex",
        "var/opponent/profiles.parquet",
        "var/reconcile/balldontlie.parquet",
        "veteran/nbafeeds/baseline/manifest.json",
        "uv.lock",
        "pyproject.toml",
        "catalog/data/game_matrix.csv",
        "warehouse/results/seasons.csv",
        "DATA.sha256",
        "veteran/**/*.py",
        "veteran/**/*.sql",
        "veteran/**/*.csv",
        "veteran/**/*.parquet",
        "veteran/value_research/science/contracts/*.json",
        "veteran/validation/*.json",
        "var/statrapm/events_*.parquet",
        "var/veteran/expansion/roster_panel.parquet",
        "var/tracking/predictions.parquet",
        "var/opponent/predictions.parquet",
    ]
    patterns += [
        "var/statrapm/" + x + ".parquet"
        for x in ["team", "profiles", "tracking", "stats", "validation"]
    ]
    patterns += [
        f"var/{p}/{mode}/predictions.parquet"
        for p in ["reconcile", "nbafeeds"]
        for mode in ["observed", "replay"]
    ]
    paths = set()
    for pattern in patterns:
        matches = list(ROOT.glob(pattern))
        require(matches, pattern)
        paths.update(
            str(x.relative_to(ROOT))
            for x in matches
            if "validation/results/" not in str(x)
        )
    return sorted(paths)


def freeze():
    STORE.mkdir(exist_ok=True, parents=True)
    manifest = {
        "files": {k: digest(ROOT / k) for k in inputs()},
        "runtime": {
            k: version(k)
            for k in ("pandas", "numpy", "scipy", "scikit-learn", "duckdb", "pyarrow")
        },
        "python": sys.version,
    }
    key = uid(manifest)
    dest = STORE / "vintages" / key
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
            base = Path(tmp) / "snapshot"
            for k, h in manifest["files"].items():
                out = base / k
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / k, out)
                out.chmod(0o444)
            (base / "manifest.json").write_text(
                json.dumps(manifest, sort_keys=True, indent=2) + "\n"
            )
            verify(base, key)
            base.rename(dest)
    verify(dest, key)
    return dest


def verify(base, key):
    m = json.loads((base / "manifest.json").read_text())
    require(uid(m) == key, "manifest hash")
    for k, h in m["files"].items():
        require(digest(base / k) == h, k)
    return m


def refit(base, out):
    # Execute the archived solver on frozen features. Redirect all outputs to disposable scratch.
    out = out.resolve()
    cache = out / "var/statrapm"
    cache.mkdir(parents=True)
    for name in ["profiles", "tracking", "stats", "team"]:
        (cache / f"{name}.parquet").symlink_to(base / f"var/statrapm/{name}.parquet")
    for season in range(2015, 2027):
        f = f"events_{season}.parquet"
        (cache / f).symlink_to(base / "var/statrapm" / f)
    (out / "var/veteran").symlink_to(base / "var/veteran")
    (out / "veteran").mkdir()
    (out / "veteran/results").symlink_to(base / "veteran/results")
    recipe = """from veteran.statrapm import validation,conditional
from pathlib import Path
validation.OUT=conditional.OUT=Path.cwd()
validation.validate()
conditional.run()
from veteran.validation.shadow import export
export(Path.cwd())
"""
    subprocess.run(
        [sys.executable, "-B", "-c", recipe],
        cwd=out,
        env={
            **os.environ,
            "PYTHONPATH": str(base) + os.pathsep + str(ROOT),
            "OPENBLAS_NUM_THREADS": "1",
        },
        check=True,
    )
