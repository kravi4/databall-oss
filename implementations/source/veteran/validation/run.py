"""Build and check a private, replayable research release."""

from pathlib import Path
import sys
import os
import shutil
import tempfile
import subprocess
import time
import resource
import json
import numpy as np
import pandas as pd
import duckdb
from threadpoolctl import threadpool_limits
from .snapshot import STORE, freeze, verify, uid, digest, refit, require
from .panels import League
from .report import report
from .special import additional
from .extended import transfer, auxiliary
from .audit import archive, shot, summarize
from .shadow import ledger, lock


def design(out):
    """Stress close-call designs with shared arrival-package effects and serial league shocks."""
    g = pd.read_parquet(out / "cases/suppress_three_rate_arrival__strict.parquet")
    g["paired"] = (g.actual - g.with_effect) ** 2 - (g.actual - g.roster) ** 2
    by = g.groupby(["season", "move_date", "team_id"]).agg(
        count=("rid", "size"), loss=("paired", "sum")
    )
    by.to_csv(out / "package_losses.csv")
    rows = []
    from scipy.stats import t

    rng = np.random.default_rng(4180)
    n = 9
    g["base_se"] = (g.actual - g.roster) ** 2
    g["new_se"] = (g.actual - g.with_effect) ** 2
    pilot = np.sqrt(g.groupby("season")[["base_se", "new_se"]].mean())
    sd = (pilot.new_se - pilot.base_se).std()
    # Equal within-year shock variance, package shares determine residual exposure.
    shares = by["count"] / by["count"].groupby(level=0).transform("sum")
    variance = (shares**2).groupby(level=0).sum().to_numpy()
    for rho in (0.0, 0.3, 0.6):
        c = rho ** abs(np.subtract.outer(np.arange(n), np.arange(n)))
        cov = sd**2 * (0.5 * c + 0.5 * np.diag(variance / variance.mean()))
        x = rng.multivariate_normal(np.zeros(n), cov, size=40000)
        se = x.std(axis=1, ddof=1) / np.sqrt(n)
        cut = np.quantile(abs(x[:20000].mean(axis=1) / se[:20000]), 0.95)
        for shift in (0.0, 0.01, 0.02, 0.03):
            stat = abs((x[20000:].mean(axis=1) - shift) / se[20000:])
            rows.append(
                [
                    rho,
                    shift,
                    len(by),
                    sd,
                    cut,
                    (stat > cut).mean(),
                    (stat > t.ppf(0.975, n - 1)).mean(),
                ]
            )
    pd.DataFrame(
        rows,
        columns="league_rho assumed_effect_pp team_date_packages pilot_sd critical simulation_rejection naive_rejection".split(),
    ).to_csv(out / "planning.csv", index=False)


def catalog(base, out):
    config = base / "veteran/validation"
    prior = base / "veteran/value_research/science/contracts"
    card = json.loads((config / "B06.json").read_text())
    schema = json.loads((prior / "metric.schema.json").read_text())
    require(
        set(card) == set(schema["required"]) and not card["production"]["approved"],
        "card incomplete",
    )
    plan = json.loads((config / "plan.json").read_text())
    future = json.loads((config / "future.json").read_text())
    require(
        plan["classification"] == "retrospective"
        and plan["promotion"] is False
        and future["mode"] == "shadow_only",
        "wrong release mode",
    )
    definitions = pd.read_csv(base / "research/NBA-Veteran-Metrics-v2.csv")
    require(not definitions.isna().any().any(), "incomplete definitions")
    for ext in ("tex", "md"):
        document = (base / ("research/NBA-Veteran-Fit-v2." + ext)).read_text()
        require(
            all(
                r.id in document and r.latex_formula in document
                for r in definitions.itertuples()
            ),
            "dictionary discrepancy",
        )
    evidence = ""
    for name in ["contracts", "veterans"]:
        evidence += subprocess.check_output(
            [sys.executable, "-B", str(base / f"research/pilot/{name}.py")], text=True
        )
    require(
        evidence.splitlines() == [chr(65 + i) + " PASS" for i in range(20)],
        "synthetic contracts",
    )
    (out / "synthetic.txt").write_text(evidence)
    return plan, future, card


def database(out, manifest, locked):
    db = duckdb.connect(str(out / "research.duckdb"))
    try:
        db.execute("SET threads=2")
        for path in sorted(out.iterdir()):
            if path.suffix not in [".csv", ".parquet"]:
                continue
            db.execute(
                'CREATE TABLE "'
                + path.stem
                + '" AS FROM '
                + (
                    "read_csv_auto(?,sample_size=-1)"
                    if path.suffix == ".csv"
                    else "read_parquet(?)"
                ),
                [str(path)],
            )
        db.execute("CREATE TABLE lineage(source VARCHAR PRIMARY KEY,sha256 VARCHAR)")
        db.executemany(
            "INSERT INTO lineage VALUES (?,?)", list(manifest["files"].items())
        )
        db.execute(
            "CREATE TABLE experiments AS SELECT DISTINCT target,panel,reference,model,loss,weight,scope,decision, ? AS plan_digest, ? AS vintage FROM comparisons",
            [uid(locked), uid(manifest)],
        )
        db.execute(
            "CREATE VIEW strict_results AS FROM comparisons WHERE panel LIKE 'strict%'"
        )
        db.execute(
            "CREATE VIEW archive_status AS SELECT season,role,games,strict,arrivals_per_arm FROM seasons ORDER BY season"
        )
        db.execute(
            "CREATE TABLE artifacts(target VARCHAR,panel VARCHAR,relative_path VARCHAR,sha256 VARCHAR, PRIMARY KEY(target,panel))"
        )
        for f in sorted((out / "cases").glob("*.parquet")):
            db.execute(
                "INSERT INTO artifacts VALUES (?,?,?,?)",
                [*f.stem.split("__"), str(f.relative_to(out)), digest(f)],
            )
        require(
            not db.execute(
                "FROM experiments ANTI JOIN artifacts USING(target,panel)"
            ).fetchall(),
            "missing paired data",
        )
    finally:
        db.close()


def validate(base, out):
    start = time.monotonic()
    manifest = verify(base, base.name)
    plan, future, card = catalog(base, out)
    locked = {
        "vintage": base.name,
        "historical": plan,
        "prospective": future,
        "card": card,
    }
    (out / "registration.json").write_text(
        json.dumps(locked, sort_keys=True, indent=2) + "\n"
    )
    a = League(base, out, plan)
    archive(a)
    print("Rebuilding event labels and transfer fits", flush=True)
    with tempfile.TemporaryDirectory(dir=STORE) as tmp:
        refit(base, Path(tmp))
        transfer(a, Path(tmp) / "transfer_forecasts.csv")
        shutil.copyfile(Path(tmp) / "shadow_model.json", out / "shadow_model.json")
        x = pd.read_parquet(Path(tmp) / "var/statrapm/validation.parquet")
        old = pd.read_parquet(base / "var/statrapm/validation.parquet")
        pd.testing.assert_frame_equal(x, old, atol=1e-9, rtol=0)
        x.groupby("effect").agg(
            arrivals=("rid", "size"), attempts=("attempts", "sum")
        ).to_csv(out / "rebuilt_labels.csv")
    shot(a)
    auxiliary(a)
    additional(a)
    print(
        "Refitting opponent and split controls, reconciling 15 reference panels",
        flush=True,
    )
    a.run_main()
    z = a.finish()
    summarize(a, z, manifest["files"])
    design(out)
    database(out, manifest, locked)
    report(out)
    verify(base, base.name)
    signature = {
        str(p.relative_to(out)): digest(p)
        for p in sorted(out.rglob("*"))
        if p.is_file()
    }
    root = resource.getrusage(resource.RUSAGE_SELF)
    metadata = {
        "vintage": base.name,
        "seconds": time.monotonic() - start,
        "worker_cpu_s": root.ru_utime + root.ru_stime,
        "max_rss_native": root.ru_maxrss,
        "platform": sys.platform,
        "stored_bytes": sum(p.stat().st_size for p in out.rglob("*") if p.is_file()),
        "hashes": signature,
    }
    (out / "release.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(
        len(z), "comparisons", z.holm.min(), "minimum adjusted seasonal p", flush=True
    )


def check(path):
    meta = json.loads((path / "release.json").read_text())
    for name, h in meta["hashes"].items():
        require(digest(path / name) == h, "modified output " + name)
    return meta


def publish(replay=False):
    base = freeze()
    target = STORE / "runs" / base.name
    target.parent.mkdir(exist_ok=True)
    try:
        if replay or not target.exists():
            with (
                tempfile.TemporaryDirectory(dir=STORE) as tmp,
                threadpool_limits(limits=1),
            ):
                out = Path(tmp) / "stage"
                out.mkdir()
                validate(base, out)
                built = check(out)
                if target.exists():
                    saved = check(target)
                    require(
                        set(saved["hashes"]) == set(built["hashes"]),
                        "changed output set",
                    )
                    for file, h in built["hashes"].items():
                        if file.endswith(".duckdb"):
                            continue
                        if saved["hashes"][file] != h:
                            if file.endswith(".parquet"):
                                pd.testing.assert_frame_equal(
                                    pd.read_parquet(target / file),
                                    pd.read_parquet(out / file),
                                    check_exact=True,
                                )
                            else:
                                raise ValueError("replay differs " + file)
                    print("clean replay matched")
                else:
                    out.rename(target)
        check(target)
        db = ledger(STORE / "shadow.sqlite")
        try:
            plan = json.loads((target / "registration.json").read_text())
            key = lock(
                db,
                base.name,
                plan,
                json.loads((target / "shadow_model.json").read_text()),
            )
        finally:
            db.close()
        with tempfile.NamedTemporaryFile(dir=STORE, mode="w", delete=False) as f:
            json.dump(
                {
                    "vintage": base.name,
                    "study": key,
                    "release": digest(target / "release.json"),
                },
                f,
            )
        os.replace(f.name, STORE / "current.json")
        print(target)
    except Exception as exc:
        with (STORE / "failures.jsonl").open("a") as f:
            f.write(
                json.dumps(
                    {"vintage": base.name, "utc": time.time(), "error": str(exc)}
                )
                + "\n"
            )
        raise
