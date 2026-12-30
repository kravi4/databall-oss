"""Prospective B06 challenger. Local recording only. No automatic release."""

from pathlib import Path
import json
import sqlite3
import time
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from .snapshot import require, uid


def export(out):
    """Run in the disposable refit subprocess against the frozen prior windows only."""
    from veteran.statrapm.conditional import profiles, models, CACHE, KEY

    roster, _ = profiles(models.inputs())
    shots = pd.read_parquet(CACHE / "validation.parquet").query("effect=='suppress'")
    prior = (
        pd.read_parquet(CACHE / "stats.parquet")
        .query("phase=='prior' and side=='opp'")
        .copy()
    )
    prior["move_date"] = pd.to_datetime(prior.move_date)
    g = (
        roster.drop(columns="attempts")
        .merge(
            shots[["rid", "attempts", "three_rate"]].rename(
                columns={"three_rate": "outcome"}
            ),
            on="rid",
            validate="1:1",
        )
        .merge(
            prior[KEY + ["three_rate"]].rename(
                columns={"three_rate": "team_three_rate"}
            ),
            on=KEY,
            validate="m:1",
        )
    )
    result = {}
    for arm, t in g.groupby("arm"):
        require(t.label_at.notna().all(), "missing labels")
        result[arm] = {
            "trained_through": int(t.label_at.max().timestamp()),
            "n": len(t),
        }
        for name, extra in [("roster", []), ("with_effect", ["suppress_three"])]:
            cols = ["team_three_rate", *models.FEATURES, *models.EXTRA, *extra]
            scale = StandardScaler().fit(t[cols])
            model = Ridge(alpha=0.2 * len(t)).fit(
                scale.transform(t[cols]),
                t.outcome,
                sample_weight=t.attempts / t.attempts.mean(),
            )
            result[arm][name] = dict(
                fields=cols,
                mean=scale.mean_.tolist(),
                scale=scale.scale_.tolist(),
                coef=model.coef_.tolist(),
                intercept=float(model.intercept_),
            )
    Path(out, "shadow_model.json").write_text(
        json.dumps(result, sort_keys=True, allow_nan=False)
    )


def predict(model, features):
    x = np.array([features[k] for k in model["fields"]], float)
    require(x.ndim == 1 and np.isfinite(x).all(), "invalid features")
    return float(
        np.clip((x - model["mean"]) / model["scale"], -5, 5) @ model["coef"]
        + model["intercept"]
    )


DDL = """
PRAGMA foreign_keys=ON;
PRAGMA recursive_triggers=ON;
CREATE TABLE IF NOT EXISTS locked(id TEXT PRIMARY KEY, vintage TEXT NOT NULL, plan TEXT NOT NULL, model TEXT NOT NULL, stamp INTEGER NOT NULL);
CREATE TABLE IF NOT EXISTS package(study TEXT REFERENCES locked, package_id TEXT, recorded INTEGER NOT NULL, cutoff INTEGER NOT NULL, payload TEXT NOT NULL, receipt TEXT UNIQUE, PRIMARY KEY(study,package_id), CHECK(recorded<cutoff));
CREATE TABLE IF NOT EXISTS outcome(receipt TEXT PRIMARY KEY REFERENCES package(receipt), recorded INTEGER NOT NULL, payload TEXT NOT NULL);
"""


def ledger(path):
    db = sqlite3.connect(path)
    db.executescript(DDL)
    for t in ["locked", "package", "outcome"]:
        for action in ["UPDATE", "DELETE"]:
            db.execute(f"""CREATE TRIGGER IF NOT EXISTS freeze_{t}_{action} BEFORE {action} ON {t}
              BEGIN SELECT RAISE(ABORT,'append-only research ledger'); END""")
    return db


def lock(db, vintage, plan, model):
    key = uid([vintage, plan, model])
    with db:
        if not db.execute("SELECT 1 FROM locked WHERE id=?", (key,)).fetchone():
            db.execute(
                "INSERT INTO locked VALUES(?,?,?,?,?)",
                (
                    key,
                    vintage,
                    json.dumps(plan, sort_keys=True),
                    json.dumps(model, sort_keys=True),
                    int(time.time()),
                ),
            )
    return key


def submit(db, study, p):
    require(
        set(p) == {"package", "cutoff", "known", "source_digest", "arrivals"}
        and isinstance(p["package"], str)
        and p["package"].strip()
        and p["arrivals"],
        "missing or unexpected package fields",
    )
    row = db.execute(
        "SELECT vintage,model,stamp FROM locked WHERE id=?", (study,)
    ).fetchone()
    require(row is not None, "unknown study")
    vintage, raw, stamp = row
    model = json.loads(raw)
    now = int(time.time())
    require(
        isinstance(p["cutoff"], int)
        and isinstance(p["known"], int)
        and stamp <= now < p["cutoff"]
        and 0 < p["known"] <= now,
        "late or future feature",
    )
    require(
        len(p["source_digest"]) == 64
        and all(x in "0123456789abcdef" for x in p["source_digest"]),
        "source digest",
    )
    scores = {}
    for rid, arms in p["arrivals"].items():
        require(rid and set(arms) == {"full", "strict"}, "both histories required")
        scores[rid] = {}
        for arm, features in arms.items():
            spec = model[arm]
            require(
                spec["trained_through"] <= now
                and set(features) == set(spec["with_effect"]["fields"]),
                "feature contract",
            )
            scores[rid][arm] = {
                k: predict(spec[k], features) for k in ["roster", "with_effect"]
            }
    payload = json.dumps([p, scores], sort_keys=True, allow_nan=False)
    receipt = uid([study, vintage, payload])
    with db:
        db.execute("BEGIN IMMEDIATE")
        require(int(time.time()) < p["cutoff"], "cutoff passed")
        db.execute(
            "INSERT INTO package VALUES(?,?,?,?,?,?)",
            (study, p["package"], int(time.time()), p["cutoff"], payload, receipt),
        )
    return receipt, scores


def resolve(db, receipt, labels):
    row = db.execute(
        "SELECT cutoff,payload FROM package WHERE receipt=?", (receipt,)
    ).fetchone()
    require(row is not None, "unknown receipt")
    cutoff, raw = row
    now = int(time.time())
    require(
        cutoff < now and set(labels) == set(json.loads(raw)[1]),
        "premature or incomplete labels",
    )
    for x in labels.values():
        require(
            set(x) == {"closed", "attempts", "threes"}
            and all(type(t) is int for t in x.values())
            and cutoff < x["closed"] <= now
            and 0 <= x["threes"] <= x["attempts"],
            "label contract",
        )
    with db:
        db.execute(
            "INSERT INTO outcome VALUES(?,?,?)",
            (receipt, now, json.dumps(labels, sort_keys=True)),
        )
