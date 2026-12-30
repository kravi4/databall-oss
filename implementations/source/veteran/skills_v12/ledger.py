"""Local append-only paired forecasts. Never load outcomes into a forecast builder."""

import sqlite3
import hashlib
import json
import datetime
import math
from pathlib import Path

UTC = datetime.timezone.utc


def now():
    return datetime.datetime.now(UTC).isoformat()


def time(x):
    v = datetime.datetime.fromisoformat(x)
    if v.tzinfo is None:
        raise ValueError("timezone required")
    return v.astimezone(UTC)


def canonical(x):
    return json.dumps(x, allow_nan=False, sort_keys=True, separators=(",", ":"))


def sha(x):
    return hashlib.sha256(x.encode()).hexdigest()


DDL = """
CREATE TABLE IF NOT EXISTS forecasts(
 forecast_id TEXT PRIMARY KEY, mode TEXT NOT NULL CHECK(mode IN ('live','replay')),
 model_version TEXT NOT NULL, event_id TEXT NOT NULL, target TEXT NOT NULL,
 cutoff TEXT NOT NULL, created TEXT NOT NULL, payload TEXT NOT NULL,
 digest TEXT NOT NULL, UNIQUE(mode,model_version,event_id,target,cutoff));
CREATE TABLE IF NOT EXISTS outcomes(
 forecast_id TEXT NOT NULL REFERENCES forecasts(forecast_id),
 revision INTEGER NOT NULL CHECK(revision>=0), available TEXT NOT NULL,
 recorded TEXT NOT NULL, actual DOUBLE PRECISION NOT NULL, reason TEXT NOT NULL,
 digest TEXT NOT NULL, PRIMARY KEY(forecast_id,revision));
"""


def connect(path):
    c = sqlite3.connect(path, timeout=30)
    c.execute("pragma foreign_keys=on")
    c.execute("pragma recursive_triggers=on")
    c.executescript(DDL)
    for table in ["forecasts", "outcomes"]:
        for op in ["UPDATE", "DELETE"]:
            c.execute(
                f"CREATE TRIGGER IF NOT EXISTS stop_{table}_{op} BEFORE {op} ON {table} BEGIN SELECT RAISE(ABORT,'append only'); END"
            )
    return c


def issue(c, x, mode="live"):
    if mode not in ("replay", "live"):
        raise ValueError("mode")
    for k in "model_version event_id entity target horizon feature_version revision source_hash lineage configuration eligibility training_snapshot distribution intervals abstention incumbent challenger".split():
        if k not in x:
            raise ValueError(k)
    t = time(x["cutoff"])
    start = time(x["start"])
    created = now()
    if not time(x["training_snapshot"]) < t < start or time(x["latest"]) > t:
        raise ValueError("leakage")
    if mode == "live" and (not t <= time(created) < start or time(x["ingested"]) > t):
        raise ValueError("late or unavailable")
    if not x["abstention"] and not all(
        math.isfinite(x[k]) for k in ["incumbent", "challenger"]
    ):
        raise ValueError("missing prediction")
    key = [mode, x["model_version"], x["event_id"], x["target"], t.isoformat()]
    uid = sha(canonical(key))
    body = canonical(x)
    c.execute(
        "INSERT INTO forecasts VALUES(?,?,?,?,?,?,?,?,?) ON CONFLICT DO NOTHING",
        (uid, *key, created, body, sha(uid + created + body)),
    )
    if c.execute(
        "select payload from forecasts where forecast_id=?", (uid,)
    ).fetchone() != (body,):
        raise ValueError("conflicting forecast")
    return uid


def settle(c, uid, actual, available, reason="initial", revision=0):
    a = time(available)
    actual = float(actual)
    mode, p = c.execute(
        "select mode,payload from forecasts where forecast_id=?", (uid,)
    ).fetchone()
    if (
        a <= time(json.loads(p)["start"])
        or (mode == "live" and a > time(now()))
        or not math.isfinite(actual)
    ):
        raise ValueError("invalid outcome")
    if revision and (
        not reason
        or reason == "initial"
        or not c.execute(
            "select 1 from outcomes where forecast_id=? and revision=? and available<?",
            (uid, revision - 1, a.isoformat()),
        ).fetchone()
    ):
        raise ValueError("correction sequence")
    row = [uid, revision, a.isoformat(), now(), actual, reason]
    c.execute(
        "insert into outcomes values(?,?,?,?,?,?,?) on conflict do nothing",
        (*row, sha(canonical(row))),
    )
    if c.execute(
        "select available,actual,reason from outcomes where forecast_id=? and revision=?",
        (uid, revision),
    ).fetchone() != (a.isoformat(), actual, reason):
        raise ValueError("conflicting outcome")


def verify(c):
    for uid, created, p, d in c.execute(
        "select forecast_id,created,payload,digest from forecasts"
    ):
        assert d == sha(uid + created + p)
    for *row, d in c.execute("select * from outcomes"):
        assert d == sha(canonical(row))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("database")
    parser.add_argument("stream")
    parser.add_argument("--outcomes", action="store_true")
    args = parser.parse_args()
    with connect(args.database) as db:
        for line in Path(args.stream).read_text().splitlines():
            item = json.loads(line)
            if args.outcomes:
                settle(db, **item)
            else:
                print(issue(db, item))
        verify(db)
