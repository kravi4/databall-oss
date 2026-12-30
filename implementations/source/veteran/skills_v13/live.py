"""Local scheduled event adapter. No implicit connection to production."""

from veteran.skills_v12.ledger import (
    connect,
    issue,
    settle,
    time,
    now,
    sha,
    canonical,
    verify,
)
from .base import B, digest, json, Path
import numpy as np
from datetime import timedelta


class PG:
    def __init__(self, c):
        self.c = c

    def execute(self, q, p=()):
        return self.c.execute(q.replace("?", "%s"), p)


def registry(c):
    for name in ["events", "models", "decisions"]:
        c.execute(
            f"CREATE TABLE IF NOT EXISTS {name}(uid TEXT PRIMARY KEY,body TEXT NOT NULL, recorded TEXT NOT NULL,digest TEXT NOT NULL)"
        )
        if not isinstance(c, PG):
            for op in ["UPDATE", "DELETE"]:
                c.execute(
                    f"CREATE TRIGGER IF NOT EXISTS immutable_{name}_{op} BEFORE {op} ON {name} BEGIN SELECT RAISE(ABORT,'immutable');END"
                )


def append(c, name, key, x):
    body = canonical(x)
    c.execute(
        f"insert into {name} values(?,?,?,?) on conflict do nothing",
        (key, body, now(), sha(body)),
    )
    if c.execute(f"select body from {name} where uid=?", (key,)).fetchone() != (body,):
        raise ValueError("conflict")


def event(c, x):
    for k in ["event_id", "start", "revision", "eligible", "source", "home", "away"]:
        if k not in x:
            raise ValueError(k)
    if x["home"] == x["away"] or not isinstance(x["eligible"], bool):
        raise ValueError("event")
    time(x["start"])
    r = int(x["revision"])
    if r < 0 or (
        r
        and not c.execute(
            "select 1 from events where uid=?", (x["event_id"] + "/" + str(r - 1),)
        ).fetchone()
    ):
        raise ValueError("revision")
    append(c, "events", x["event_id"] + "/" + str(r), x)


def decision(c, x):
    for k in "universe mechanism financial_terms outgoing alternatives rotation impact economics ranking reason confidence horizon evidence event_id cutoff start".split():
        if k not in x:
            raise ValueError(k)
    if not time(x["cutoff"]) <= time(now()) < time(x["start"]):
        raise ValueError("late")
    append(c, "decisions", x["event_id"] + "/" + x["cutoff"], x)


def predict(c, x, mode="live"):
    key = x["event_id"] + "/" + str(x["revision"])
    body, recorded = c.execute(
        "select body,recorded from events where uid=?", (key,)
    ).fetchone()
    e = json.loads(body)
    if c.execute(
        "select 1 from events where uid=?",
        (x["event_id"] + "/" + str(x["revision"] + 1),),
    ).fetchone():
        raise ValueError("superseded")
    start = time(e["start"])
    cut = start - timedelta(minutes=30)
    if mode == "live" and time(recorded) > cut:
        raise ValueError("late registration")
    if not e["eligible"]:
        raise ValueError("ineligible")
    if not time(x["event_time"]) <= time(x["latest"]) <= time(x["ingested"]) <= cut:
        raise ValueError("receipt")
    if not x["key"].endswith("h1"):
        raise ValueError("model family")
    if mode == "live" and x["key"] != "strict2026h1":
        raise ValueError("unregistered")
    if mode == "live" and time(x["training_snapshot"]) < time("2025-07-01T00:00:00Z"):
        raise ValueError("training snapshot")
    path = B / "strength.npz"
    model = {
        "digest": digest(path),
        "key": x["key"],
        "training_snapshot": x["training_snapshot"],
        "implementation": digest(Path(__file__)),
    }
    append(c, "models", x["key"], model)
    f = x["features"]
    missing = [
        k
        for k in ["home", "net10", "net82", "schedule", "ou", "sigma"]
        if f.get(k) is None
    ]
    pred = None
    if not missing:
        if f["sigma"] <= 0 or f["home"] not in (-1, 1):
            raise ValueError("features")
        with np.load(path) as z:
            a = z[x["key"]]
            if len(a) != 16:
                raise ValueError("model")
            u = np.array([f[k] for k in ["home", "net10", "net82", "schedule", "ou"]])
            pred = float(a[0] + ((u - a[6:11]) / a[11:]) @ a[1:6])
    payload = dict(
        model_version=x["key"],
        event_id=e["event_id"],
        entity=[e["home"], e["away"]],
        target="second_minus_first_margin",
        horizon="game",
        feature_version="13",
        revision=e["revision"],
        source_hash=sha(canonical(x)),
        lineage=model,
        configuration=x,
        eligibility=True,
        training_snapshot=x["training_snapshot"],
        distribution={"normal_mean": pred, "sd": f.get("sigma")},
        intervals={}
        if missing
        else {"90": [pred - 1.644854 * f["sigma"], pred + 1.644854 * f["sigma"]]},
        abstention=",".join(missing),
        incumbent=f.get("schedule"),
        challenger=pred,
        cutoff=cut.isoformat(),
        start=start.isoformat(),
        ingested=x["ingested"],
        latest=x["latest"],
    )
    return issue(c, payload, mode)


def report(c, asof):
    end = time(asof)
    latest = {}
    for body, recorded in c.execute("select body,recorded from events"):
        e = json.loads(body)
        k = e["event_id"]
        if time(recorded) <= end and e["revision"] > latest.get(k, {}).get(
            "revision", -1
        ):
            latest[k] = e
    rows = []
    for k, e in latest.items():
        if not e["eligible"] or time(e["start"]) > end:
            continue
        fs = c.execute(
            "select forecast_id,payload,created from forecasts where event_id=? and mode='live'",
            (k,),
        ).fetchall()
        status = "missing"
        for uid, body, created in fs:
            p = json.loads(body)
            if p["revision"] != e["revision"] or time(created) > end:
                continue
            if p["abstention"]:
                status = "abstained"
                continue
            status = "pending"
            for y, a, r in c.execute(
                "select actual,available,recorded from outcomes where forecast_id=? order by revision desc",
                (uid,),
            ):
                if max(time(a), time(r)) <= end:
                    status = {
                        "actual": y,
                        "base": p["incumbent"],
                        "new": p["challenger"],
                    }
                    break
        rows.append([k, status])
    return rows


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("db")
    parser.add_argument("stream")
    args = parser.parse_args()
    with connect(args.db) as c:
        registry(c)
        for line in Path(args.stream).read_text().splitlines():
            v = json.loads(line)
            op = v.pop("type")
            if op == "event":
                event(c, v)
            elif op == "forecast":
                print(predict(c, v))
            elif op == "snapshot":
                from .snapshot import materialize
                from .base import pd

                key = v["event_id"] + "/" + str(v["revision"])
                e = json.loads(
                    c.execute("select body from events where uid=?", (key,)).fetchone()[
                        0
                    ]
                )
                sides = pd.read_parquet(v.pop("path"))
                if not sides.arm.eq("strict").all():
                    raise ValueError("strict history required")
                v.update(materialize(sides, e))
                v["features"]["sigma"] = v.pop("sigma")
                print(predict(c, v))
            elif op == "decision":
                decision(c, v)
            elif op == "outcome":
                settle(c, **v)
            elif op == "report":
                print(canonical(report(c, v["asof"])))
            else:
                raise ValueError(op)
        verify(c)
