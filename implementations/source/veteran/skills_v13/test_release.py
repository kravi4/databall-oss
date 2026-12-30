import unittest
import sqlite3
import os
import numpy as np
from .base import read, pd, B, TEAM, PLAN, digest, V12
from .live import registry, connect, event, predict, settle, verify, report, PG
from veteran.skills_v12.ledger import time


def exercise(c):
    registry(c)
    e = dict(
        event_id="test",
        start="2026-03-04T19:30:00-05:00",
        revision=0,
        eligible=True,
        home=2,
        away=1,
        source="fixture",
    )
    event(c, e)
    event(c, e)
    stamp = "2026-03-04T22:00:00+00:00"
    x = dict(
        event_id="test",
        revision=0,
        event_time=stamp,
        latest=stamp,
        ingested=stamp,
        training_snapshot="2025-09-01T00:00:00Z",
        key="strict2026h1",
        features=dict(home=1, net10=1, net82=2, schedule=3, ou=4, sigma=14),
    )
    uid = predict(c, x, "replay")
    assert uid == predict(c, x, "replay")
    settle(c, uid, 3, "2026-03-05T05:00:00Z")
    settle(c, uid, 4, "2026-03-05T06:00:00Z", "official", 1)
    assert report(c, "2100-01-01T00:00:00Z") == [["test", "missing"]]
    event(c, dict(e, revision=1, start="2026-03-06T00:30:00Z"))
    try:
        predict(c, x, "replay")
    except ValueError:
        pass
    else:
        raise AssertionError("stale event")
    x["revision"] = 1
    x["features"] = {}
    predict(c, x, "replay")
    try:
        predict(c, dict(x, ingested="2027-01-01T00:00:00Z"), "replay")
    except ValueError:
        pass
    else:
        raise AssertionError("late")
    verify(c)


class Tests(unittest.TestCase):
    def test_events(self):
        with connect(":memory:") as c:
            exercise(c)
            with self.assertRaises(sqlite3.IntegrityError):
                c.execute("delete from events")
        with self.assertRaises(ValueError):
            time("2025-01-01")

    def test_data(self):
        self.assertEqual(PLAN["parent"], digest(V12 / "release.json"))
        self.assertTrue(pd.read_csv(B / "reconcile.csv").match.all())
        self.assertEqual(len(pd.read_csv(B / "primary.csv")), 117)
        self.assertEqual(len(list((B / "cases").glob("*.parquet"))), 79)
        self.assertTrue(pd.read_csv(B / "clocks.csv").invalid.eq(0).all())

    def test_budget(self):
        q = read("allocations")
        self.assertTrue(np.allclose(q.groupby(TEAM).optimized.sum(), 240))
        self.assertTrue(q.optimized.between(-1e-6, 48.000001).all())

    def test_filter(self):
        s = read("states")
        self.assertTrue((s.day < s.closed).all())
        self.assertTrue(s.sdO.between(0, 5).all())
        x = read("margins").query("arm=='strict'")
        for k, r in [
            ("baseline", 14.215641),
            ("candidate", 14.078558),
            ("schedule", 13.81147),
        ]:
            self.assertAlmostEqual(np.mean((x[k] - x.pts) ** 2) ** 0.5, r, places=5)

    def test_snapshot(self):
        from .snapshot import materialize
        from .base import parent

        s = parent("sides").query("arm=='strict'").copy()
        s["ingested"] = s.closed
        s["event_time"] = s.closed - pd.Timedelta(days=1)
        m = read("margins").query("arm=='strict'").sort_values("day").iloc[0]
        q = s[s.game_id == m.game_id]
        e = dict(
            start=(m.day + pd.Timedelta(hours=19)).isoformat(),
            event_id=m.game_id,
            home=int(q.loc[q.home, "team"].iloc[0]),
            away=int(q.loc[~q.home, "team"].iloc[0]),
        )
        f = materialize(s, e)["features"]
        for k in ["net10", "net82", "schedule", "ou"]:
            self.assertAlmostEqual(m[k], f[k], places=6, msg=k)

    def test_pairs(self):
        a = read("pairs").set_index(["arm", "season", "i", "j"]).pair
        self.assertTrue(np.allclose(a, a.swaplevel("i", "j").reindex(a.index)))

    def test_recover(self):
        rng = np.random.default_rng(13401)
        X = rng.normal(size=(500, 5))
        y = X @ np.arange(5) + rng.normal(size=500)
        P = np.eye(5)
        m = np.zeros(5)
        for x, v in zip(X, y):
            u = P @ x
            d = 1 + u @ x
            m += u * (v - x @ m) / d
            P -= np.outer(u, u) / d
        self.assertTrue(np.allclose(m, np.linalg.solve(X.T @ X + np.eye(5), X.T @ y)))
        self.assertLess(max(abs(m - np.arange(5))), 0.2)
