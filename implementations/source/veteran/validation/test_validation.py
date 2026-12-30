import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory
from pathlib import Path
import json
import sqlite3
import numpy as np
import pandas as pd
from .score import align, holm, Scores
from .shadow import ledger, lock, submit, resolve
from .snapshot import verify, digest, uid


class Validation(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)
        self.s = Scores(
            self.path,
            dict(
                quality=["full"],
                first_test=2018,
                years=[2015, 2026],
                bootstrap=1000,
                seed=42,
            ),
        )
        self.g = pd.DataFrame(
            dict(
                season=range(2018, 2027),
                actual=np.ones(9),
                base=np.zeros(9),
                new=np.ones(9),
            )
        )

    def test_weighting_and_correction(self):
        self.s.panel(self.g, "test", "full", "base", ["new"], ["season"])
        r = self.s.results[0]
        self.assertEqual(r["p_flip"], 2 / 512)
        self.assertEqual(r["delta"], -1)
        self.assertEqual(r["high"], -1)
        np.testing.assert_allclose(holm([0.2, 0.01, 0.011]), [0.2, 0.03, 0.03])

    def test_cohort(self):
        g = self.g.drop(columns="new")
        for bad in (
            self.g.iloc[:-1],
            self.g.assign(actual=3),
            pd.concat([self.g, self.g]),
        ):
            with self.assertRaises(ValueError):
                align(g, bad, ["season"], ["new"])
        with self.assertRaises(ValueError):
            self.s.panel(
                self.g.assign(new=np.nan), "x", "full", "new", ["base"], ["season"]
            )
        with self.assertRaises(ValueError):
            self.s.panel(
                self.g.assign(w=0), "weight", "full", "base", ["new"], ["season"], "w"
            )

    def test_clocks(self):
        d = self.g.assign(cutoff=pd.Timestamp("2024", tz="UTC"))
        for k in [
            "last_training_label",
            "label_at",
            "latest_label",
            "correction_through",
        ]:
            with self.assertRaises(ValueError):
                self.s.clock(d.assign(**{k: d.cutoff}), "test")

    def test_integrity(self):
        f = self.path / "data"
        f.write_text("a")
        m = {"files": {"data": digest(f)}}
        (self.path / "manifest.json").write_text(json.dumps(m))
        verify(self.path, uid(m))
        f.write_text("b")
        with self.assertRaises(ValueError):
            verify(self.path, uid(m))

    @patch("veteran.validation.shadow.time.time")
    def test_receipts(self, t):
        db = ledger(":memory:")
        self.addCleanup(db.close)
        t.return_value = 100
        m = {
            "fields": ["x"],
            "mean": [0.0],
            "scale": [1.0],
            "intercept": 1.0,
            "coef": [2.0],
        }
        arms = ["full", "strict"]
        model = {
            arm: {"roster": m, "with_effect": m, "trained_through": 90} for arm in arms
        }
        key = lock(db, "snapshot", {}, model)
        p = {
            "package": "p",
            "arrivals": {"a": {arm: {"x": 3} for arm in arms}},
            "known": 99,
            "cutoff": 101,
            "source_digest": "a" * 64,
        }
        for bad in [
            dict(p, cutoff=99),
            dict(p, known=102),
            dict(p, actual=1),
            dict(p, arrivals={"z": {"full": {}}}),
        ]:
            with self.assertRaises(ValueError):
                submit(db, key, bad)
        receipt, scores = submit(db, key, p)
        self.assertEqual(scores["a"]["full"]["roster"], 7.0)
        with self.assertRaises(sqlite3.IntegrityError):
            submit(db, key, p)
        with self.assertRaises(sqlite3.IntegrityError):
            db.execute("DELETE FROM package")
        labels = {"a": dict(closed=102, attempts=0, threes=0)}
        with self.assertRaises(ValueError):
            resolve(db, receipt, labels)
        t.return_value = 103
        with self.assertRaises(ValueError):
            resolve(db, receipt, {})
        resolve(db, receipt, labels)
        with self.assertRaises(sqlite3.IntegrityError):
            resolve(db, receipt, labels)
