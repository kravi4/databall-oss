import sqlite3
import time
import unittest
import numpy as np
import pandas as pd
from veteran.validation.shadow import ledger, lock
from .impact import solve_map
from .forecast import nested
from .state import DIM, predict, update
from .shadow import record, resolve


class Models(unittest.TestCase):
    def test_filter(self):
        x = np.zeros((2, len(DIM)))
        v = np.ones_like(x)
        m, s = update(x, v, np.ones_like(x), np.array([0.0, 50.0]))
        np.testing.assert_allclose(m[0], 0.0)
        self.assertTrue((m[1] > 0).all() and (s[1] < s[0]).all())
        m, s = predict(x, v, np.zeros(2), np.array([26.0, 26.0]), np.array([0.0, 1.0]))
        self.assertTrue(m[1, 0] < m[0, 0] and (s[1] > s[0]).all())

    def test_prior(self):
        g = np.diag([0.0, 2.0, 4.0, 4.0])
        x = solve_map(g, np.zeros(4), np.ones((2, 1)), 2.0)
        np.testing.assert_allclose(x[:, 0], [1, 0.5])

    def test_outer_labels(self):
        dt = pd.to_datetime(["2019", "2020", "2021", "2022"], utc=True)
        g = pd.DataFrame(
            dict(
                cutoff=dt,
                season=dt.year,
                label_at=dt + pd.Timedelta(days=30),
                actual=[2.0, 2.0, 2.0, 2.0],
            )
        )
        g.loc[2, "label_at"] = dt[-1]
        opts = {
            k: (np.full(4, v), np.ones(4, bool), pd.Series(dt))
            for k, v in [("joint@1.0", 0.0), ("alternative", 2.0)]
        }

        def pick():
            return nested(
                g, opts, "rmse", None, dict(first_test=2018, minimum_inner_seasons=2)
            )[0][0]

        expected = pick()
        g.loc[2:, "actual"] = -99
        np.testing.assert_allclose(pick(), expected)
        np.testing.assert_allclose(expected, [0, 0, 2, 2])

    def test_shadow(self):
        db = ledger(":memory:")
        study = lock(
            db,
            "test",
            {"through": 0},
            {"pca": dict(fields=["x"], center=[0], sd=[1], coef=[1])},
        )
        now = int(time.time())
        x = dict(rapm=1.0, x=2.0)
        with self.assertRaises(ValueError):
            record(db, study, "late", now, now - 1, x)
        receipt = record(db, study, "valid", now, now + 600, x)
        with self.assertRaises(ValueError):
            resolve(db, receipt, now, 1.0)
        with self.assertRaises(sqlite3.IntegrityError):
            record(db, study, "valid", now, now + 600, x)
        with self.assertRaises(sqlite3.IntegrityError):
            db.execute("delete from package")
        db.close()
