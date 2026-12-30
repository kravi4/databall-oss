import unittest
import numpy as np
import pandas as pd
from .base import B, read, TEAM, PLAN
from .risk import adjust
from .simulate import unit, draw, allocation
from .integrate import normalize


class Scientific(unittest.TestCase):
    def test_synthetic(self):
        a = np.tile([1, 0.15, 0.1, 0.4, 0.5, 0.36, 0.8, 0.24, 0], (5, 1))
        w, z = unit(a)
        y = draw(a, w, np.random.default_rng(67).random((40000, 16, 7)))
        self.assertLess(abs(z[0] - y.mean()), 0.02)
        a[:, 1] = 1
        self.assertEqual(unit(a)[1][0], 0)
        v, s = allocation(np.ones(5), a)
        np.testing.assert_allclose(v, 48)
        np.testing.assert_allclose(s, 0.2)

    def test_shrinkage(self):
        x = np.arange(10.0)
        np.testing.assert_equal(adjust(x, []), x)
        h = pd.DataFrame(dict(err=np.ones(80), sq=np.ones(80) * 10))
        np.testing.assert_allclose(adjust(x, h), x.mean() + 0.5 + (x - x.mean()) * 1.5)

    def test_clock(self):
        r = read("risk")
        self.assertTrue((r.through < r.cutoff).all())
        q = read("joint_cases")
        v = q.dropna(subset=["closed_train"])
        self.assertTrue((pd.to_datetime(v.closed_train, utc=True) < v.cutoff).all())
        np.testing.assert_allclose(v.paired - v.independent, v.cov9, atol=1e-10)
        p = read("profiles")
        self.assertTrue(
            (
                p.latest9
                < pd.to_datetime((p.season - 1).astype(str) + "-06-01", utc=True)
            ).all()
        )

    def test_budgets(self):
        a = read("actors")
        self.assertTrue(a.post.between(0, 48).all())
        np.testing.assert_allclose(a.groupby(TEAM).post.sum(), 240)
        x = read("scenario")
        self.assertEqual(len(x), 1486)
        np.testing.assert_allclose(
            x.diff_var, x.pre_var + x.post_var - 2 * x.paired_cov, atol=1e-10
        )
        self.assertLess(x.mcse.max(), 0.03)
        m = normalize(np.array([[50.0, 50, 40, 34, 22, 10, 0]]))
        self.assertEqual(m[0, -1], 0)
        self.assertAlmostEqual(m.sum(), 240, places=5)

    def test_integration(self):
        a = read("insertion")
        self.assertEqual(len(a), 1876)
        self.assertTrue((a.spread >= a.sd).all())
        self.assertTrue(np.isfinite(a.forecast).all())

    def test_primary(self):
        self.assertFalse(PLAN["promotion"])
        self.assertEqual(len(pd.read_csv(B / "primary.csv")), 81)
        self.assertEqual(len(pd.read_csv(B / "metric_tests.csv")), 468)
        self.assertEqual(len(pd.read_csv(B / "focused.csv")), 3)
        self.assertFalse(pd.read_csv(B / "clocks.csv").invalid.any())
