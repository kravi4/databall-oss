import unittest
import numpy as np
import pandas as pd
from .base import B, OUT, V6, TEAM
from .states import transition, inverse
from .risk import distribution
from .routing import capped


class Units(unittest.TestCase):
    def test_transition(self):
        m, p = transition(None, pd.Index([1, 3]))
        np.testing.assert_allclose(p, np.eye(4) / 2500)
        m[:, 0] = [1, 2, 3, 4]
        z, q = transition((pd.Index([1, 3]), m, p), pd.Index([3, 4]))
        np.testing.assert_allclose(z[:, 0], [1.56, 0, 3.12, 0])
        np.testing.assert_allclose(p, q)

    def test_inverse(self):
        a = np.array([[2.0, 1.0], [1.0, 3.0]])
        np.testing.assert_allclose(inverse(a) @ a, np.eye(2), atol=1e-12)

    def test_water(self):
        v = capped([70, 10, 0, 10], 80)
        np.testing.assert_allclose(v, [48, 16, 0, 16])

    def test_distribution(self):
        x = np.array([1.0, -5.0, 6.0])
        w = np.array([0.5, 0.04, 0.46])
        r = distribution(x, w, 0.7)
        self.assertAlmostEqual(
            r[0], w @ abs(x - 0.7) - 0.5 * w @ abs(x[:, None] - x) @ w
        )
        self.assertAlmostEqual(r[7], -1.4)
        self.assertTrue(np.all(np.diff(r[-7:]) >= 0))


@unittest.skipUnless((B / "routing_cases.parquet").exists(), "replay required")
class Archive(unittest.TestCase):
    def test_coverage(self):
        self.assertEqual(len(list((B / "cases").glob("*.parquet"))), 79)
        self.assertEqual(len(pd.read_csv(B / "primary.csv")), 63)
        self.assertEqual(len(pd.read_csv(B / "metric_tests.csv")), 504)
        self.assertEqual(pd.read_csv(B / "clocks.csv").invalid.sum(), 0)
        self.assertEqual(len(list(OUT.glob("filter*.npz"))), 22)

    def test_clock(self):
        for f in (B / "cases").glob("*.parquet"):
            g = pd.read_parquet(
                f,
                columns=[
                    "actual",
                    "case_id",
                    "cutoff",
                    "v7_through",
                    "v7_used",
                    "season",
                ],
            )
            a = pd.read_parquet(V6 / "cases" / f.name, columns=["case_id", "actual"])
            pd.testing.assert_frame_equal(g[["case_id", "actual"]], a)
            self.assertFalse(g[g.season == 2018].v7_used.any())
            self.assertTrue(
                (g.loc[g.v7_used, "v7_through"] < g.loc[g.v7_used, "cutoff"]).all()
            )

    def test_risk(self):
        g = pd.read_parquet(B / "risk.parquet")
        self.assertTrue((g.through < g.cutoff).all())
        self.assertTrue((g.ess >= 0.9999).all())
        self.assertTrue(g.positive.between(0, 1).all())
        self.assertTrue(
            (
                g.groupby(["target", "panel", "season", "rid"]).method.nunique() == 4
            ).all()
        )

    def test_decisions(self):
        g = pd.read_csv(B / "decisions.csv")
        self.assertEqual(len(g), 40)
        self.assertTrue((g.flagged + g.abstain == g.n).all())
        self.assertTrue(g.loc[g.flagged == 0, "mean_label"].isna().all())
        for _, f in g.groupby(["panel", "method"]):
            self.assertTrue(f.sort_values("penalty").flagged.is_monotonic_decreasing)

    def test_allocations(self):
        g = pd.read_parquet(B / "routing_cases.parquet")
        x = g[g.arrival.eq(True)]
        self.assertEqual((x.arm == "strict").sum(), 1667)
        np.testing.assert_allclose(x.balanced, x.anchor)
        np.testing.assert_allclose(
            g[g.feasible].groupby(TEAM).balanced.sum(), 240, atol=1e-5
        )
        self.assertLessEqual(g.balanced.max(), 48.0001)

    def test_selection(self):
        d = pd.read_csv(B / "selection.csv")
        self.assertTrue(
            (
                pd.to_datetime(d.through, utc=True) < pd.to_datetime(d.cutoff, utc=True)
            ).all()
        )
