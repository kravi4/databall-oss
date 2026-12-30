import unittest
import numpy as np
import pandas as pd
from .profiles import role, zones, design
from .benchmark import fit
from .measurement import attention


class TestMetrics(unittest.TestCase):
    def test_exclusive(self):
        e = pd.DataFrame(
            dict(three=[True, False, True, False], rim=[True, True, False, False])
        )
        three, rim = zones(e)
        self.assertFalse((three & rim).any())
        self.assertEqual((three.sum(), rim.sum()), (2, 1))

    def test_design(self):
        x = design(
            np.arange(10).reshape(1, 10), 10, np.array([1]), np.array([1])
        ).toarray()[0]
        self.assertEqual(x[1], 0)
        self.assertEqual(x[21], 1)
        self.assertEqual(x[:10].sum(), 4)
        self.assertEqual(x[10:20].sum(), -5)

    def test_support_and_slope(self):
        g = pd.DataFrame(
            dict(
                player_id=[1, 1],
                shots=[20, 50],
                points=[20, 75],
                on=[100, 100],
                peer_three=[0, 40],
                threes=0,
                assisted_three=0,
                made_three=0,
                rim=0,
            )
        )
        vals = role(g).loc[1]
        self.assertAlmostEqual(vals.portability, -0.3)
        self.assertAlmostEqual(
            vals.elasticity,
            10
            * (0.2 * 20 + 0.5 * 75 - 29 * 95 / 70)
            / (0.04 * 20 + 0.25 * 50 - 29**2 / 70 + 5),
        )
        g["peer_three"] = 0
        g["shots"] = 40
        self.assertTrue(role(g)[["elasticity", "portability"]].isna().all().all())

    def test_attention_floor(self):
        g = pd.DataFrame(
            dict(player_id=[1, 2], attention=[249, 125], offball=[249, 250])
        )
        self.assertEqual(attention(g).to_dict(), {2: 0.5})

    def test_cold_start_release_and_late_labels(self):
        n = 40
        year = np.repeat([2018, 2019], n)
        g = pd.DataFrame(
            dict(
                season=year,
                base=2.0,
                actual=np.arange(2 * n, dtype=float),
                x=np.arange(2 * n, dtype=float),
                released=False,
                cutoff=pd.to_datetime(year.astype(str), utc=True),
            )
        )
        g["label_at"] = g.cutoff + pd.Timedelta(days=20)
        g.loc[0, "label_at"] = g.cutoff.iloc[-1]
        g.loc[41, "released"] = True
        g.loc[42, "x"] = np.nan

        def estimate():
            return fit(g, ["x"], "base", dict(min_train=30, regularization=1))

        p, used, clock = estimate()
        self.assertEqual(used.sum(), 38)
        self.assertTrue((p[~used] == 2).all())
        self.assertTrue((clock[used] < g.cutoff[used]).all())
        g.loc[[0, *range(n, 2 * n)], "actual"] = -1000.0
        np.testing.assert_array_equal(estimate()[0], p)
        g["x"] = 1.0
        self.assertFalse(estimate()[1].any())
