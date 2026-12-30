import unittest
import pandas as pd
import numpy as np
from .base import B, TEAM, read, L, prior, PLAN
from .defense import fit
from .features import filtered
from .matchups import decompose, transport
from .rotation import project, lineups


class Research(unittest.TestCase):
    def test_defensive_orientation(self):
        rng = np.random.default_rng(101)
        h = pd.DataFrame(
            np.array([rng.permutation(16)[:10] for _ in range(10000)]), columns=L
        )
        y = 1.2 - 0.5 * h[L[5:]].eq(0).any(axis=1).values
        for k in ["points", "rim", "three", "line", "giveaway", "repeatshot", "setup"]:
            h[k] = y
        ids, b, _ = fit(h)
        self.assertEqual(ids[np.argmin(b[len(ids) :, 0])], 0)
        self.assertLess(b[len(ids), 0], -0.15)

    def test_transport(self):
        a = np.array([[0.1, 0.2, 0.3, 0.4, 0.5]])
        p = transport(a, a)
        np.testing.assert_allclose(p.sum(2), 1)
        np.testing.assert_allclose(p.sum(1), 1, atol=0.0001)
        self.assertGreater(p[0, 0, 0], p[0, 0, -1])

    def test_shapley(self):
        def v(a):
            return np.array([a])

        s, c = decompose(
            v([0.4, 0, 0.6]),
            v([0.65, 0.4, 0.34]),
            v([0.32, 0, 0.68]),
            v([0.65, 0.4, 0.34]),
        )
        self.assertAlmostEqual(s[0], -0.0224)
        self.assertEqual(c[0], 0)

    def test_filter(self):
        f = prior("observed").head(500).copy()
        f = (
            f[f.player_id == f.player_id.iloc[0]]
            .sort_values("game_date")
            .reset_index(drop=True)
        )
        h = filtered(f)[1]
        f.loc[len(f) - 1, "minutes"] = 0
        np.testing.assert_allclose(h.forecast, filtered(f)[1].forecast)

    def test_minutes(self):
        v = project(np.arange(8.0) * 8, np.r_[False, np.ones(7, bool)])
        self.assertEqual(v[0], 0)
        self.assertAlmostEqual(sum(x for _, x in lineups(v)), 48, places=6)
        u = read("units")
        self.assertTrue(u[["a", "b", "c", "d", "e"]].nunique(axis=1).eq(5).all())
        np.testing.assert_allclose(u.groupby(TEAM).duration.sum(), 48, atol=1e-6)
        g = read("rotations").groupby(TEAM)
        np.testing.assert_allclose(g.balanced.sum() + g.spare.first(), 240, atol=1e-6)

    def test_reconciliation(self):
        z = read("ledger")
        self.assertEqual(len(z), 28878)
        self.assertEqual(z.n.sum(), 2864246)
        np.testing.assert_allclose(z.raw + z.awards, z.pts)

    def test_markets(self):
        g = read("frontier")
        self.assertTrue((g.selected <= 2).all() and (g.cost <= g.limit10 + 1e-8).all())
        h = read("economic")
        self.assertTrue((pd.to_datetime(h.economic_through, utc=True) < h.cutoff).all())
        self.assertTrue(h.phase_logit.between(0, 1).all())
        x = h.groupby(["panel", "season"])
        self.assertTrue(x.flag.sum().eq(x.pick_phase_logit.sum()).all())

    def test_history(self):
        self.assertFalse(PLAN["promotion"])
        self.assertEqual(len(pd.read_csv(B / "primary.csv")), 90)
        self.assertEqual(len(pd.read_csv(B / "metric_tests.csv")), 540)
        self.assertFalse(pd.read_csv(B / "clocks.csv").invalid.any())
        self.assertEqual(len(list((B / "cases").glob("*.parquet"))), 79)
        self.assertEqual(len(read("insertion")), 1876)
        np.testing.assert_allclose(
            pd.read_csv(B / "hazard.csv").previous,
            pd.read_csv(B.parent.parent / "skills_v9/bench/hazard.csv").score,
        )

    def test_pregame(self):
        g = read("pregame")
        self.assertTrue(g.team_pre.notna().all())
        self.assertTrue(
            (
                g.groupby(["arm", "game_id"]).team.transform("sum")
                == g.team + g.opponent
            ).all()
        )
        self.assertTrue(g.groupby(["arm", "game_id"]).pace_pre.nunique().eq(1).all())
