import unittest
import numpy as np
import pandas as pd
from examples import fixture
from run import run
from portable import player as p, teammates as b, motion as m


class PublicTests(unittest.TestCase):
    def test_clock(self):
        g = fixture("forecast")
        a = run("forecast", g)
        self.assertEqual(a.updated.sum(), 5)
        g.loc[g.season == 2021, "actual"] += 100
        np.testing.assert_allclose(a.forecast, run("forecast", g).forecast)

    def test_history(self):
        r = run("history", fixture("history")).iloc[0]
        self.assertEqual(r.gain, 0.5)
        self.assertEqual(r.difference, -1)

    def test_shots(self):
        g = fixture("shots")
        self.assertEqual(run("shots", g).shape, (2, 9))
        g.loc[0, "prior"] = 0
        with self.assertRaises(ValueError):
            run("shots", g)

    def test_displacement(self):
        g = fixture("collective")
        r = run("collective", g).iloc[0]
        self.assertEqual((r.total, r.rec, r.peers, r.offset), (0, 5, -5, True))
        with self.assertRaises(ValueError):
            run("collective", pd.concat([g, g]))

    def test_tracking(self):
        g = fixture("tracking")
        r = run("tracking", g).iloc[0]
        self.assertTrue(r.pair and not r.all_ten)
        with self.assertRaises(ValueError):
            run("tracking", g.iloc[1:])

    def test_risk(self):
        x = np.arange(10.0)
        self.assertAlmostEqual(p.distribution(x, np.ones(10), 5)[8], 10)
        self.assertTrue((p.gaussian(x[:, None], x, x[:, None])[1] > 0).all())
        a = pd.DataFrame(dict(key=[1, 2], y=[1, 0]))
        np.testing.assert_allclose(p.smooth(a, a, ["key"], "y", 0.5, 1), [0.75, 0.25])

    def test_roster(self):
        x = np.full((1, 8), 20.0)
        self.assertAlmostEqual(p.normalize(x).sum(), 240, places=5)
        self.assertAlmostEqual(p.allocate(x, x > 0, x / 20).sum(), 240)
        g = pd.DataFrame(
            dict(
                trade_id=[1, 2],
                player_id=[1, 2],
                forecast=[1, 3],
                actual=[0, 4],
                cost=[1, 1],
            )
        )
        self.assertEqual(next(p.frontier(g, np.zeros((60, 2)), 1))[3], 3)

    def test_strength(self):
        g = pd.DataFrame(
            dict(
                arm="S",
                team=np.arange(30),
                home=np.arange(30) % 2,
                game_id=np.arange(30) // 2,
                closed=pd.Timestamp("2021-02-02"),
                rate=1.0,
                n=100,
            )
        )
        monitor = (
            g[["arm", "game_id"]]
            .drop_duplicates()
            .assign(day=pd.Timestamp("2021-02-01"))
        )
        np.testing.assert_allclose(p.state(g, monitor).O, 0)
        a = fixture("history")
        self.assertEqual(
            p.compare(a, "season", "actual", "control", "candidate")[2:4], [4, 1]
        )

    def test_rates(self):
        self.assertTrue(b.support(200, 200, 10, 10, 8, 8))
        a = np.ones((1, len(b.cols)))
        a[0, 0] = 100
        self.assertEqual(b.metrics(a)["B01"][0], 1)
        np.testing.assert_allclose(b.by(np.array([0.01, 0.4])), [0.03, 0.6])
        self.assertEqual(
            b.count(pd.DataFrame(dict(season=[2020], hit=[1]))).loc[2020, "sum"], 1
        )

    def test_identity(self):
        f = [{"p": [("X", "track", 1, 2)]}] * 12
        label = [{"true": {"X": [1, 2]}}] * 12
        self.assertEqual(
            m.scores(m.m(f), label, [{"ids": ["X"], "indices": range(12)}], 0, 0)[:2],
            (1, 12),
        )

    def test_projection(self):
        h = np.append(np.eye(3).ravel(), 0).reshape(1, 1, 10)
        points = np.array([[[[23.0, 41.0]]]])
        np.testing.assert_allclose(m.inverse(h, points), points)
        x = np.array([[[[0.0, 0.0]], [[2.0, 2.0]]]])
        np.testing.assert_allclose(m.fill(x, np.array([0, 100]), np.array([50]))[0], 1)
