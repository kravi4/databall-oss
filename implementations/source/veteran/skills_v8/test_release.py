import unittest
import json
import numpy as np
import pandas as pd
from .base import B, PLAN, TEAM, read, V7, digest
from .rotation import project, lineups
from .states import prior
from .risk import score, gaussian
from veteran.skills_v6.trials import pseudo
from veteran.validation.score import holm


class Unit(unittest.TestCase):
    def test_transition(self):
        m, c = prior(
            pd.Index([8, 2]),
            (pd.Index([2]), np.ones((2, 1)), np.eye(2) / 5000, np.array([0.0])),
            0.65,
        )
        np.testing.assert_allclose(m.ravel(), [0, 0.65, 0, 0.65])
        self.assertTrue((np.linalg.eigvalsh(c) > 0).all())
        self.assertAlmostEqual(c[1, 1], (1 - 0.65**2 / 2) / 2500)

    def test_crps(self):
        x = np.array([3, -2, 1, 0])
        w = np.array([0.04, 0.06, 0.7, 0.2])
        r = score(x, w, 1, np.random.default_rng(1))
        self.assertAlmostEqual(
            r["crps"], w @ abs(x - 1) - 0.5 * w @ abs(x[:, None] - x) @ w
        )
        self.assertAlmostEqual(r["tail"], -1.2)

    def test_feasible(self):
        rng = np.random.default_rng(471)
        for n in range(5, 21):
            z = rng.normal(20, 25, n)
            m = project(z, np.ones(n, bool))
            a = np.zeros(n)
            for idx, t in lineups(m):
                a[idx] += t
            np.testing.assert_allclose(m, a, atol=1e-6)
            free = (m > 0) & (m < 48)
            if free.any():
                self.assertLess(np.ptp((m - z)[free]), 1e-6)

    def test_gaussian(self):
        rng = np.random.default_rng(41)
        x = rng.normal(size=(5000, 1))
        y = 2 * x[:, 0] + rng.normal(size=len(x))
        m, s = gaussian(x, y, np.array([[-1.0], [1.0]]))
        np.testing.assert_allclose(m, [-2, 2], atol=0.25)
        self.assertTrue(np.min(s) > 0)

    def test_aipw(self):
        a = np.tile([0, 1], 100)
        self.assertAlmostEqual(pseudo(2 + 3 * a, a, 0.5, 0, 1).mean(), 3)


class Replay(unittest.TestCase):
    def test_identity(self):
        self.assertEqual(PLAN, json.loads((B / "lock.json").read_text()))
        self.assertEqual(PLAN["parent"], digest(V7 / "release.json"))
        self.assertEqual(len(list((B / "cases").glob("*.parquet"))), 79)
        self.assertEqual(len(pd.read_csv(B / "primary.csv")), 72)
        self.assertEqual(len(pd.read_csv(B / "metric_tests.csv")), 396)

    def test_time(self):
        for p in (B / "cases").glob("*.parquet"):
            a = pd.read_parquet(
                p,
                columns=[
                    "cutoff",
                    "v8_through",
                    "label_at",
                    "season",
                    "snapshot",
                    "v8_used",
                ],
            )
            self.assertTrue(
                (a.cutoff < a.label_at).all() and (a.snapshot <= a.cutoff).all()
            )
            self.assertTrue((a.v8_through.isna() | (a.v8_through < a.cutoff)).all())
            self.assertFalse(a.v8_used[a.season == 2018].any())

    def test_budget(self):
        a = read("rotations")
        u = read("units")
        self.assertTrue(a.budget.between(0, 48.00001).all())
        np.testing.assert_allclose(a.groupby(TEAM).budget.sum(), 240, atol=0.00001)
        np.testing.assert_allclose(u.groupby(TEAM).duration.sum(), 48, atol=0.00001)
        q = u.melt(id_vars=TEAM + ["duration"], value_name="player_id")
        b = (
            q.groupby(TEAM + ["player_id"])
            .duration.sum()
            .reindex(a.set_index(TEAM + ["player_id"]).index)
            .fillna(0)
        )
        np.testing.assert_allclose(b, a.budget, atol=0.00001)
        np.testing.assert_allclose(
            a[a.season == 2018].anchor, a[a.season == 2018].budget
        )

    def test_screen(self):
        d = pd.read_csv(B / "screen.csv").query(
            "panel=='strict' and method=='local' and flag==True"
        )
        self.assertEqual((d.n.iloc[0], d.failed.iloc[0]), (166, 119))

    def test_focused(self):
        d = pd.read_csv(B / "focused.csv")
        self.assertEqual(list(d.n), [1675, 1667, 938])
        np.testing.assert_allclose(holm(d.p_flip), d.holm3)

    def test_probability(self):
        d = read("risk")
        self.assertTrue((d.through < d.cutoff).all())
        self.assertTrue(d.positive.between(0, 1).all() and (d.crps >= -1e-9).all())
        self.assertTrue(
            (
                d.groupby(["target", "panel", "season", "rid"]).method.nunique() == 7
            ).all()
        )
        self.assertTrue(
            (
                np.diff(d[["width50", "width80", "width90", "width95"]], axis=1) >= 0
            ).all()
        )

    def test_eligibility(self):
        t = read("trial_cases")
        self.assertTrue((t.trained < t.cutoff).all() and (t.cutoff < t.label_at).all())
        self.assertEqual(t.query("model=='ability' and arm=='strict'").move.sum(), 958)
