import unittest
import torch
import pandas as pd
import numpy as np
from .model import Lineup, SKILLS, pair
from .roster import draw
from .benchmark import fit, PLAN


class Tests(unittest.TestCase):
    def test_invariance(self):
        torch.manual_seed(19)
        x = torch.randn(5, 5, len(SKILLS))
        m = Lineup()
        self.assertEqual(tuple(m(x).shape), (5, 5, 2))
        torch.testing.assert_close(m(x), m(x[:, [2, 4, 1, 0, 3]]))

    def test_pairs(self):
        x = torch.randn(4, 5, len(SKILLS))
        expected = (
            sum(x[:, i, 6] * x[:, j, 10] for i in range(5) for j in range(5) if i != j)
            / 20
        )
        torch.testing.assert_close(pair(x)[:, 0], expected)

    def test_draw(self):
        z = np.random.default_rng(15).gumbel(size=(50, 7))
        w = np.arange(7)
        a = draw(w, z)
        np.testing.assert_array_equal(a, draw(w, z))
        self.assertTrue((a > 0).all() and (np.diff(np.sort(a), axis=1) > 0).all())

    def test_clock(self):
        g = pd.DataFrame(
            dict(
                season=[2018] * 32 + [2019] * 2,
                actual=np.arange(34),
                x=np.arange(34),
                base=0.0,
                released=False,
            )
        )
        g["cutoff"] = pd.to_datetime(g.season.astype(str) + "-01-01", utc=True)
        g["label_at"] = g.cutoff + pd.Timedelta(days=10)
        g.loc[31, "label_at"] = g.cutoff.iloc[-1]
        g.loc[33, "released"] = True

        def predict():
            return fit(g, ["x"], "base", PLAN)[0]

        before = predict()
        self.assertEqual(np.flatnonzero(before).tolist(), [32])
        g.loc[31:, "actual"] = 100000
        np.testing.assert_array_equal(before, predict())
