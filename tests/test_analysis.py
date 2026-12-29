import io
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from databall.analyst import compare
from databall.lineups import LINEUPS, rapm, validate
from databall.synthetic import generate

SAMPLE = Path(__file__).resolve().parents[1] / "examples/synthetic.csv"


class AnalysisTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.read_csv(SAMPLE)

    def test_fixture(self):
        buf = io.StringIO()
        generate(buf)
        self.assertEqual(buf.getvalue(), SAMPLE.read_text())

    def test_accounting(self):
        r = compare(self.frame, 1, 2)
        self.assertEqual(r["games"], 16)
        self.assertEqual(r["mass_per_arm"], 157)
        self.assertAlmostEqual(r["team"]["change"],
                               r["player"]["change"] + r["rest_of_offense"]["change"], places=3)
        self.assertEqual(r, compare(self.frame.sample(frac=1, random_state=88), 1, 2))

    def test_support(self):
        for pair in [(1, 1), (1, 11), (1, 50)]:
            with self.assertRaises(ValueError):
                compare(self.frame, *pair)

    def test_identity(self):
        with self.assertRaises(ValueError):
            validate(pd.concat([self.frame, self.frame]))
        for key, val in [("home", 3), ("pts", -1), ("scorer", 99), ("o1", self.frame.d1[0])]:
            bad = self.frame.copy()
            bad.loc[0, key] = val
            with self.assertRaises(ValueError):
                validate(bad)

    def test_dense_oracle(self):
        data = self.frame
        design = np.zeros((len(data), 34))
        rows = np.arange(len(data))
        for i, name in enumerate(LINEUPS):
            pid = data[name].to_numpy()
            col = np.where(pid > 10, pid - 3, pid - 1)
            design[rows, col + 16 * (i >= 5)] = 1 if i < 5 else -1
        design[:, -2] = 1
        design[:, -1] = data.home
        penalty = np.diag([2500.] * 32 + [0., 0.])
        expected = np.linalg.solve(design.T @ design + penalty, design.T @ (100 * data.pts))
        fit = rapm(data)
        np.testing.assert_allclose(np.r_[fit.off, fit.defense], expected[:32], atol=1e-7)
        self.assertEqual(fit.exposure.sum(), 10 * len(data))

    def test_degenerate(self):
        with self.assertRaises(ValueError):
            rapm(self.frame.assign(home=0))
        with self.assertRaises(ValueError):
            rapm(self.frame, 0)
