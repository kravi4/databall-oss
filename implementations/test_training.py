"""Training boundary tests using only generated observations."""

import io
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from train import read, study, templates, plans, train
from train_motion import unpack, plays
from train_team import cells, fit_cells


class Training(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.plan = plans()["002"]
        self.sample = templates(self.plan)["002.csv"]

    def fit(self, g):
        data, report = study(self.plan, {"002.csv": g.copy()}, self.out)
        return pd.read_csv(io.BytesIO(data)).candidate, report["results"]

    def test_holdout(self):
        g = self.sample
        a, x = self.fit(g)
        g.loc[g.split == "test", "actual"] += 9
        b, y = self.fit(g)
        np.testing.assert_array_equal(a, b)
        self.assertNotEqual(x, y)
        g.loc[g.split == "train", "actual"] *= -1
        c, _ = self.fit(g)
        self.assertFalse(np.allclose(a, c))

    def test_invalid_tables(self):
        with self.assertRaises(ValueError):
            read(b"actual,actual\n1,2\n", self.sample)
        for c, v in [("season", 2030), ("x1", np.inf), ("case", 1)]:
            g = self.sample.copy()
            g.loc[0, c] = v
            with self.assertRaises(ValueError):
                self.fit(g)

    def test_leaked_play(self):
        g = plays().copy()
        g.loc[g.play == 16, ["x", "y"]] = g.loc[g.play == 0, ["x", "y"]].values
        with self.assertRaisesRegex(ValueError, "duplicate trajectory"):
            unpack(g)
        g.loc[0, "split"] = "test"
        with self.assertRaisesRegex(ValueError, "split play"):
            unpack(g)

    def test_arms(self):
        g = cells(68)
        g.loc[0, "n"] += 1
        with self.assertRaisesRegex(ValueError, "unmatched"):
            fit_cells(g, 68, self.out)

    def test_no_fallback(self):
        out = self.out / "run"
        with self.assertRaisesRegex(ValueError, "missing"):
            train(["002"], out, self.out)
        (self.out / "002.csv").write_text("wrong\n1\n")
        with self.assertRaisesRegex(ValueError, "incorrect columns"):
            train(["002"], out, self.out)
        self.assertFalse(out.exists())
        with self.assertRaisesRegex(ValueError, "fresh"):
            train(["002"], self.out)
