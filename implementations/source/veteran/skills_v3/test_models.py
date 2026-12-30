import unittest
import numpy as np
import pandas as pd
from .benchmark import enrich
from .events import swaps, LINE
from .profiles import latent, contrast, STYLE


class Models(unittest.TestCase):
    def test_swaps(self):
        c = pd.DataFrame(
            dict(game_id=1, q=1, source_row=np.arange(36), points=1.0, home=True)
        )
        for i, col in enumerate(LINE):
            c[col] = i + 1
        c.loc[18:, "o1"] = 11
        c.loc[18:20, "points"] = 2
        x = swaps(c)
        self.assertEqual(len(x), 1)
        self.assertTrue(x.matched.iloc[0])
        self.assertAlmostEqual(x.effect.iloc[0], 1)
        self.assertEqual(x.placebo.iloc[0], 0)
        c.loc[18:, "d1"] = 12
        self.assertTrue(swaps(c).empty)
        c.loc[18:, "d1"] = 6
        c.loc[18:, "q"] = 2
        self.assertTrue(swaps(c).empty)

    def test_contrast(self):
        z = pd.DataFrame(
            dict(incoming=[1] * 8, outgoing=2, effect=1, placebo=-0.2, matched=True)
        )
        d = contrast(z)
        self.assertAlmostEqual(d.loc[1, "substitution"], -d.loc[2, "substitution"])
        self.assertTrue(contrast(z.iloc[:7]).substitution.isna().all())

    def test_uncertainty(self):
        ids = np.repeat(np.arange(20), np.arange(2, 22))
        w = np.full(len(ids), 50.0)
        x = pd.DataFrame(
            np.random.default_rng(3).normal(size=(len(ids), 6)),
            columns=["creation", "finish", "defense", "loss", "own3", "own_inside"],
        )
        x["on"] = w
        _, sd, _ = latent(x, ids, w)
        self.assertTrue((np.diff(sd) < 0).all())

    def test_destination_and_timing(self):
        stamp = pd.Timestamp("2020-01-01", tz="UTC")
        keys = dict(arm="strict", season=2020, snapshot=stamp)
        p = pd.DataFrame(
            [
                dict(
                    **keys,
                    player_id=1,
                    mean_fit=1,
                    latest=stamp - pd.Timedelta(days=1),
                    cross_space=1,
                    cross_speed=0,
                    **{"coef_" + k: 1 for k in STYLE},
                )
            ]
        )
        g = pd.DataFrame(dict(**keys, player_id=1, team_id=[1, 2]))
        t = pd.DataFrame(
            dict(**keys, team_id=[1, 2], volume=[200, 100], **{k: 1 for k in STYLE})
        )
        z = enrich(g, p, t)
        self.assertEqual(z.scheme.iloc[0], 10)
        self.assertTrue(np.isnan(z.scheme.iloc[1]))
        p["latest"] = stamp
        with self.assertRaises(ValueError):
            enrich(g, p, t)
