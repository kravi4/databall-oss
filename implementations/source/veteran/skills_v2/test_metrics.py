import unittest
import numpy as np
import pandas as pd
from .profiles import hierarchical, roles
from .benchmark import enrich
from .build import measure, LINE


class TestV2(unittest.TestCase):
    def test_pool(self):
        x = np.ones((4, 1))
        b = hierarchical(
            np.array([0, 0, 1, 1]), x, np.array([1.0, 1.0, 0.0, 0.0]), np.ones(4), [2]
        )
        np.testing.assert_allclose(b.ravel(), [0.7, 0.2])

    def test_unsupported(self):
        g = pd.DataFrame(
            dict(
                player_id=[1],
                shots=0,
                points=0,
                on=20,
                peer_three=3,
                peer_fast=1,
                peer_shot=15,
                own=0,
                team=2,
                deep=0,
                three=0,
                catch=0,
                loss=0,
            )
        )
        z, _ = roles(g)
        self.assertTrue(z[["portability", "elasticity"]].isna().all().all())

    def test_destination(self):
        t = pd.Timestamp("2022-01-01", tz="UTC")
        keys = dict(arm="full", season=2022, snapshot=t)
        g = pd.DataFrame(dict(**keys, player_id=1, team_id=[2, 3, 4]))
        p = pd.DataFrame(
            [
                dict(
                    **keys,
                    player_id=1,
                    latest=t - pd.Timedelta(days=1),
                    portability=0.4,
                    spacing_beta=2,
                    speed_beta=-1,
                    gravity=1,
                    opportunity=0,
                    redistribution=0,
                    elasticity=0,
                )
            ]
        )
        s = pd.DataFrame(
            dict(
                **keys,
                team_id=[2, 3, 4],
                space=[1, 0, 0],
                speed=[0, 1, 0],
                exposure=[201, 201, 100],
            )
        )
        values = enrich(g, p, s)
        np.testing.assert_allclose(values.portability, [2.4, -0.6, np.nan])
        p["latest"] = t
        with self.assertRaises(ValueError):
            enrich(g, p, s)

    def test_point_in_time(self):
        t = pd.Timestamp("2021-01-02", tz="UTC")
        a = pd.DataFrame(
            dict(
                team=1,
                opponent_id=2,
                origin="other",
                quality=np.tile([0.0, 1.0], 101),
                shot=True,
                premium=False,
                home=True,
                actor=1,
                available_at=t - pd.Timedelta(days=1),
                **{k: i + 1 for i, k in enumerate(LINE)},
            )
        )
        a.loc[201, "available_at"] = t
        z = next(measure(a, [t]))
        a.loc[201, "quality"] = 800
        pd.testing.assert_frame_equal(z, next(measure(a, [t])))
        self.assertEqual(z.def_n.sum(), 201 * 5)
        self.assertEqual(z.peer_n.sum(), 201 * 4)


class TestVersionIsolation(unittest.TestCase):
    def test_individual_predictions_do_not_overwrite_joint_inputs(self):
        from unittest.mock import patch, Mock
        from veteran.skills.benchmark import compare, NAMES

        x = pd.DataFrame(
            dict(
                season=[2018],
                cutoff=[pd.Timestamp("2018-01-01")],
                ref=[7.0],
                **{k: [1.0] for k in NAMES},
            )
        )
        a = Mock()

        def probe(frame, cols, *args):
            np.testing.assert_array_equal(frame[NAMES], np.ones((1, 5)))
            return np.array([7.0]), np.array([False]), pd.Series([pd.NaT])

        with patch("veteran.skills.benchmark.fit", side_effect=probe):
            compare(a, x, "wins", "strict", "ref", ["season"], "rmse", None)


class TestLearner(unittest.TestCase):
    def test_matches_frozen_fit(self):
        from veteran.skills.benchmark import fit as archived
        from .learner import fit

        rng = np.random.default_rng(48)
        years = np.repeat(np.arange(2018, 2027), 60)
        g = pd.DataFrame(
            rng.normal(size=(len(years), 4)), columns=["a", "b", "actual", "base"]
        )
        g["season"] = years
        g["released"] = g.index % 17 == 0
        g["cutoff"] = pd.to_datetime(years.astype(str), utc=True)
        g["label_at"] = g.cutoff + pd.to_timedelta(
            rng.integers(10, 600, len(g)), unit="D"
        )
        g["w"] = rng.integers(1, 60, len(g))
        g.loc[::8, "a"] = np.nan
        g.loc[::5, "b"] = np.nan
        plan = dict(seed=4180, min_train=30, regularization=1)
        for weight in [None, "w"]:
            for shuffle in [False, True]:
                args = (g, ["a", "b"], "base", plan, weight, shuffle)
                x, u, t = archived(*args)
                y, v, s = fit(*args)
                np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)
                np.testing.assert_array_equal(u, v)
                pd.testing.assert_series_equal(t, s)
