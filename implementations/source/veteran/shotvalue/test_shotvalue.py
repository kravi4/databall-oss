import unittest
import numpy as np
import pandas as pd
import duckdb
from . import CACHE, OUT, PRIOR, KEY
from .attention import assignments, END
from .quality import Memory
from .profiles import GRAV


def read(name):
    return pd.read_csv(OUT / (name + ".csv"))


class ShotTest(unittest.TestCase):
    def test_attention_mass(self):
        d = np.full((2, 5, 5), 10.0)
        d[0, 0, 1] = 1
        share = assignments(d)
        np.testing.assert_allclose(share.sum(2), 1)
        np.testing.assert_allclose(share.sum((1, 2)), 5)
        self.assertGreater(share[0, 0, 1], share[0, 0, 0])
        np.testing.assert_allclose(share[1], 0.2)
        a = read("measured_gravity")
        keys = ["player_id", "arm"]
        z = read("gravity_zones")
        self.assertEqual(set(z.zone), {"Interior", "Middle", "Perimeter"})
        pd.testing.assert_series_equal(
            z.groupby(keys).n.sum(), a.set_index(keys).n.sort_index()
        )
        # Undo zone-level shrinkage and reproduce all-distance estimates.
        raw = z.assign(mass=z.attention * (z.n + 2500)).groupby(keys).mass.sum()
        overall = a.set_index(keys).sort_index()
        np.testing.assert_allclose(
            raw / (overall.n + 2500), overall.attention, atol=3e-7
        )
        self.assertEqual(a[a.arm == "full"].n.sum() % 4, 0)
        self.assertTrue((pd.to_datetime(a.latest, utc=True) < END).all())

    def test_pending(self):
        m = Memory()

        def forecast():
            return m.predict(
                "a",
                np.array([1, 1]),
                np.array([1, 0]),
                np.array([True, False]),
                0.5,
                1,
                2,
            )

        np.testing.assert_allclose(forecast(), 0.5)
        self.assertEqual(m.tables["a"][1].sum(), 0)
        m.close()
        np.testing.assert_allclose(forecast(), 0.75)
        self.assertEqual(m.tables["a"][1].sum(), 1)

    def test_chronology(self):
        a = read("chronology")
        self.assertTrue(
            (a.train_through.isna() | (a.train_through < a.first_observation)).all()
        )
        self.assertEqual(a.train_through.isna().sum(), 2)
        v = read("coverage")
        self.assertEqual(len(v), 12)
        self.assertEqual(v.shots.sum(), 2525326)
        self.assertEqual(v.valued_possessions.sum(), 2835082)
        self.assertEqual(v.actions.sum(), 3586478)
        self.assertTrue((v.shots_linked <= v.shots).all())

    def test_value_accounting(self):
        with duckdb.connect() as d:
            d.execute("set threads=2")
            x = d.sql(f"""select count(*) filter (opening),
               max(abs(initial+created+settled-points)) filter(opening),
               min(chance) filter (shot),max(chance) filter(shot),
               countif(shot and abs(xpts-chance*if(three,3,2))>1e-10)
               from '{CACHE}/values_*.parquet'""").fetchall()[0]
        self.assertEqual(x[0], 2 * 2835082)
        self.assertLess(x[1], 1e-10)
        self.assertTrue(0 < x[2] < x[3] < 1)
        self.assertEqual(x[4], 0)
        cards = read("cards")
        np.testing.assert_allclose(
            cards.creation,
            cards.shot_choice + cards.line_gain + cards.turnover_loss,
            atol=3e-6,
        )
        self.assertEqual(cards[GRAV][cards.season == 2015].abs().sum().sum(), 0)

    def test_support(self):
        pairs = read("context_pairs")
        self.assertTrue((pairs.shooter != pairs.peer).all())
        self.assertTrue((pairs.after_min - pairs.before_min).abs().ge(4.9999).all())
        self.assertTrue(
            (pairs[["shared_early", "shared_other", "shared_repeat"]] >= 0).all().all()
        )
        s = read("sportvu_test")
        self.assertTrue(s[s.arm == "full"].attempts.eq(11438).all())
        self.assertTrue(s[s.arm == "strict"].attempts.eq(9557).all())
        a = read("sportvu_shots")
        self.assertFalse(a.duplicated(["arm", "game_id", "action_id"]).any())
        self.assertTrue(a.plus_gravity.between(0, 1).all())
        np.testing.assert_allclose(
            a.plus_quality * a.shot_value, a.expected_points, atol=3e-7
        )

    def test_scorecard(self):
        s = read("scorecard")
        self.assertEqual(len(s), 3 * 30 + 2 * 4 * 10)
        self.assertFalse(s.duplicated(["panel", "metric", "candidate"]).any())
        self.assertTrue(s.seasons.eq(9).all())
        self.assertTrue(s.groupby(["panel", "metric"]).reference.nunique().eq(1).all())
        np.testing.assert_allclose(s.rmse - s.base_rmse, s.delta, atol=2e-8)
        self.assertTrue(s.loc[s.metric == "net_rating", "cases"].eq(743).all())
        self.assertTrue(s.loc[s.metric != "net_rating", "cases"].eq(2269).all())

    def test_benchmarks(self):
        a = read("team_forecasts")
        self.assertEqual(len(a), 2229)
        self.assertTrue((a.trained < a.cutoff).all())
        self.assertTrue((a.latest < a.snapshot).all())
        self.assertTrue((a.snapshot < a.cutoff).all())
        self.assertTrue(a.groupby("panel").size().eq(743).all())
        self.assertTrue(a.groupby("panel").season.nunique().eq(9).all())
        ids = KEY + ["panel"]
        self.assertFalse(a.duplicated(ids).any())
        b = read("league_forecasts")
        f = pd.read_csv(PRIOR / "results/league_team_forecasts.csv")
        self.assertEqual(len(b), len(f))
        for col in ["actual", "draft", "lottery_model", "league"]:
            np.testing.assert_allclose(
                f.set_index(ids).sort_index()[col],
                b.set_index(ids).sort_index()[col],
                atol=2e-6,
            )
        p = read("player_forecasts")
        self.assertEqual(len(p), 4538)
        self.assertTrue((p.trained < p.cutoff).all())
        u = read("peer_forecasts")
        self.assertTrue((u.trained < u.cutoff).all())
        self.assertTrue(u.groupby(["arm", "metric"]).size().eq(1460).all())


if __name__ == "__main__":
    unittest.main()
