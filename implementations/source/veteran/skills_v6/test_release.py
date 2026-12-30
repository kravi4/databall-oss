import unittest
import numpy as np
import pandas as pd
import duckdb
from .base import B, OUT, frame
from .features import water, five
from .uncertainty import crps, level
from .trials import pseudo


class Methods(unittest.TestCase):
    def test_capacity(self):
        w = water([200, 30, 15, 8, 5, 2, 0])
        self.assertAlmostEqual(w.sum(), 240)
        self.assertEqual(w.max(), 48)
        self.assertEqual(w[-1], 0)
        for u in [0.01, 0.25, 0.78, 0.99]:
            x = five(w, u)
            self.assertEqual(len(set(x)), 5)
            self.assertLess(x.max(), 6)

    def test_crps(self):
        a = np.array([-1.0, 0.5, 2.0, 4.0])
        for v in [-3, 0, 3, 5]:
            self.assertAlmostEqual(
                crps(a, np.array([v]))[0],
                abs(a - v).mean() - 0.5 * abs(a[:, None] - a).mean(),
            )
        self.assertEqual(level(a, 0.2), 4)

    def test_aipw(self):
        a = np.tile([0.0, 1.0], 100)
        self.assertAlmostEqual(pseudo(a * 2, a, 0.5, 0, 0).mean(), 2)
        self.assertAlmostEqual(pseudo(a * 2, a, 0.2, 0, 2).mean(), 2)
        self.assertAlmostEqual(pseudo(0 * a, a, 0.5, 1, 1).mean(), 0)

    def test_accounting(self):
        rewards = np.array([0, 1, 1])
        values = np.array([0.9, 1.6, 0.8, 0])
        self.assertAlmostEqual(
            (rewards + np.diff(values)).sum(), rewards.sum() - values[0]
        )


@unittest.skipUnless(
    (B / "intervals.parquet").exists(), "build historical artifacts first"
)
class Replay(unittest.TestCase):
    def test_history(self):
        a = pd.read_csv(OUT / "coverage.csv")
        self.assertEqual(a.season.nunique(), 12)
        self.assertEqual(
            a.groupby("arm").possessions.sum().tolist(), [2864246, 2358126]
        )
        self.assertEqual(len(list((B / "cases").glob("*.parquet"))), 79)
        self.assertEqual(pd.read_csv(B / "clocks.csv").invalid.sum(), 0)
        x = pd.read_csv(B / "selection.csv")
        self.assertTrue(
            (
                pd.to_datetime(x.through, utc=True) < pd.to_datetime(x.cutoff, utc=True)
            ).all()
        )

    def test_primary(self):
        a = pd.read_csv(B / "primary.csv")
        self.assertEqual(len(a), 54)
        self.assertTrue((a.seasons == 9).all())
        self.assertTrue((a.adjusted >= a.p_flip).all())
        self.assertEqual(len(pd.read_csv(B / "metric_tests.csv")), 576)

    def test_official(self):
        a = pd.read_parquet(B / "official.parquet")
        self.assertTrue(a.pts.eq(a.official_adjusted).all())
        self.assertEqual(len(a), 28878)

    def test_intervals(self):
        d = duckdb.connect()
        self.assertEqual(
            d.execute(
                f"""select count(*) from '{B}/intervals.parquet' where through>=cutoff or not(lo95<=lo90 and lo90<=lo80 and lo80<=lo50 and lo50<=point and point<=hi50 and hi50<=hi80 and hi80<=hi90 and hi90<=hi95 and p5<=p10 and p10<=p25 and p25<=p50 and p50<=p75 and p75<=p90 and p90<=p95 and positive between 0 and 1)"""
            ).fetchone()[0],
            0,
        )

    def test_exposures(self):
        s = frame("skills")
        self.assertTrue(s.reliability.between(0, 1).all())
        self.assertTrue((s.through.dt.year < s.season).all())
        self.assertTrue((s.se100 > 0).all())
        for arm in ["full", "strict"]:
            a = frame("risk_" + arm)
            self.assertTrue(
                (
                    (a.trained < a.cutoff)
                    & (a.through < a.cutoff)
                    & (a.label_at > a.cutoff)
                    & a.prop.between(0, 1)
                ).all()
            )

    def test_minutes(self):
        m = pd.read_parquet(B / "minutes.parquet")
        w = m.groupby(["season", "team_id", "move_date", "arm", "side"])["mean"].sum()
        self.assertTrue(np.allclose(w, 240))
        self.assertTrue(m["mean"].between(0, 48.0001).all())
        a = frame("lineups")[[f"o{i}" for i in range(1, 6)]].to_numpy()
        self.assertTrue((np.diff(np.sort(a), axis=1) > 0).all())

    def test_factual(self):
        d = pd.read_parquet(B / "destinations.parquet")
        self.assertTrue((d.groupby("rid").size() == 30).all())
        self.assertTrue((d.groupby("rid").factual.sum() == 1).all())
        self.assertTrue(d.factual.eq(d.observed_pra.notna()).all())
        self.assertTrue((d.last_train < d.cutoff).all())
        self.assertTrue(np.allclose(d.groupby("rid").lift.mean(), 0))

    def test_confounding(self):
        a = pd.read_csv(B / "synthetic.csv").groupby("hidden").null_effect.mean()
        self.assertLess(abs(a.iloc[0]), 0.1)
        self.assertGreater(abs(a.iloc[-1]), 0.5)

    def test_risk(self):
        a = pd.read_parquet(B / "conditional_risk.parquet")
        self.assertTrue((a.trained < a.cutoff).all())
        self.assertTrue(a.positive.between(0, 1).all())
        self.assertTrue(
            (a.groupby(["season", "rid", "target", "model"]).size() == 2).all()
        )
        self.assertEqual(len(pd.read_csv(B / "risk_tests.csv")), 24)
