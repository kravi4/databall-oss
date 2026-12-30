import unittest
import sqlite3
import json
import numpy as np
from .base import B, read, pd
from .ledger import connect, verify, issue, settle
from .review import consensus, kappa, iou
from .measurement import calibrate, kalman
from .simulate import allocate


def get(k):
    return pd.read_csv(B / (k + ".csv"))


class Study(unittest.TestCase):
    def test_parent(self):
        assert get("reconcile").match.all()
        assert len(get("primary")) == 108 and not get("clocks").invalid.any()
        assert len(get("metric_tests")) == 360

    def test_transform(self):
        x = np.random.default_rng(20).normal(size=(40, 2))
        y = x[:, ::-1] + [1, 2]
        r, b = calibrate(x, y, np.ones(len(x)))
        np.testing.assert_allclose(x @ r + b, y)

    def test_recovery(self):
        x = np.arange(25.0)[:, None]
        x[4:6] = np.nan
        k, s, u = kalman(x)
        assert np.isfinite(s).all() and u[5] > u[3]
        x[-1] = 300
        np.testing.assert_allclose(k[:-1], kalman(x)[0][:-1])

    def test_reviews(self):
        a = np.arange(20) % 2
        assert kappa(a, a) == 1 and iou((1, 4), (2, 5)) == 0.5
        p, _ = consensus(np.c_[a, a, a], 2)
        assert (p.argmax(1) == a).all()

    def test_ledger(self):
        c = connect(":memory:")
        row = json.loads(
            sqlite3.connect(f"file:{B}/registry.sqlite?mode=ro", uri=True)
            .execute("select payload from forecasts limit 1")
            .fetchone()[0]
        )
        uid = issue(c, row, "replay")
        assert uid == issue(c, row, "replay")
        self.assertRaises(
            ValueError, issue, c, dict(row, latest=row["start"]), "replay"
        )
        self.assertRaises(ValueError, issue, c, dict(row, challenger=99), "replay")
        self.assertRaises(sqlite3.IntegrityError, c.execute, "delete from forecasts")
        settle(c, uid, 3, "2030-01-01T00:00:00Z")
        settle(c, uid, 2, "2030-01-02T00:00:00Z", "corrected", 1)
        self.assertRaises(
            ValueError, settle, c, uid, 8, "2030-01-02T00:00:00Z", "corrected", 1
        )
        verify(c)
        c.close()

    def test_trace(self):
        c = sqlite3.connect(f"file:{B}/registry.sqlite?mode=ro", uri=True)
        verify(c)
        assert (
            c.execute(
                "select count(*) from forecasts join outcomes using(forecast_id) where mode='replay'"
            ).fetchone()[0]
            == 19558
        )
        assert not c.execute(
            "select count(*) from forecasts where mode='live'"
        ).fetchone()[0]
        g = read("games")
        assert (g.latest < g.day).all() and (
            (g.through < g.day) | g.through.isna()
        ).all()
        c.close()

    def test_sequential(self):
        assert get("sequential").alarm.iloc[0] < 0.06

    def test_adaptation(self):
        for arm in ["strict", "full"]:
            for y in range(2018, 2027):
                h = read("play" + arm + str(y))
                assert (
                    h.adaptiveProb.between(0, 1).all()
                    and h.adaptiveHazard.dropna().between(0, 1).all()
                )
        assert read("entries").prob.between(0, 1).all()

    def test_scenarios(self):
        assert np.allclose(read("displacement").total, 240)
        h = read("displacement")
        assert np.allclose(h.incoming + h.others + h.unknown, 0)
        assert (read("paths")[list("abcde")].nunique(axis=1) == 5).all()
        a = allocate(np.ones((1, 6)), np.array([[1, 1, 1, 1, 1, 0]], bool), np.ones(6))
        assert a[0, -1] == 0
        f = read("frontier")
        assert (f.cost <= f.cap + 1e-9).all()

    def test_market(self):
        g = read("recommendations")
        assert (
            g.groupby(["panel", "season"]).sel_rank12.sum()
            == g.groupby(["panel", "season"]).flag.sum()
        ).all()
        assert not g.rid.isna().any()

    def test_spatial(self):
        assert get("video").success.eq(5).all()
        assert get("matching").accuracy.between(0, 1).all()
        assert np.isclose(
            get("focused").query("test=='H1' and arm=='strict'").control.iloc[0],
            0.234098383,
        )

    def test_form(self):
        g = read("sensitivity")
        assert (g.team == g.opp).all()
        assert len(g) == 19558 and np.isfinite(g.schedule).all()

    def test_mask(self):
        from .entries import riskset

        f = pd.DataFrame([[1, 2, 3, 4, 5], [1, 2, 3, 6, 7], [1, 2, 3, 6, 4]]).assign(
            game_id=1, team=1
        )
        rows = riskset(f)
        assert rows[0][3] == [4, 5] and rows[0][-1][:, 2].all()
