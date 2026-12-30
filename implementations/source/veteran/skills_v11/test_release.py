import unittest
import numpy as np
import pandas as pd
from .base import B, read, TEAM, ALL, prior
from .features import A, E, filter5
from .simulate import allocate
from .spatial import homography, weights, track
from .integrate import normalize


class Study(unittest.TestCase):
    def test_spatial(self):
        a = np.full((3, 5, 5), 30.0)
        a[:, np.arange(5), np.arange(5)] = 0
        w = weights(a)
        np.testing.assert_allclose(w.sum(1), 1)
        assert (w.argmax(2) == np.arange(5)).all()
        u = np.array([[1.0, 3.0]])
        h = np.array([[2, 0, 1], [0, 1, 0], [0, 0, 1.0]])
        y, j = homography(u, h)
        np.testing.assert_allclose(y, [[3, 3]])
        np.testing.assert_allclose(j[0], h[:2, :2])
        self.assertRaises(ValueError, homography, u, np.zeros((3, 3)))

    def test_occlusion(self):
        z = np.arange(30.0)[:, None]
        z[6:10] = np.nan
        f, b = track(z, False)
        assert np.isfinite(f).all() and abs(f[-1, 0] - 29) < 0.1
        z[-1] = 500
        np.testing.assert_allclose(f[:-1], track(z, False)[0][:-1])

    def test_missing(self):
        np.testing.assert_allclose(A.sum(1), 1)
        np.testing.assert_allclose(E.sum(1), 1)
        g = prior("observed").iloc[:100].copy()
        g = g[g.player_id == g.player_id.iloc[0]].copy()
        g["played"] = None
        a = filter5(g)
        g["minutes"] = 44
        np.testing.assert_allclose(a.active11, filter5(g).active11)
        self.assertAlmostEqual(36 * np.exp(-1), 13.24366, 4)

    def test_rotation(self):
        q = allocate(
            np.full((3, 7), 35.0),
            np.array([[1, 1, 1, 1, 1, 1, 0]] * 3, bool),
            np.ones(7),
        )
        np.testing.assert_allclose(q.sum(1), 240)
        assert not q[:, -1].any()
        g = read("paths")
        assert g[list("abcde")].nunique(axis=1).eq(5).all()
        np.testing.assert_allclose(
            g.groupby(TEAM + ["draw", "scenario"]).duration.sum(), 48
        )
        h = read("displacement")
        np.testing.assert_allclose(h.incoming + h.others + h.unknown, 0, atol=1e-6)

    def test_signals(self):
        assert len(pd.read_csv(B / "metric_tests.csv")) == len(ALL) * 36
        assert len(pd.read_csv(B / "primary.csv")) == 99
        assert not pd.read_csv(B / "clocks.csv").invalid.any()
        s = pd.read_csv(B / "selection.csv")
        assert (
            pd.to_datetime(s.through, utc=True, format="mixed")
            < pd.to_datetime(s.cutoff, utc=True, format="mixed")
        ).all()

    def test_risk(self):
        e = read("economic")
        q = e.groupby(["panel", "season"])
        assert (q.flag.sum() == q.sel_rank11.sum()).all()
        g = read("frontier")
        assert (g.cost <= g.cap + 1e-8).all() and g.selected.max() <= 2
        x = read("insertion")
        assert (x.spread >= x.sd).all()
        assert (
            abs(
                x.health
                + (x.health_load - x.health)
                + (x.sd_effect**2 - x.health_load)
                - x.sd_effect**2
            )
            < 1e-9
        ).all()
        assert (pd.read_csv(B / "bounds.csv").eval("high>=low")).all()

    def test_choice(self):
        h = read("destinations").groupby(["leg", "arm", "model"])
        np.testing.assert_allclose(h.probability.sum(), 1)
        assert h.chosen.sum().eq(1).all()

    def test_support(self):
        g = read("coords")
        assert g.lag.between(0.199, 1.901).all() and g.ballgap.lt(4).all()
        assert g.groupby("season").size().to_dict() == {2016: 22277, 2026: 29097}
        assert read("spatial_cases").season.eq(2026).all()

    def test_hazard(self):
        a = (
            pd.read_csv(B / "hazard.csv")
            .query("model=='clock' and split=='all'")
            .sort_values(["arm", "season"])
        )
        b = pd.read_csv(B.parent.parent / "skills_v10/bench/hazard.csv").sort_values(
            ["arm", "season"]
        )
        np.testing.assert_allclose(a.brier, b.score)

    def test_propagation(self):
        v = np.tile(np.arange(1, 12) * 4.0, (10, 1))
        x = normalize(v)
        np.testing.assert_allclose(x.sum(1), 240)
        assert np.all(x <= 48)

    def test_data(self):
        assert len(read("margins").query("arm=='strict'")) == 8809
        assert len(read("rotations").query("arm=='strict' and new==1")) == 1667
        assert len(read("economic").query("panel=='strict'")) == 834
        assert not pd.read_csv(B / "focused.csv").passes.any()
