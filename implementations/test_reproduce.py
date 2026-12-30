"""All-study integration and failure cases, fully offline after installation."""

import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from reproduce import (
    plans,
    replay,
    synthetic,
    evaluate,
    digest,
    headline,
    ROOT,
    SCHEMAS,
)


def score(sid, g):
    return evaluate(plans()[sid], g.to_csv(index=False).encode())["results"]


class RoundTrip(unittest.TestCase):
    def test_all(self):
        registry = plans()
        self.assertEqual(set(SCHEMAS), {p["design"] for p in registry.values()})
        expected = json.loads((ROOT / "expected.json").read_text())
        self.assertEqual(set(expected), set(registry))
        with tempfile.TemporaryDirectory() as tmp:
            a, b, c = [Path(tmp) / s for s in "abc"]
            replay(list(registry), a)
            replay(list(registry), b, a / "inputs")
            replay(list(registry), c)
            self.assertEqual(
                (a / "SHA256SUMS").read_bytes(), (c / "SHA256SUMS").read_bytes()
            )
            self.assertFalse((b / "inputs").exists())
            for path in [a, b, c]:
                for entry in (path / "SHA256SUMS").read_text().splitlines():
                    sha, name = entry.split("  ")
                    self.assertEqual(sha, digest((path / name).read_bytes()))
            for sid, p in registry.items():
                with self.subTest(sid=sid):
                    x, y = [
                        json.loads((d / (sid + ".json")).read_text()) for d in (a, b)
                    ]
                    self.assertEqual(x["results"], y["results"])
                    self.assertEqual(x["input_sha256"], y["input_sha256"])
                    key, value = headline(p, x["results"])
                    self.assertEqual(key, expected[sid][0])
                    self.assertAlmostEqual(value, expected[sid][1], places=6)

    def test_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            parent = Path(tmp)
            dest = parent / "reports"
            (parent / "069.csv").write_text(
                synthetic("collective", 69).to_csv(index=False)
            )
            with self.assertRaises(ValueError):
                replay(["069", "070"], dest, parent)
            (parent / "070.csv").write_text("wrong,header\n1,2\n")
            with self.assertRaises(ValueError):
                replay(["069", "070"], dest, parent)
            self.assertFalse(dest.exists())
            dest.mkdir()
            with self.assertRaises(ValueError):
                replay(["069"], dest, parent)

    def test_identity_switch(self):
        g = synthetic("span", 9)
        g = g[g.span == 5].copy()
        self.assertEqual(score("009", g)["challenger"]["lost_to_switch"], 1)
        g.alt_token = 0
        self.assertEqual(score("009", g)["challenger"]["retained"], 1)
        with self.assertRaises(ValueError):
            score("009", g.drop(g.index[5]))

    def test_no_credit_for_missing_track(self):
        g = synthetic("ten", 70)
        g = g[g.play == 0].copy()
        g.ax = g.x
        g.ay = g.y
        g.loc[(g.frame == 20) & (g.slot == 9), "ax"] += 5.1
        r = score("070", g)["challenger"]
        self.assertEqual((r["pair_only"], r["complete"]), (1, 0))
        with self.assertRaises(ValueError):
            score("070", g.iloc[:-1])

    def test_time_and_probability(self):
        g = synthetic("interval", 27)
        g.closed = g.issued
        with self.assertRaises(ValueError):
            score("027", g)
        g = synthetic("multi", 26)
        g.control = 1
        with self.assertRaises(ValueError):
            score("026", g)
        g = synthetic("weighted", 1)
        g.w = 1
        g.actual = g.candidate
        self.assertAlmostEqual(score("001", g)["rmse"]["challenger"], 0)

    def test_common_support(self):
        g = synthetic("volume", 61)
        self.assertEqual(score("061", g)["excluded"], 1)
        with self.assertRaises(ValueError):
            score("061", g.iloc[1:])
        g = synthetic("balanced", 68)
        with self.assertRaises(ValueError):
            score("068", g.iloc[1:])
        g = synthetic("collective", 69)
        self.assertEqual(score("069", g)["offset"], 1)
        g["total"] += 1
        self.assertEqual(score("069", g)["offset"], 0)

    def test_game_holdout(self):
        g = synthetic("search", 65)
        g.held = np.sign(g.delta) * 2
        r = score("065", g)
        self.assertEqual(r["challenger"]["repeats"], 50)
        g.held = -g.held
        self.assertEqual(score("065", g)["challenger"]["repeats"], 0)
