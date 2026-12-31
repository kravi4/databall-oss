"""Small checks for the native runners. No checkpoint or network required."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import numpy as np
import pandas as pd
import native
import walkforward


class Native(unittest.TestCase):
    def setUp(self):
        t = TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.d = Path(t.name)

    def test_arena_reuse(self):
        seen = set()
        x = np.random.default_rng(42).normal(size=(2, 40, 11, 2)).astype("float32")
        native.arena_inputs.tracks(x, 2, seen)
        with self.assertRaisesRegex(ValueError, "repeated"):
            native.arena_inputs.tracks(x[::-1], 2, seen)
        with self.assertRaisesRegex(ValueError, "invalid"):
            native.arena_inputs.tracks(x[:, :39], 2, set())

    def test_duplicate_frame(self):
        import optical

        with self.assertRaisesRegex(ValueError, "duplicate"):
            optical.membership(np.zeros((3, 4)), ["train", "cal", "test"])

    def test_worlds(self):
        import worlds, json, cascade

        specs = json.loads(worlds.SCHEMA.read_text())
        self.assertEqual(set(specs), {f"{k:03}" for k in worlds.STUDIES})
        self.assertEqual(len(specs), 20)
        for k, (n, stem) in worlds.STAGES.items():
            self.assertTrue((native.SRC / f"sprint{n}" / (stem + ".py")).is_file())
            self.assertEqual(specs[f"{k:03}"]["x"][0][0], 1200)
        for n, commands in cascade.PLAN.items():
            for command in commands:
                name = command.split()[0]
                if name != "followcache":
                    self.assertTrue(
                        (native.SRC / f"sprint{n}" / (name + ".py")).is_file()
                    )
        a = np.ones((2, 40, 11, 2), dtype="f")
        spec = {"x": [list(a.shape), a.dtype.str]}
        with self.assertRaisesRegex(ValueError, "duplicate"):
            worlds.validate({"x": a}, spec)
        a[0, 0, 0, 0] = 95
        with self.assertRaisesRegex(ValueError, "off court"):
            worlds.validate({"x": a}, spec)
        a[0, 0, 0, 0] = 2
        worlds.validate({"x": a}, spec)

    def test_missing_parent(self):
        with self.assertRaisesRegex(ValueError, "missing input"):
            native.run(41, self.d / "out", self.d)
        self.assertFalse((self.d / "out").exists())

    def test_track_contract(self):
        out = self.d / "out"
        out.mkdir()
        random = np.random.default_rng(10)
        with patch.dict(native.COUNTS, {41: [2, 2, 2]}):
            for i in range(3):
                np.savez(
                    self.d / f"d{i}.npz",
                    x=random.normal(size=(2, 40, 11, 2)).astype("f"),
                    marks=np.zeros((2, 40, 5), int),
                )
            native.supplied(self.d, out, 41, set())
            (self.d / "d1.npz").write_bytes((self.d / "d0.npz").read_bytes())
            with self.assertRaisesRegex(ValueError, "repeated trajectory"):
                native.supplied(self.d, out, 41, set())
            np.savez(
                self.d / "d0.npz",
                x=random.normal(size=(2, 40, 11, 2)).astype("f"),
                marks=np.full((2, 40, 5), 6),
            )
            with self.assertRaisesRegex(ValueError, "assignment labels"):
                native.supplied(self.d, out, 41, set())

    def test_all_vintages(self):
        for v in range(5, 14):
            with self.subTest(v=v):
                out = self.d / f"first{v}"
                walkforward.run(v, out, None)
                a = pd.read_csv(out / "predictions.csv")
                case = out / f"v{v}.csv"
                g = pd.read_csv(case)
                g.loc[g.season == 2026, "actual"] += 50
                g.to_csv(case, index=False)
                dest = self.d / f"second{v}"
                walkforward.run(v, dest, out)
                b = pd.read_csv(dest / "predictions.csv")
                cols = [
                    c
                    for c in a
                    if c.startswith(f"v{v}_") and not c.endswith(("_through", "_used"))
                ]
                self.assertGreaterEqual(len(cols), 6)
                np.testing.assert_allclose(a[cols], b[cols], atol=1e-9)
                self.assertFalse(a.loc[a.season == 2018, f"v{v}_joint_used"].any())
                self.assertFalse(a.actual.equals(b.actual))
