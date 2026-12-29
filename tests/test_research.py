import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from databall.metrics import Panel, BASE, DETAIL, network, shooting, mix
from databall.investigator import ask, markdown
from databall.research import by_adjust, freeze, score, write_bundle
from databall.synthetic import generate_events

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class PublicResearch(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events = pd.read_csv(EXAMPLES / "events.csv")
        cls.plan = freeze(cls.events, 20)

    def test_synthetic(self):
        stream = io.StringIO()
        generate_events(stream)
        self.assertEqual(stream.getvalue(), (EXAMPLES / "events.csv").read_text())

    def test_reject_bad_events(self):
        for col, value in [("kind", 8), ("passer", 99), ("actor", 99), ("fta", 8)]:
            bad = self.events.copy()
            bad.loc[0, col] = value
            with self.assertRaises(ValueError):
                Panel(bad)
        bad = self.events.copy()
        i = bad.index[bad.passer > 0][0]
        bad.loc[i, "passer"] = bad.actor[i]
        with self.assertRaises(ValueError):
            Panel(bad)

    def test_assist_graph(self):
        edges = network(Panel(self.events))
        by_source = pd.DataFrame(edges).groupby("passer")
        np.testing.assert_allclose(by_source.share.sum(), 1)
        self.assertEqual(
            sum(e["credits"] for e in edges), (self.events.passer > 0).sum()
        )
        self.assertEqual(network(Panel(self.events.assign(passer=0))), [])

    def test_missing_denominators(self):
        empty = dict.fromkeys([*BASE, *DETAIL], 0)
        self.assertIsNone(shooting(empty)["ts"])
        self.assertIsNone(mix(empty, empty))
        left = dict(empty, paint=2)
        right = dict(empty, three=2)
        self.assertEqual(mix(left, right), dict(js_bits=1.0, zone_steps=2.0))

    def test_quality_excludes_same_game(self):
        ref = Panel(self.events)
        bad = self.events.copy()
        rows = (bad.game == 1) & (bad.kind <= 4)
        bad.loc[rows, ["scorer", "passer", "pts"]] = 0
        compare = Panel(bad)
        np.testing.assert_array_equal(ref.expected[rows], compare.expected[rows])

    def test_report(self):
        r = ask(self.events, "top dunk credit")
        self.assertEqual((r["source"], r["target"]), (1, 2))
        self.assertEqual(len(r["credits"]), 173)
        self.assertEqual(len(r["game_evidence"]), 32)
        self.assertIn("Game evidence", markdown(r))
        rates = r["rates"]
        self.assertEqual(set(rates), set(BASE) | set(DETAIL))
        for k in ("off", "on", "change"):
            for target, parts in [
                ("team", ["source", "player", "others"]),
                ("player", ["quality", "finishing", "free_points"]),
                ("attempts", ["rim", "dunk", "midrange", "three"]),
            ]:
                self.assertAlmostEqual(
                    rates[target][k], sum(rates[x][k] for x in parts)
                )
        self.assertAlmostEqual(
            sum(r["points_by_scorer"].values()), rates["team"]["change"]
        )
        json.dumps(r, allow_nan=False)

    def test_abstain(self):
        simple = pd.read_csv(EXAMPLES / "synthetic.csv")
        for q in [
            "top dunk",
            "compare 1 to 1",
            "1 to 11",
            "why is he open",
            "top team credit",
            "top team; touch /tmp/oops",
        ]:
            self.assertEqual(ask(simple, q)["status"], "abstain")
        self.assertEqual(ask(simple, "1 to 2")["status"], "exploratory")

    def test_freeze_boundary(self):
        self.assertEqual(self.plan, freeze(self.events.query("game<=20"), 20))
        self.assertEqual(
            self.plan, freeze(self.events.sample(frac=1, random_state=5), 20)
        )
        self.assertEqual(len(self.plan["rows"]), 1008)
        with self.assertRaises(ValueError):
            score(self.events, dict(self.plan, margin=9))
        with self.assertRaises(ValueError):
            score(self.events.query("game!=1"), self.plan)

    def test_missing_held_pair(self):
        data = self.events.query("game<=20 or o1>=11")
        r = score(data, self.plan)
        missing = [x for x in r["rows"] if x["source"] == 1]
        self.assertTrue(missing)
        self.assertTrue(
            all(x["held"] is None and x["p"] == 1 and not x["hit"] for x in missing)
        )
        self.assertEqual(r["family"], 1008)

    def test_correction(self):
        np.testing.assert_allclose(by_adjust([0.02, 0.001, 1]), [0.055, 0.0055, 1])

    def test_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            a, b = Path(temp) / "a", Path(temp) / "b"
            summary = write_bundle(self.events, 20, a)
            self.assertEqual(summary["family"], 1008)
            self.assertEqual(summary["passed"], 0)
            self.assertEqual(write_bundle(self.events, 20, b), summary)
            with self.assertRaises(FileExistsError):
                write_bundle(self.events, 20, a)
            for line in (a / "SHA256SUMS").read_text().splitlines():
                h, name = line.split()
                self.assertEqual(hashlib.sha256((b / name).read_bytes()).hexdigest(), h)
