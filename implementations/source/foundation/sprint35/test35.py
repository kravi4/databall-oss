from harness import *
import unittest


class Checks(unittest.TestCase):
    def setUp(self):
        y = self.y = np.zeros((1, 40, 10, 2))
        y[0, :, :, 0] = np.arange(10) * 8 + 5
        self.p = np.array([[0, 1]])
        self.a = np.array([[0.0, 20], [8.0, 28]])
        self.c = np.array([[4.0, 24.0]])
        self.t = np.arange(40) / 5

    def test_sync(self):
        f = lambda x: match(x, self.a, self.c, self.t + 20)
        np.testing.assert_array_equal(f(self.t), np.arange(40))
        with self.assertRaises(ValueError):
            f(self.t + 0.06)
        for a, c in [
            (self.a + 0.08 * np.array([0, 1]), self.c),
            (self.a, self.a),
            (self.a[::-1], self.c),
        ]:
            with self.assertRaises(ValueError):
                match(self.t, a, c, self.t + 20)

    def test_native(self):
        frame = np.zeros((720, 1280, 3), np.uint8)
        for t in range(60):
            pts = round(t * 1e9 * 1001 / 60000)
            self.assertIs(native(frame, pts, "live", range(10))[1], frame)
        for event in ["ad", "replay", "stop", "cut", "sub"]:
            self.assertIsNone(native(frame, 1, event, []))
        with self.assertRaises(ValueError):
            native(frame, 1, "live", [2] * 10)

    def test_boundaries(self):
        t = np.arange(12) / 60
        l = np.ones(12, bool)
        l[2] = False
        line = np.tile(np.arange(10), (12, 1))
        line[7:, 1] = 25
        clock = 700 - t
        clock[5] = clock[4]
        z = segments(t, clock, l, t == t[9], (t >= t[11]).astype(int), line)
        self.assertEqual(z[2], -1)
        for i in [3, 5, 7, 9, 11]:
            self.assertNotEqual(z[i], z[i - 1])
        np.testing.assert_allclose(court(court(self.y, True), True), self.y)

    def test_swap(self):
        x = self.y.copy()
        x[:, :, 0:2] = x[:, :, 1::-1].copy()
        allten, pair, _, tp = score(x, self.y, self.p)
        assert not allten.item() and not pair.item() and tp.item() == 400
        x = self.y.copy()
        x[0, 3, 9, 0] += 5
        assert score(x, self.y, self.p)[0].item()
        x[0, 3, 9, 0] += 0.01
        assert not score(x, self.y, self.p)[0].item()

    def test_game(self):
        ids = range(213)
        ref = {i: [(self.y, self.p)] for i in ids}
        ref[0] = "clock"
        ref[1] *= 2
        pred = {(i, 0): self.y for i in ids if i > 0}
        rows = ledger(ids, ref, pred)
        assert len(rows) == 213 and rows[0][2] is None and rows[1][4] == 400
        assert sum(v[2] is True for v in rows) == 211
        with self.assertRaises(ValueError):
            ledger(range(212), ref, pred)


if __name__ == "__main__":
    unittest.main(verbosity=2)
