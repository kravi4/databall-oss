import unittest
from run19 import *
from verify19 import rows


class Invariants(unittest.TestCase):
    def test_no_cross_cut(self):
        path = [{"A1": np.array([12.0, 12.0])} for _ in range(9)]
        path[4] = {}
        ctx = [dict(line=["A1"]) for _ in path]
        base = [dict(segment=int(i > 3)) for i in range(9)]
        self.assertFalse(recover(path, base, ctx)[0][4])
        base = [dict(segment=0) for _ in path]
        self.assertTrue(recover(path, base, ctx)[0][4])
        ctx[4] = {"line": []}
        self.assertFalse(recover(path, base, ctx)[0][4])

    def test_token(self):
        a = pack(
            [dict(A1=[0, 0]), dict(A1=[0, 1]), dict(A1=[10, 10]), dict(A1=[11, 10])],
            [dict(segment=x) for x in [0, 0, 0, 1]],
        )
        ids = [x["p"][0][1] for x in a]
        self.assertEqual(len(set(ids)), 3)

    def test_references(self):
        for name, expected in zip(
            range(14, 20), [30423, 30948, 30911, 32673, 33038, 32951]
        ):
            r = next(
                r
                for r in rows("scores")
                if r["group"] == "All" and r["model"] == "v" + str(name)
            )
            self.assertEqual(
                [int(r[k]) for k in ["eligible", "spans", "hits", "success"]],
                [68670, 80, expected, 5],
            )
        self.assertEqual(len(rows("scores")), 60)
        self.assertEqual(sum(int(r["frames"]) for r in rows("performance")), 50393)

    def test_no_reference_input(self):
        for p in [
            "run19.py",
            "vision19.py",
            "extract.py",
            "motion19.py",
            "appearance.py",
        ]:
            self.assertFalse(
                any(
                    term in Path(p).read_text()
                    for term in ["fixture", "landmarks.csv", "alignment.csv"]
                )
            )

    def test_interventions(self):
        self.assertEqual(
            [int(r["held"]) for r in rows("oracle_summary")], [5, 11, 5, 8, 17]
        )
        self.assertEqual(
            sum(int(r["held"]) for r in rows("timing") if int(r["paired"])), 2
        )


if __name__ == "__main__":
    unittest.main()
