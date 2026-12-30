from train15 import *
from audit15 import digest


def fullaudit():
    ids = set()
    for n in "fit trainB val valB original hard transfer zone follow".split():
        x, j, h = read14(n)
        rows = x if h is None else t.cat([x, h.flatten(0, 1)])
        now = {digest(a) for a in rows}
        assert not now & ids and len(rows) == len(now)
        ids.update(now)
    output = dict(unique=len(ids))
    x, j, h, d = source("fit", "trainB")
    for seed in seeds:
        for e in (1, 3):
            a = randomize(x, seed + e)
            now = {digest(q) for q in a}
            assert len(now) == len(a) and not ids & now
            ids.update(now)
            peak = float(a[:, :, :10].diff(dim=1).norm(dim=-1).max() * 5)
            assert peak < 24 and (a >= 0).all() and (a <= t.tensor([94, 50])).all()
            assert t.equal(a, randomize(x, seed + e))
            output[f"{seed}.{e}"] = peak
    save("stress", output)


if __name__ == "__main__":
    fullaudit()
