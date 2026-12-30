from train15 import *


def digest(a):
    return hashlib.sha256(a.numpy().tobytes()).hexdigest()


def audit():
    seen = set()
    out = {}
    for n in [
        "fit",
        "trainB",
        "val",
        "valB",
        "original",
        "hard",
        "transfer",
        "zone",
        "follow",
    ]:
        x, j, h = read14(n)
        ids = {digest(a) for a in x}
        out[n] = [len(x), len(ids), len(ids & seen)]
        assert not ids & seen and len(ids) == len(x), out
        seen.update(ids)
        if n in ("fit", "trainB"):
            v = randomize(x, 17)
            assert (
                t.equal(v, randomize(x, 17))
                and t.isfinite(v).all()
                and (v >= 0).all()
                and (v <= t.tensor([94, 50])).all()
            )
            out[n] += [float(v[:, :, :10].diff(dim=1).norm(dim=-1).max() * 5)]
            assert not {digest(a) for a in v} & ids
        if n in ("original", "follow", "transfer"):
            p = np.load(T / ("pred" + n + ("" if n == "follow" else "0") + ".npz"))
            print(n, p.files, flush=True)
            for k in (
                ["candidate"]
                if n == "follow"
                else ["ABCDEF", "zeroShot"] if n == "transfer" else ["ABCDEF"]
            ):
                out[n + k] = agg(score(t.tensor(p[k]), x, j)[None])
                exp = {
                    "originalABCDEF": (2.497, 55.17),
                    "transferABCDEF": (1.646, 90.5),
                    "transferzeroShot": (5.216, 16.17),
                    "followcandidate": (2.195, 66.50),
                }[n + k]
                a = out[n + k]
                assert (
                    abs(a[0] - exp[0]) < 0.0006 and abs(a[4] * 100 - exp[1]) < 0.006
                ), a
            if n == "transfer":
                out["port"] = agg(
                    score(t.tensor(np.load(T / "porttransfer0.npy")), x, j)[None]
                )
    save("audit", out)


if __name__ == "__main__":
    audit()
