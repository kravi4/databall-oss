from assoc import association
from route import *
from identity import gaps
import hashlib


def hashes():
    seq = set()
    tracks = set()
    res = {}
    for name in [
        "fit",
        "val",
        "original",
        "hard",
        "trainB",
        "valB",
        "transfer",
        "zone",
        "follow",
    ]:
        x = np.load(T / f"{name}.npy")
        assert np.isfinite(x).all() and x.min() >= 0 and (x <= [94, 50]).all()
        res[name] = [len(x), hashlib.sha256(x.tobytes()).hexdigest()]
        for a in x:
            key = hashlib.sha256(a.tobytes()).digest()
            assert key not in seq
            seq.add(key)
        for a in x.reshape(-1, 40, 11, 2).transpose(0, 2, 1, 3).reshape(-1, 40, 2):
            key = hashlib.sha256(a.tobytes()).digest()
            assert key not in tracks, (name, len(tracks))
            tracks.add(key)
        v = np.diff(x.reshape(-1, 40, 11, 2), axis=1) * 5
        assert (
            np.linalg.norm(v[:, :, :10], axis=-1).max() < 18.01
            and np.linalg.norm(v[:, :, 10], axis=-1).max() < 70.01
        )
        assert np.linalg.norm(np.diff(v[:, :, :10], axis=1) * 5, axis=-1).max() < 32.01
    res["tracks"] = len(tracks)
    print("distinct tracks", len(tracks), flush=True)
    return res


def checks():
    out = hashes()
    for name in ("original", "transfer"):
        x, j, h = read14(name)
        x = x[:30]
        j = j[:30]
        r = t.arange(30)
        b = x.clone()
        b[r, :, j] = 999
        for level in range(3):
            y, m = observed(x, j, level)
            assert all(t.equal(u, v) for u, v in zip((y, m), observed(b, j, level)))
        y, m = observed(x, j, 0)
        perm = t.tensor([2, 0, 4, 1, 3, 8, 6, 7, 9, 5, 10])

        def estimates(y, j):
            z = expert(y, j)
            q = association(y, j, refpred(y, j, "refit"))
            return t.stack([z, q])

        err = (
            (estimates(y, j) - estimates(y[:, :, perm], perm.argsort()[j]))
            .abs()
            .max()
            .item()
        )
        out[name + "perm"] = err
        assert err < 0.01
        # perturb gap targets and future for persistence, tracklet and online checks
        a = x[:, :, :3]
        u = a.clone()
        u[:, 8:32] = -200
        assert all(t.equal(q, w) for q, w in zip(gaps(a)[:3], gaps(u)[:3]))

        def online(a):
            mask = t.zeros(a.shape[:-1], dtype=t.bool)
            mask[:, 8:] = True
            return anchor14(a.masked_fill(mask[..., None], 0), mask)

        future = x.clone()
        future[:, 8:] = -500
        assert t.equal(online(x), online(future))
        if h is not None:
            assert t.equal(
                remember(h[:30], y, j, 3), remember(h[:30], observed(b, j, 0)[0], j, 3)
            )
    print(out)
    dump("checks", out)


if __name__ == "__main__":
    checks()
