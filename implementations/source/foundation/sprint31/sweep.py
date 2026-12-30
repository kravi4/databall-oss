from paths import *
from bundle import bundle
from collections import defaultdict
import subprocess

arms = "Q C D E F CD CDE CDEF DEF CEF CDF".split()


def lens(k):
    return "".join(t for t in "CD" if t in k) or "Q"


def predict(a, cs):
    o = {}
    timing = defaultdict(float)
    cache = {}
    for k in arms:
        t = time.process_time()
        l = lens(k)
        h = cs[l]
        key = (l, "E" in k)
        if key not in cache:
            raw = old.observations(a, None, h, True)
            if key[1]:
                x, w = memory(raw, h)
            else:
                prop = old.proposals(raw, old.cues(raw))
                x, w = old.gather(prop, old.viterbi(*prop), 201)
            cache[key] = old.bridge(x, w, 201, True, True)
        y, hyp, width = cache[key]
        if "F" in k:
            ball = geo.project(h, a[:, :, :1, 14:16])[:, grid // 2, 0]
            y, bank = joint(y, hyp, width, ball)
            if k == "CDEF":
                o.update(bank=bank.astype("f"), radius=width)
        o[k] = y.astype("f")
        assert np.isfinite(y).all()
        timing[k] += time.process_time() - t
    return o, timing


def run(i):
    while not all(
        (
            (R / f"{key}{j}.npz").exists()
            if key == "lines"
            else (R / f"key{j}.npy").exists()
        )
        for j in range(i, i + 30)
        for key in ["lines", "key"]
    ):
        time.sleep(2)
    t = time.process_time()
    data = [
        dict(np.load(R / f"lines{j}.npz"), key=np.load(R / f"key{j}.npy"))
        for j in range(i, i + 30)
    ]
    cs = {
        "Q": old.smooth(np.stack([f["h"] for f in data])),
        "D": old.smooth(np.stack([f["d"] for f in data])),
    }
    diag = {}
    for k in ["C", "CD"]:
        cs[k], diag["trace" + k] = map(
            np.stack, zip(*(bundle(f, k == "CD") for f in data))
        )
    b = time.process_time()
    out, timing = predict(read(R, i), cs)
    timing["geometry"] = b - t
    timing["total"] = time.process_time() - t
    np.savez(R / f"out{i}", **out, **{"cam" + k: v for k, v in cs.items()}, **diag)
    print(i, flush=True)
    return timing


if __name__ == "__main__":
    subprocess.run(["shasum", "-a", "256", "-c", "evidence/lock.sha256"], check=True)
    for k, v in json.load(open("evidence/seal.json")).items():
        assert sha(R / k if k.endswith(("npy", "npz")) else Path(k)) == v
    (R / "opened").touch(exist_ok=False)
    with Pool(2) as pool:
        logs = pool.map(run, range(0, 1200, 30), chunksize=1)
    write("runtime", {k: sum(x[k] for x in logs) for k in logs[0]})
    write("predictions", {p.name: sha(p) for p in sorted(R.glob("out*.npz"))})
