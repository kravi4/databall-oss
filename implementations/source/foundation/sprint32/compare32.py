from calibrate import *
from collections import defaultdict
import subprocess

arms = "R B C D E F BC BCD BCDE BCDEF CDEF BDEF BCEF BCDF".split()


def lens(k):
    return "F" if "F" in k else "R"


def stack_weights(path):
    f = np.load("evidence/" + path + ".npz")
    return [f["arr_" + str(j)] for j in range(len(f.files))]


def select_bank(bank):
    # medoid over whole team paths, with a penalty for implausible jumps
    b = np.stack(bank).reshape(len(bank), -1, 40, 2, 5, 2)
    d = np.stack([norm(q - b).mean((2, 4)) for q in b]).mean(0)
    v = norm(np.diff(b, axis=2))
    cost = d + 0.2 * np.maximum(v.max((2, 4)) - 3, 0)
    best = cost.argmin(0)
    return np.take_along_axis(b, best[None, :, None, :, None, None], 0)[0].reshape(
        -1, 40, 10, 2
    )


def predict(a, digit, cs, gate):
    o = {}
    timing = {}
    base = {}
    memo = {}
    for tag in arms:
        t = time.process_time()
        k = lens(tag)
        c = "C" in tag
        if k not in base:
            h = cs[k]
            v = old.observations(a, None, h, True)
            ball = geo.project(h, a[:, :, :1, 14:16])[:, grid // 2, 0]
            base[k] = v, ball, recover(base_path(v), ball)
        v, ball, p = base[k]
        if tag in ["R", "F"]:
            q = p
        else:
            if (k, c) not in memo:
                memo[k, c] = experts(v, digit, ball, c)
            bank, mid = memo[k, c]
            if "D" in tag:
                q = bank[3 if "B" in tag else 2]
            elif "B" in tag:
                q = select_bank([bank[j] for j in [0, 1, 4, 5]])
            else:
                q = bank[0]
            if "E" in tag:
                q, prob = route(p, q, mid, gate)
                if tag == "BCDEF":
                    o.update(bank=np.stack([p, *bank]), prob=prob, post=mid.astype("f"))
        o[tag] = q.astype("f")
        assert np.isfinite(q).all()
        timing[tag] = time.process_time() - t
    return o, timing


def run(i):
    batch = range(i, i + 30)
    while not all((R / f"t{j}.npz").exists() for j in batch):
        time.sleep(3)
    t = time.process_time()
    w = stack_weights("restart")
    x, y, info = map(
        np.stack, zip(*(camera_set(dict(np.load(R / f"geo{j}.npz")), w) for j in batch))
    )
    m = time.process_time()
    a = np.stack([np.load(R / f"p{j}.npz")["a"] for j in batch])
    w = load()
    digit = np.stack([classify(np.load(R / f"p{j}.npz")["crops"], w) for j in batch])
    z = time.process_time()
    o, timespan = predict(a, digit, {"R": x, "F": y}, stack_weights("gate"))
    timespan.update(camera=m - t, digits=z - m, total=time.process_time() - t)
    np.savez(R / f"out{i}", **o, digit=digit, camR=x, camF=y, trace=info)
    print(i, flush=True)
    return timespan


if __name__ == "__main__":
    subprocess.run(["shasum", "-a", "256", "-c", "evidence/lock.sha256"], check=True)
    for k, h in json.load(open("evidence/seal.json")).items():
        assert sha(R / k if k.endswith(("npy", "npz")) else Path(k)) == h
    (R / "opened").touch(exist_ok=False)
    with Pool(3) as pool:
        logs = pool.map(run, range(0, 1200, 30), chunksize=1)
    write("runtime", {k: sum(d[k] for d in logs) for k in logs[0]})
    write("predictions", {f.name: sha(f) for f in sorted(R.glob("out*.npz"))})
