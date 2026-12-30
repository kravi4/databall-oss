from harness import *
import json, hashlib, csv, time
from pathlib import Path

R = Path("../../var/foundation34")
E = Path("evidence")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load(k):
    return json.load(open("../sprint34/evidence/" + k + ".json"))


def get(f):
    return np.load(R / (f + ".npz"))


def project(h, uv):
    x, y = ((uv - [240, 144]) / 240).transpose(2, 0, 1)
    a, b, c, d, e, f, g, h, k = h.transpose(2, 0, 1)[:9]
    u = 1 + k * (x * x + y * y)
    return np.stack([a * x + b * y + c * u, d * x + e * y + f * u], -1) / (
        u + g * x + h * y
    ).clip(0.5)[..., None] * [23.5, 25] + [70.5, 25]


def pct(x):
    return 100 * x.mean()


def main():
    lock = dict(
        line.rstrip().split("  ")[::-1]
        for line in (R / "SHA256SUMS").read_text().splitlines()
    )
    for k in ["U.npy", "groups.npz", "drift.npz"] + [
        f"{s}{i}.npz" for s in "pt" for i in range(1200)
    ]:
        assert sha(R / k) == lock[k]
    for name in ["outputs", "u_forecasts", "predictions"]:
        for k, v in load(name).items():
            assert sha(R / k) == v == lock[k]
    g = get("groups")
    ticks = g["grid"]
    pair = g["ids"]
    truth = np.load(R / "U.npy", mmap_mode="r")[:, 50 + ticks]
    y = truth[:, :, :10]
    seen = np.stack([get("t" + str(i))["visible"] for i in range(1200)])
    gap = np.where(seen, np.arange(201)[None, :, None], -1)
    runs = (np.arange(201)[None, :, None] - np.maximum.accumulate(gap, axis=1)).max(1)
    long = runs.max(1) >= 25
    raw = np.stack([get("p" + str(i))["a"][ticks // 2, 0, 14:16] for i in range(1200)])

    def stack(s, k):
        return np.concatenate([get(s + str(i))[k] for i in range(0, 1200, 30)])

    summary = {"long_n": int(long.sum())}
    wins = {}
    cases = {}
    first = []
    for name, s, k, cam in [
        ("Sprint33", "new", "Full", "F"),
        ("BCD", "u", "BCD", "BC"),
        ("Full", "u", "Full", "BC"),
    ]:
        start = time.process_time()
        x = stack(s, k)
        hit, two, d, idok = score(x, y, pair)
        assert np.isfinite(d).all()
        assert two.sum() == load("results")[name]["success"]
        drift = get("drift")[cam]
        rad = stack(s, "radius") if name != "BCD" else None
        h = stack("out", "camF") if cam == "F" else stack("u", "camBC")
        ball = project(h[:, ticks // 2], raw)
        err = norm(ball - truth[:, :, 10])
        fail = (d > 5).any(2)
        at = np.where(hit, 40, fail.argmax(1))
        cases[name] = np.c_[hit, two, at, d.max((1, 2)), long, idok]
        wins[name] = hit
        first.append(np.bincount(at // 5, minlength=9))
        summary[name] = dict(
            complete=int(hit.sum()),
            two=int(two.sum()),
            whole=pct(hit),
            pair=pct(two),
            long=pct(hit[long]),
            named=pct(d <= 5),
            rmse=np.sqrt((d * d).mean()),
            ade=d.mean(),
            fde=d[:, -1].mean(),
            idf1=pct(idok / 400),
            drift=pct(drift > 3),
            coverage=pct(d <= rad) if rad is not None else None,
            ball_support=pct(np.isfinite(err)),
            ball_rmse=np.sqrt(np.nanmean(err**2)),
            cpu=time.process_time() - start,
        )
        print(name, summary[name], flush=True)
    ix = np.random.default_rng(35).integers(0, 1200, (5000, 1200))
    for k in ["Sprint33", "BCD"]:
        delta = wins["Full"].astype(int) - wins[k]
        summary[k]["paired"] = dict(
            gain=int((delta > 0).sum()),
            loss=int((delta < 0).sum()),
            adjusted=np.percentile(100 * delta[ix].mean(1), [1.25, 98.75]).tolist(),
        )
    np.savez("../../var/foundation35/cases.npz", **cases)
    summary["first_bins"] = np.array(first).tolist()
    (E / "stress.json").write_text(json.dumps(summary, indent=2, allow_nan=False, default=lambda v:v.item()))


if __name__ == "__main__":
    main()
