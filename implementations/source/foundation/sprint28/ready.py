"""Read historical aggregate metadata only. Never open a video or tracking file."""

import csv, hashlib, json
from pathlib import Path
import numpy as np

ev = Path("evidence")


def read(p):
    with open(p) as f:
        return list(csv.DictReader(f))


def index():
    a = {
        q["game"]: q
        for q in read("../../tracking/v27/manifests/acquisition.csv")
        if int(q["clips"])
    }
    src = Path.home() / "Downloads/Databall-Tracking-Lab-v17/results/clips.csv"
    digest = hashlib.sha256(src.read_bytes()).hexdigest()
    assert digest == "f7b7318b041962834b7824f51faafb4cd65ea097016db6c9ecbe248f6e911a3d"
    clips = [q for q in read(src) if q["model"] == "v17"]
    assert len(set(x["clip"] for x in clips)) == len(clips) == 84
    assert [
        sum(int(q[k]) for q in clips) for k in ["possessions", "spans", "success"]
    ] == [12, 80, 5]
    with (ev / "clips.csv").open("w") as f:
        w = csv.writer(f)
        w.writerow(
            "version game provider clip historical_windows historical_spans V17_success scope clock orientation mapping visibility eligible".split()
        )
        for q in clips:
            i = q["clip"][:10]
            w.writerow(
                [
                    "28.1",
                    i,
                    a[i]["source"],
                    q["clip"],
                    q["possessions"],
                    q["spans"],
                    q["success"],
                    "pending",
                    "unknown",
                    "unknown",
                    "unknown",
                    "unknown",
                    0,
                ]
            )
    assert len(a) == 7 and all(
        sum(x["clip"].startswith(k) for x in clips) == 12 for k in a
    )
    return digest


states = ["visible", "occluded", "offscreen", "detector_miss", "unknown"]


def check(x):
    def require(ok):
        if not ok:
            raise ValueError("unverified window")

    require(x["fixture"] is True and x["period"] > 0 and x["side"] in (1, -1))
    t = x["pts"]
    clk = x["clock"]
    r = x["reference"]
    require(
        len(t) >= 2
        and t.shape == clk.shape == r.shape
        and np.all(np.diff(t) > 0)
        and np.all(np.diff(clk) < 0)
    )
    require(
        np.max(abs(clk - r)) <= 0.02 and np.max(abs(t - t[0] + clk - clk[0])) <= 0.02
    )
    order = x["names"]
    keys = x["keys"]
    require(
        len(set(order)) == len(keys) == len(order) == 10 and set(keys) == set(order)
    )
    require(x["vis"].shape == (len(t), 10) and np.isin(x["vis"], states[:-1]).all())
    size = x["units"]
    require(size in ("feet", "normalized"))
    y = x["xy"][:, [keys.index(i) for i in order]] * (
        [94, 50] if size == "normalized" else [1, 1]
    )
    require(y.shape == (len(t), 10, 2) and np.all((y >= 0) & (y <= [94, 50])))
    return [94, 50] - y if x["side"] == -1 else y


def score(p, y, mask):
    assert p.shape == y.shape and mask.shape == y.shape[:2] and mask.any()
    d = np.linalg.norm(p - y, axis=-1)[mask]
    return [len(d), int((d <= 5).sum()), int((d <= 5).all()), 1]


def report(records):
    out = {}
    for src in sorted(set(q[0] for q in records)):
        a = [q for q in records if q[0] == src]
        ids = sorted(set(q[1] for q in a))
        v = np.array([np.sum([q[2] for q in a if q[1] == j], 0) for j in ids])

        def rates(z):
            return np.stack([z[..., 1] / z[..., 0], z[..., 2] / z[..., 3]], -1)

        ix = np.random.default_rng(41).integers(len(ids), size=(5000, len(ids)))
        out[src] = dict(
            games=len(ids),
            clips=len(a),
            fixture_only=rates(v.sum(0)).tolist(),
            ci=(
                np.percentile(rates(v[ix].sum(1)), [2.5, 97.5], axis=0).tolist()
                if len(ids) > 1
                else None
            ),
        )
    return out


if __name__ == "__main__":
    digest = index()
    clips = read(ev / "clips.csv")
    rows = []
    for j, q in enumerate(clips):
        assert q["eligible"] == "0"
        t = np.arange(100) / 5
        names = list(range(10))
        y = np.random.default_rng(j).uniform(0, 1, (100, 10, 2))
        x = dict(
            fixture=True,
            period=2,
            pts=t,
            clock=300 - t,
            reference=300 - t,
            side=-1 if j % 2 else 1,
            names=names,
            keys=names[::-1],
            vis=np.resize(states[:4], (100, 10)),
            xy=y[:, ::-1],
            units="normalized",
        )
        a = check(x)
        assert np.allclose(a, (1 - y if j % 2 else y) * [94, 50])
        p = a.copy()
        p[0, 0, 0] += 5.1 if j % 3 else 4.9
        rows.append((q["provider"], q["game"], score(p, a, np.ones((100, 10), bool))))
        for patch in [
            dict(fixture=False),
            dict(side=0),
            dict(keys=[0] * 10),
            dict(vis=np.full((100, 10), "unknown")),
            dict(reference=t),
            dict(clock=t * 0),
            dict(pts=t[::-1]),
            dict(units="?"),
            dict(xy=y * 100),
        ]:
            try:
                check(dict(x, **patch))
            except ValueError:
                continue
            raise AssertionError
    out = dict(
        version="28.1",
        source=digest,
        synthetic=report(rows),
        denials=len(rows) * 9,
        real_runs=0,
    )
    (ev / "ready.json").write_text(json.dumps(out, indent=2))
    print(out)
