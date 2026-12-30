from sensors import *
from evaluate import m
from oracles19 import scores


def main():
    data = read("fixture")
    out = []
    timing = []
    event = []
    unc = []
    rot = []
    for u, c in sorted(data["data"].items()):
        lab = c["labels"]
        a = np.load("obs/" + u + ".npz")["anchors"]
        state, _ = clock(json.load(open("cache/" + u + ".ocr")))
        tr = json.load(gzip.open("runs/" + u + ".gz"))[0]["v19"]
        pd = m(tr)
        spans = [s for s in data["spans"] if s["clip"] == u and s["hz"] == 5]
        shift = []
        pa = []
        base = []
        truth = []
        fixed = []
        registered = []
        for i, l in enumerate(lab):
            if l is None or i < 2 or l["clock"] is None:
                continue
            j = i - 2
            t = j * 200 + 100
            for n, x in l["true"].items():
                if n in pd[j]:
                    y = pd[j][n][1]
                    truth.append(x)
                    pa.append(y)
                    if n in tr[j]["radius90"]:
                        unc.append(
                            dict(
                                clip=u,
                                i=j,
                                n=n,
                                radius=tr[j]["radius90"][n],
                                error=math.dist(x, y),
                            )
                        )
            if not len(a) or j not in state:
                continue
            s, v, q = a[np.abs(a[:, 0] - t).argmin()]
            if abs(s - t) > 1100:
                continue
            err = 1000 * (v - l["clock"]) + s - t
            if abs(err) < 2000:
                shift.append(err)
            fixed.append(err)
            base.append(1000 * (state[j][0] - l["clock"]))
            out.append(
                dict(
                    clip=u,
                    i=i,
                    ceiling=err,
                    floor=err + 1000,
                    legacy=base[-1],
                    confidence=q,
                )
            )
        if pa:
            x = np.array(pa)
            y = np.array(truth)
            rot.append(
                dict(
                    clip=u,
                    n=len(x),
                    **{
                        k: int((np.linalg.norm(z - y, axis=1) <= 5).sum())
                        for k, z in [
                            ("original", x),
                            ("mirror_x", abs(x - [94, 0])),
                            ("mirror_y", abs(x - [0, 50])),
                            ("rotate", abs(x - [94, 50])),
                        ]
                    }
                )
            )
        off = round(np.median(shift) / 200) if len(shift) >= 12 else 0
        for lag in sorted(set(range(-7, 4)) | {off - 2}):
            h, p, *_ = scores(pd, lab, spans, lag, 0)
            timing.append(
                dict(
                    clip=u,
                    lag=lag,
                    paired=int(lag == off - 2),
                    support=len(shift),
                    held=h,
                    hits=p,
                )
            )
        for r in csv.DictReader(open("baseline/landmarks.csv")):
            if r["clip"] != u or not r["visual_ms"]:
                continue
            lo, hi = [int(r[k]) for k in ["ref_left", "ref_right"]]
            event.append(
                dict(
                    clip=u,
                    event=r["event"],
                    lag=off - 2,
                    frozen=float(r["visual_ms"]) - (100 * (lo + hi) + 100 - 400),
                    residual=float(r["visual_ms"])
                    - (100 * (lo + hi) + 100 - 400)
                    - off * 200,
                    span=r["span_ms"],
                )
            )
    dump("timing", timing)
    dump("clock19", out)
    dump("events", event)
    dump("orientation", rot)
    if unc:
        dump("motion_broadcast", unc)


if __name__ == "__main__":
    main()
