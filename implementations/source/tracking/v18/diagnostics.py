from sensors import *
from scipy.spatial import ConvexHull


def main():
    d = read("fixture")
    p = read("priors")
    metrics = []
    errors = []
    rows = []
    cal = []
    z = []
    frames = []
    rng = np.random.default_rng(18)
    for u in sorted(d["data"]):
        if not Path("forecast", u + ".gz").exists():
            continue
        tr = json.load(gzip.open("runs/" + u + ".gz"))[0]["v18"]
        fc = json.load(gzip.open("forecast/" + u + ".gz"))
        for i, l in enumerate(d["data"][u]["labels"]):
            if not l:
                continue
            if len(l["true"]) == 10:
                keys = sorted(l["true"])
                if sum(n.startswith("A") for n in keys) == 5:
                    frames.append([l["true"][n] for n in keys])
            if l["ball"] is not None:
                for name, b in [
                    ("prior", p[u][i - 2]["b"] if i >= 2 else None),
                    ("v18", tr[i - 2]["b"] if i >= 2 else None),
                    (
                        "prior_plus_gap",
                        (p[u][i - 2]["b"] or tr[i - 2]["b"]) if i >= 2 else None,
                    ),
                ]:
                    errors.append((u, name, math.dist(b, l["ball"]) if b else math.inf))
            if i < 2:
                continue
            actual = l["true"]
            prev = {}
            r = fc[i - 2]
            for n, k, x, y in r["p"]:
                if n not in actual:
                    continue
                v = r["var"][n]
                e = math.dist([x, y], actual[n])
                cal.append([e, v, n in r["missing"]])
            for n, k, x, y in tr[i - 2]["p"]:
                if n not in actual:
                    continue
                e = math.dist([x, y], actual[n])
                z.append((tr[i - 2]["source"][n], e))
    for key in sorted(set(q for q, e in z)):
        a = np.array([e for q, e in z if q == key])
        rows.append(
            dict(
                origin=key, count=len(a), hit=(a <= 5).sum(), precision=np.mean(a <= 5)
            )
        )
    dump("origin", rows)
    for name in ("prior", "v18", "prior_plus_gap"):
        for group in ["All", "Game Pulse", "SportVU"]:
            e = np.array(
                [
                    a
                    for u, k, a in errors
                    if k == name
                    and (
                        group == "All"
                        or (group == "Game Pulse") == (not u.startswith("00215"))
                    )
                ]
            )
            v = e[np.isfinite(e)]
            metrics.append(
                dict(
                    model=name,
                    group=group,
                    count=len(e),
                    issued=len(v),
                    correct=(v <= 5).sum(),
                    median=np.median(v),
                    recall=np.mean(e <= 5),
                )
            )
    dump("ball", metrics)
    a = np.array(cal)
    stats = []
    for k in [0, 1]:
        e, v, _ = a[a[:, 2] == k].T
        stats.append(
            dict(
                predicted_only=k,
                n=len(e),
                nll=np.mean(np.log(2 * np.pi * v) + e**2 / (2 * v)),
                brier=np.mean((1 - np.exp(-25 / (2 * v)) - (e <= 5)) ** 2),
                **{
                    "c" + str(r): np.mean(e**2 / v <= -2 * np.log(1 - r / 100))
                    for r in [50, 80, 90, 95]
                },
            )
        )
    dump("calibration", stats)
    frames = np.array(frames)[::9]

    def derive(a):
        b = np.linalg.norm(a[:, :5, None, :] - a[:, None, 5:, :], axis=-1)
        area = [ConvexHull(t[:5]).volume for t in a]
        x, y = a.transpose(2, 0, 1)
        paint = ((x < 19) | (x > 75)) & (y >= 17) & (y <= 33)
        return b.min(2), b.argmin(2), np.array(area), paint.sum(1)

    base = derive(frames)
    tests = []
    for sigma in [0, 0.5, 1, 2, 3, 5, 8]:
        for swap in [False, True]:
            x = frames + rng.normal(0, sigma, size=frames.shape)
            if swap:
                x[:, [5, 6]] = x[:, [6, 5]]
            b = derive(x)
            tests.append(
                dict(
                    n=len(x),
                    sigma=sigma,
                    swap=swap,
                    nearest_ft=np.mean(abs(b[0] - base[0])),
                    changed=np.mean(b[1] != base[1]),
                    area_sqft=np.mean(abs(b[2] - base[2])),
                    paint_count=np.mean(abs(b[3] - base[3])),
                )
            )
    dump("sensitivity", tests)


if __name__ == "__main__":
    main()
