from verify19 import rows
from sensors import *
from itertools import product


def main():
    for k in ["frames", "anchors", "feet", "camera", "appearance", "motion", "seconds"]:
        print(k, sum(float(r[k]) for r in rows("performance")))
    print(Counter(r["reason"] for r in rows("breaks") if r["model"] == "v19"))
    for tbl, keys in [
        ("clock19", ["ceiling", "floor", "legacy"]),
        ("events", ["frozen", "residual"]),
    ]:
        for k in keys:
            a = np.array([float(x[k]) for x in rows(tbl)])
            print(
                k,
                len(a),
                np.median(a),
                np.percentile(abs(a), [50, 90]),
                np.mean(abs(a) <= 100),
            )
    t = rows("timing")
    for lag in [-4, -3, -2, -1, 0, None]:
        tt = [
            r for r in t if (int(r["lag"]) == lag if lag != None else int(r["paired"]))
        ]
        print(
            lag,
            len(tt),
            sum(int(r["held"]) for r in tt),
            sum(int(r["hits"]) for r in tt),
        )
    a = rows("motion_broadcast")
    print("covered", sum(float(r["error"]) <= float(r["radius"]) for r in a), len(a))
    rot = rows("orientation")
    print(
        "reflection wins",
        sum(
            max(int(r[k]) for k in ["mirror_x", "mirror_y", "rotate"])
            > int(r["original"])
            for r in rot
        ),
    )
    print("sensitivity", rows("sensitivity")[6])
    print(
        "survival",
        [
            (r["model"], r["seconds"], round(float(r["pct"]), 2))
            for r in rows("streaks")
            if r["model"] in ["v17", "v18", "v19"]
            and r["group"] == "All"
            and r["pct"]
            and float(r["seconds"]) >= 5
        ],
    )
    print("rows", sum(int(r["rows"]) for r in rows("export")))
    games = defaultdict(Counter)
    for r in rows("clips"):
        for k in ["hits", "eligible", "issued", "success", "spans"]:
            games[r["clip"][:10], r["model"]][k] += int(r[k])
    dump("games", [dict(game=g, model=m, **z) for (g, m), z in games.items()])
    tests = []
    for m in sorted({m for g, m in games}):
        d = np.array(
            [
                z["success"] - games[g, "v17"]["success"]
                for (g, k), z in games.items()
                if k == m and z["spans"]
            ]
        )
        tests.append(
            dict(
                model=m,
                delta=int(sum(d)),
                clusters=len(d),
                p=float(
                    np.mean(
                        abs(np.array(list(product([-1, 1], repeat=len(d)))) @ d)
                        >= abs(d.sum())
                    )
                ),
            )
        )
    for i, r in enumerate(sorted(tests, key=lambda r: r["p"])):
        r["holm"] = max(
            [min(1, (len(tests) - i) * r["p"])] + [a.get("holm", 0) for a in tests]
        )
    dump("tests", tests)
    H = read("priors")
    out = []
    for r in csv.DictReader(open("inputs/manual.csv")):
        u = r["clip"]
        i = int(r["index"])
        d = np.load("obs/" + u + ".npz")["cam"][i]
        h = H[u][i]["H"]
        if h is None:
            continue
        p = transform(
            h,
            np.array([float(r["x"]), float(r["y"])])
            * ([640 / 856, 360 / 480] if u.startswith("00225") else [1, 1]),
        )
        n = r["landmark"]
        y = (
            [47, 25]
            if n == "center"
            else [19 if n.startswith("left") else 75, 17 if n.endswith("far") else 33]
        )
        out.append(
            dict(
                clip=u,
                i=i,
                base=math.dist(p, y),
                corrected=math.dist(
                    p + (0.45 * d[:2] if d[2] > 0.1 and d[3] > 0.025 else 0), y
                ),
            )
        )
    dump("manual19", out)
    print(
        "manual",
        len(out),
        [np.mean([r[k] for r in out]) for k in ["base", "corrected"]],
    )


if __name__ == "__main__":
    main()
