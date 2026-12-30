from verify18 import rows
from links import *
import statistics as st


def main():
    data = rows("breaks")
    for name in ["v17", "v18"]:
        rr = [r for r in data if r["model"] == name]
        print(
            name,
            Counter(r["reason"] for r in rr),
            Counter(r["reason"] for r in rr if r["first_break"] == "0"),
            sum(
                r["first_break"] == "0"
                and r["reason"] != "boundary"
                and (not r["nearest_ft"] or float(r["nearest_ft"]) > 5)
                for r in rr
            ),
        )
        print("recovered", sum(bool(r["recover_s"]) for r in rr))
        print("longest", st.mean(int(r["longest"]) / int(r["samples"]) for r in rr))
        print(
            "conditional",
            sum(int(r["held"]) for r in rr) / sum(r["first_break"] != "0" for r in rr),
        )
    stats = []
    for name in ["v17", "v18"]:
        rr = [r for r in data if r["model"] == name]
        s = 1
        for t in range(max(int(r["samples"]) for r in rr)):
            risk = [
                r
                for r in rr
                if t < int(r["samples"])
                and (int(r["first_break"]) >= t or int(r["first_break"]) < 0)
            ]
            if not risk:
                break
            deaths = sum(int(r["first_break"]) == t for r in risk)
            s *= 1 - deaths / len(risk)
            stats.append(
                dict(
                    model=name,
                    seconds=t / 5,
                    risk=len(risk),
                    failures=deaths,
                    hazard=deaths / len(risk),
                    survival=s,
                )
            )
    dump("km", stats)
    a = defaultdict(Counter)
    for r in rows("clips"):
        if r["model"] in ("v17", "v18"):
            z = a[r["clip"][:10]]
            z[r["model"]] += int(r["hits"])
            if r["model"] == "v18":
                z["total"] += int(r["eligible"])
    g = [dict(game=k, **z, delta=z["v18"] - z["v17"]) for k, z in sorted(a.items())]
    dump("game_delta", g)
    rng = np.random.default_rng(18)
    x = np.array([[r["delta"], r["total"]] for r in g])
    y = x[rng.integers(len(x), size=(10000, len(x)))].sum(1)
    print(
        "games",
        [(r["game"], r["delta"]) for r in g],
        np.quantile(100 * y[:, 0] / y[:, 1], [0.025, 0.975]),
    )
    print(
        "landmarks",
        [
            (k, st.median(float(r[k]) for r in rows("geometry") if r[k]))
            for k in ["original", "refined", "ocr_diff"]
        ],
    )
    print(
        "timings",
        [
            (k, round(sum(float(r[k]) for r in rows("performance")), 3))
            for k in [
                "seconds",
                "inference",
                "pre_frames",
                "post_frames",
                "native",
                "reassigned",
            ]
        ],
    )
    print("ocr", sum(int(r["accepted"]) for r in rows("export")))


if __name__ == "__main__":
    main()
