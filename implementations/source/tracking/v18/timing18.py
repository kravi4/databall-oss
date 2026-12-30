"""Timestamp-only diagnostic. Uses paired feed clock metadata and never chooses lag by position accuracy."""

from sensors import *
import statistics


def main():
    d = read("fixture")
    out = []
    choices = []
    clocks = defaultdict(dict)
    for row in csv.DictReader(open("results/clocks.csv")):
        if row["clock"]:
            clocks[row["clip"]][int(row["i"])] = int(row["clock"]) / 1000
    for u, s in sorted(d["data"].items()):
        v = json.load(gzip.open("runs/" + u + ".gz"))[0]["v18"]
        labs = s["labels"]
        z = clocks[u]
        # measurements of reference clock minus scoreboard, with broadcast display rounding.
        diffs = [
            z[i] - l["clock"]
            for i, l in enumerate(labs)
            if i in z
            and l
            and l["clock"] is not None
            and i >= 5
            and i < 95
            and z[i - 5] - z[i + 5] > 1.5
        ]
        lag = (
            int(np.clip(round(statistics.median(diffs) * 5), -7, 3))
            if len(diffs) >= 15
            else -2
        )
        choices.append(
            dict(
                clip=u,
                support=len(diffs),
                delta_s=statistics.median(diffs) if diffs else None,
                steps=lag,
            )
        )
        for mode, l in [("scoreboard", lag), ("fixed", -2), ("nominal", 0)]:
            path = []
            count = 0
            for i, r in enumerate(labs):
                p = (
                    {
                        n: k
                        for n, k, x, y in v[i + l]["p"]
                        if n in r["true"] and math.dist((x, y), r["true"][n]) <= 5
                    }
                    if 0 <= i + l < len(v) and r
                    else {}
                )
                count += len(p)
                path.append(p)
            held = 0
            for span in d["spans"]:
                if span["hz"] != 5 or span["clip"] != u:
                    continue
                for n in span["ids"]:
                    keys = {path[i].get(n) for i in span["indices"]}
                    held += len(keys) == 1 and None not in keys
            out.append(dict(clip=u, mode=mode, lag=l, held=held, hits=count))
    dump("clock_deltas", choices)
    dump("time_evaluation", out)
    for mode in ["fixed", "nominal", "scoreboard"]:
        print(
            mode,
            sum(r["held"] for r in out if r["mode"] == mode),
            sum(r["hits"] for r in out if r["mode"] == mode),
        )


if __name__ == "__main__":
    main()
