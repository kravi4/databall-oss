"""Post-hoc oracle diagnostics. This file may read references, never imported by tracking."""

from evaluate import m
from sensors import *


def scores(a, labs, spans, lag, kind):
    z = []
    hits = 0
    issued = 0
    for i, r in enumerate(labs):
        if not r:
            z.append({})
            continue
        f = a[i + lag] if 0 <= i + lag < len(a) else {}
        y = r["true"]
        if kind and f:
            d = cdist([pt for k, pt in f.values()], list(y.values()))
            x, w = linear_sum_assignment(np.minimum(1e3, np.where(d > 5, 1e3, d)))
            z.append(
                {
                    list(y)[j]: list(y)[j] if kind == 2 else list(f.values())[k][0]
                    for k, j in zip(x, w)
                    if d[k, j] <= 5
                }
            )
        else:
            z.append(
                {
                    n: k
                    for n, (k, xy) in f.items()
                    if n in y and math.dist(xy, y[n]) <= 5
                }
            )
        hits += len(z[-1])
        issued += len(f)

    def held(prefix):
        value = 0
        for s in spans:
            for n in s["ids"]:
                t = [z[j].get(n) for j in s["indices"][prefix:]]
                value += not t or None not in t and len(set(t)) == 1
        return value

    return (held(0), hits, -abs(lag + 2), lag, *[held(k) for k in [1, 3, 5, 10]])


def main():
    data = read("fixture")
    results = []
    extra = []
    for u in sorted(data["data"]):
        a = m(json.load(gzip.open("runs/" + u + ".gz"))[0]["v22"])
        labels = data["data"][u]["labels"]
        spans = [s for s in data["spans"] if s["clip"] == u and s["hz"] == 5]
        for tag, kind, ls in [
            ("full", 0, [-2]),
            ("oracle_clip_lag", 0, range(-7, 4)),
            ("oracle_identity_same_track", 1, [-2]),
            ("oracle_identity_relink", 2, [-2]),
            ("oracle_time_identity_relink", 2, range(-7, 4)),
        ]:
            b = max(scores(a, labels, spans, lag, kind) for lag in ls)
            results.append(
                dict(
                    clip=u,
                    model=tag,
                    held=b[0],
                    hits=b[1],
                    lag=b[3],
                    prefix1=b[4],
                    prefix3=b[5],
                    prefix5=b[6],
                    prefix10=b[7],
                )
            )
        for s in data["spans"]:
            if s["clip"] != u or s["hz"] != 1:
                continue
            for n in s["ids"]:
                p = [
                    (
                        a[j - 2][n][0]
                        if j >= 2
                        and n in a[j - 2]
                        and math.dist(a[j - 2][n][1], labels[j]["true"][n]) <= 5
                        else None
                    )
                    for j in [5 * t + 2 for t in s["indices"]]
                ]
                extra.append(
                    dict(
                        clip=u,
                        poss=s["id"],
                        player=n,
                        held=int(None not in p and len(set(p)) == 1),
                    )
                )
    dump("oracle_clips", results)
    dump("supplemental_1hz", extra)
    out = []
    for tag in dict.fromkeys(r["model"] for r in results):
        a = [r for r in results if r["model"] == tag]
        out.append(
            dict(
                model=tag,
                **{
                    k: sum(r[k] for r in a)
                    for k in (
                        "held",
                        "hits",
                        "prefix1",
                        "prefix3",
                        "prefix5",
                        "prefix10",
                    )
                },
            )
        )
    dump("oracle_summary", out)


if __name__ == "__main__":
    main()
