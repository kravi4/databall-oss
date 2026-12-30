"""Reference-only evaluation. Outputs never enter the tracker."""

from links import *
import itertools, sys
from scipy.stats import binomtest


def m(rows):
    return [{n: (k, [x, y]) for n, k, x, y in r["p"]} for r in rows]


def length(bits):
    return max([0] + [len(list(g)) for v, g in itertools.groupby(bits) if v])


def evaluate():
    ids = sorted(p.stem for p in Path("runs").glob("*.gz"))
    assert len(ids) == 84 or "--partial" in sys.argv
    data = read("fixture")
    old = json.load(gzip.open("baseline/predictions.json.gz"))
    refs = {c["id"]: c["reference"] for c in json.load(open("inputs/manifest.json"))}
    summary = defaultdict(Counter)
    streak = defaultdict(Counter)
    spans = []
    clips = []
    details = []
    frames = []
    stats = []
    errors = defaultdict(list)
    thresholds = [1, 2, 3, 5, 7.5, 10]
    for u in ids:
        new, audit = json.load(gzip.open("runs/" + u + ".gz"))
        stats.append(audit)
        if Path("iteration",u+".gz").exists():new.update(json.load(gzip.open("iteration/"+u+".gz"))[0])
        if Path("forecast", u + ".gz").is_file():
            new["cross_cut"] = json.load(gzip.open("forecast/" + u + ".gz"))
        labels = data["data"][u]["labels"]
        strict = [s for s in data["spans"] if s["clip"] == u and s["hz"] == 5]
        candidates = {**{k: old[k][u] for k in ("v14", "v15", "v16", "v17")}, **new}
        for tag, seq in candidates.items():
            assert len(seq) == 100
            pred = m(seq)
            z = Counter(
                clips=1,
                eligible=0,
                hits=0,
                issued=0,
                possessions=len(strict),
                spans=0,
                success=0,
                started=0,
                ten_eligible=0,
                ten_held=0,
            )
            hist = Counter()
            good = Counter()
            prev = {}
            matched = []
            support = []
            allerr = []
            run = defaultdict(Counter)
            for i, l in enumerate(labels):
                y = l["true"] if l else {}
                p = pred[i - 2] if i >= 2 and l else {}
                if i >= 2 and l:
                    assert len(p) == len(seq[i - 2]["p"]) <= 10
                err = {
                    n: math.dist(p[n][1], x) if n in p else math.inf
                    for n, x in y.items()
                }
                ok = {n: p[n][0] for n, e in err.items() if e <= 5}
                z.update(eligible=len(y), hits=len(ok), issued=len(p))
                matched.append(ok)
                support.append(err)
                allerr.extend(err.values())
                if i < 2:
                    continue
                hist = {n: hist.get(n, 0) + 1 for n in y}
                good = {
                    n: good.get(n, 0) + 1 if prev.get(n) == k else 1
                    for n, k in ok.items()
                }
                prev = ok
                for dest, values in [("eligible", hist), ("success", good)]:
                    for val in values.values():
                        run[dest][val] += 1
            for group in ["All", refs[u]]:
                errors[tag, group].extend(allerr)
                for k in (3, 5, 10, 15, 25, 50, 75, 100):
                    for key in ["eligible", "success"]:
                        streak[tag, group, k][key] += sum(
                            v for n, v in run[key].items() if n >= k
                        )
            for s in strict:
                held = 0
                for n in s["ids"]:
                    ix = s["indices"]
                    series = [matched[j].get(n) for j in ix]
                    fail = next(
                        (
                            t
                            for t, k in enumerate(series)
                            if k is None or k != series[0]
                        ),
                        -1,
                    )
                    valid = [v is not None for v in series]
                    recovery = (
                        next(
                            (j - fail for j in range(fail + 1, len(valid)) if valid[j]),
                            None,
                        )
                        if fail >= 0
                        else None
                    )
                    z["started"] += valid[0]
                    z["spans"] += 1
                    z["success"] += fail < 0
                    held += fail < 0
                    r = dict(
                        clip=u,
                        ref=refs[u],
                        model=tag,
                        poss=s["id"],
                        player=n,
                        samples=len(ix),
                        held=int(fail < 0),
                        first_break=fail,
                    )
                    spans.append(r)
                    if tag in ("v17", "v27"):
                        j = ix[fail] if fail >= 0 else ix[-1]
                        d = pred[j - 2] if j >= 2 else {}
                        target = labels[j]["true"][n]
                        distance, nearest = min(
                            [(math.dist(x, target), k) for k, (_, x) in d.items()]
                            + [(999, "")]
                        )
                        reason = (
                            "held"
                            if fail < 0
                            else (
                                "boundary"
                                if j < 2
                                else (
                                    "missing"
                                    if n not in d
                                    else (
                                        "track_change"
                                        if support[j][n] <= 5
                                        else "position"
                                    )
                                )
                            )
                        )
                        details.append(
                            dict(
                                **r,
                                ref_index=j,
                                video_ms=(j - 2) * 200 + 100,
                                reason=reason,
                                nearest=nearest,
                                nearest_ft=round(distance, 2) if nearest else "",
                                target=target,
                                predicted=d.get(n, ["", None])[1],
                                visibility=(
                                    seq[j - 2].get("visibility", {}).get(n, "")
                                    if j >= 2
                                    else ""
                                ),
                                source=(
                                    seq[j - 2].get("source", {}).get(n, "")
                                    if j >= 2
                                    else ""
                                ),
                                correct=sum(valid),
                                longest=length(valid),
                                longest_missing=length([not x for x in valid]),
                                recover_s=recovery / 5 if recovery else "",
                                fragments=sum(
                                    a and not b for a, b in zip(valid[1:], valid)
                                ),
                            )
                        )
                        for t, idx in enumerate(ix):
                            frames.append(
                                dict(
                                    model=tag,
                                    poss=s["id"],
                                    player=n,
                                    sample=t,
                                    correct=int(valid[t]),
                                    survived=int(fail < 0 or fail > t),
                                )
                            )
                # per-window success counts recomputed from spans to handle repeated possession identifiers
                z["ten_eligible"] += int(s["all_players"])
                z["ten_held"] += int(s["all_players"] and held == 10)
            clips.append(dict(clip=u, model=tag, ref=refs[u], **z))
            for g in ["All", refs[u]]:
                summary[tag, g].update(z)
    scores = []
    for (tag, g), z in summary.items():
        a = np.array(errors[tag, g])
        e = a[np.isfinite(a)]
        scores.append(
            dict(
                model=tag,
                group=g,
                **z,
                continuous_pct=100 * z["success"] / max(1, z["spans"]),
                recall_pct=100 * z["hits"] / z["eligible"],
                precision_pct=100 * z["hits"] / max(1, z["issued"]),
                mae=e.mean(),
                rmse=np.sqrt(np.mean(e**2)),
                p50=np.median(e),
                p95=np.percentile(e, 95),
                **{f"r{r}": np.mean(a <= r) for r in thresholds},
            )
        )
        if g == "All":
            print(
                tag,
                z["success"],
                z["started"],
                z["hits"],
                z["issued"],
                round(np.mean(a <= 5) * 100, 3),
                flush=True,
            )
    out = Path("pilot") if len(ids) < 84 else O
    out.mkdir(exist_ok=True)
    for name, rows in [
        ("scores", scores),
        ("spans", spans),
        ("clips", clips),
        ("breaks", details),
        ("performance", stats),
        ("survival", frames),
        (
            "streaks",
            [
                dict(
                    model=t,
                    group=g,
                    seconds=k / 5,
                    **z,
                    pct=100 * z["success"] / z["eligible"] if z["eligible"] else "",
                )
                for (t, g, k), z in streak.items()
            ],
        ),
    ]:
        with (out / (name + ".csv")).open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    if len(ids) != 84:
        return
    for r in csv.DictReader(open("baseline/scores.csv")):
        t = r["model"]
        if t not in ("v14", "v15", "v16", "v17"):
            continue
        z = summary[t, r["group"]]
        assert all(int(r[k]) == v for k, v in z.items())
    for r in csv.DictReader(open("baseline/streaks.csv")):
        if r["model"] not in ("v14", "v15", "v16", "v17"):
            continue
        z = streak[r["model"], r["group"], int(r["seconds"]) * 5]
        assert all(int(r[k]) == v for k, v in z.items())
    for r in csv.DictReader(open("baseline/spans.csv")):
        if r["model"] in ("v14", "v15", "v16", "v17"):
            assert any(all(str(s[k]) == v for k, v in r.items()) for s in spans)
    assert len(details) == 160
    paired = []
    for key in ["clip", "poss"]:
        groups = defaultdict(lambda: np.zeros(2))
        for r in details:
            groups[r[key][:10] if key == "clip" else r[key]] += [
                r["held"] * (1 if r["model"] == "v27" else -1),
                0.5,
            ]
        a = np.array(list(groups.values()))
        rng = np.random.default_rng(22)
        samples = a[rng.integers(len(a), size=(10000, len(a)))].sum(1)
        delta = samples[:, 0] / samples[:, 1]
        paired.append(
            dict(
                group="game" if key == "clip" else key,
                clusters=len(a),
                low=np.quantile(delta, 0.025),
                high=np.quantile(delta, 0.975),
            )
        )
    dump("bootstrap", paired)
    A, B = [
        {(r["poss"], r["player"]) for r in details if r["model"] == k and r["held"]}
        for k in ("v17", "v27")
    ]
    print(
        "vs v17 gained/lost",
        B - A,
        A - B,
        "p",
        binomtest(len(B - A), len(A ^ B)).pvalue if A ^ B else 1,
    )


if __name__ == "__main__":
    evaluate()
