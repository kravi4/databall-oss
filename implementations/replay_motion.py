"""Evaluate aligned named predictions, never infer a new assignment from truth."""

import numpy as np
from portable import motion
from replay_stats import check, require


def broadcast(g, kind, number):
    if kind == "detection":
        check(g, "image", "truth ref_hits ref_boxes alt_hits alt_boxes")
        require((g.truth > 0).all(), "empty reference")
        require(
            (g.drop(columns="image") % 1 == 0).all().all(),
            "expected integer detection counts",
        )
        out = {}
        for name in ["ref", "alt"]:
            hits, boxes = g[name + "_hits"], g[name + "_boxes"]
            require(
                (hits >= 0).all() and (hits <= boxes).all() and (hits <= g.truth).all(),
                "invalid detection counts",
            )
            out[name] = dict(
                recall=hits.sum() / g.truth.sum(),
                f1=2 * hits.sum() / (boxes.sum() + g.truth.sum()),
            )
        return out
    check(g, "span frame", "frame x y rx ry ax ay", "ref_valid alt_valid")
    out = {}
    oracle = []
    for model, code in [("reference", "r"), ("challenger", "a")]:
        rows = []
        for _, v in g.sort_values("frame").groupby("span"):
            require(
                len(v) >= 2 and (np.diff(v.frame) == 1).all(),
                "retain every frame in span",
            )
            truth = [{"true": {0: [x, y]}} for x, y in zip(v.x, v.y)]
            prefix = "ref" if code == "r" else "alt"
            a = [
                {0: (k, [x, y])} if ok else {}
                for x, y, k, ok in zip(
                    v[code + "x"],
                    v[code + "y"],
                    v[prefix + "_token"],
                    v[prefix + "_valid"],
                )
            ]
            retained, hits, *_ = motion.scores(
                a, truth, [dict(ids=[0], indices=range(len(v)))], 0, 0
            )
            dist = np.hypot(v[code + "x"] - v.x, v[code + "y"] - v.y)
            valid = v[prefix + "_valid"].astype(bool)
            correct = (dist <= 5) & valid
            rows.append(
                [
                    correct.iloc[0],
                    hits,
                    retained,
                    len(v),
                    int(correct.all()),
                    motion.length(~correct),
                    dist[valid].sum(),
                    valid.sum(),
                ]
            )
            if number == 37:
                oracle.append(correct.to_numpy())
        first, hits, held, n, allpoints, longest, error, issued = np.array(
            rows, dtype=float
        ).sum(0)

        out[model] = dict(
            start=first,
            points=hits / n,
            retained=held,
            spans=len(rows),
            mean_error_issued=error / issued if issued else None,
            issued=issued / n,
            mean_longest_failure=longest / len(rows),
            lost_to_switch=allpoints - held,
        )
    if number == 37:
        k = len(oracle) // 2
        out["hindsight_spans_ignoring_token"] = sum(
            int((x | y).all()) for x, y in zip(oracle[:k], oracle[k:])
        )
    return out


def simulate(g, kind, number):
    check(g, "play frame slot", "frame slot x y rx ry ax ay", "hidden")
    k = {"single": 1, "pair": 2, "ten": 10, "masked": 11}[kind]
    require(
        g.frame.isin(range(40)).all() and g.slot.isin(range(k)).all(),
        "unexpected frame or slot",
    )
    g = g.sort_values(["play", "frame", "slot"])
    groups = g.groupby("play", sort=False)
    require(
        (groups.size() == 40 * k).all() and (groups.scenario.nunique() == 1).all(),
        "incomplete play or mixed scenario",
    )
    labels = groups.scenario.first().to_numpy()
    mask = g.hidden.to_numpy(bool).reshape(-1, 40, k)
    require(
        mask.any((1, 2)).all() and (kind == "masked" or mask.all()),
        "invalid evaluated support",
    )

    def xy(code):
        return g[[code + "x", code + "y"]].to_numpy(float).reshape(-1, 40, k, 2)

    y = xy("")
    details = {}
    paths = []
    peaks = []
    for code, label in [("r", "reference"), ("a", "challenger")]:
        x = xy(code)
        d = motion.norm(x - y)
        hit = (d <= 5) | ~mask
        success = hit.all((1, 2))
        peak = np.where(mask, d, 0).max((1, 2))
        paths.append(success)
        peaks.append(peak)
        n = max(1, int(np.ceil(0.1 * len(d))))
        r = dict(
            complete=int(success.sum()),
            continuity=success.mean(),
            point_accuracy=hit[mask].mean(),
            rmse_feet=np.sqrt((d[mask] ** 2).mean()),
            worst_tenth_max_ft=np.sort(peak)[-n:].mean(),
            by_scenario={s: success[labels == s].mean() for s in sorted(set(labels))},
        )
        if kind == "masked":
            results = [motion.metric(a, b, m) for a, b, m in zip(x, y, mask)]
            r["mean_final_error"] = np.mean([z[2] for z in results])
        if kind == "ten":
            ten, pair, *_ = motion.score(x, y, np.tile([0, 1], (len(y), 1)))
            require(np.array_equal(ten, success), "whole-roster disagreement")
            r.update(pair_complete=int(pair.sum()), pair_only=int((pair & ~ten).sum()))
        if kind == "pair":
            r["max_gap_frames"] = int(motion.failure(hit.all(2)).max())
        details[label] = r
    ref, alt = paths
    delta = alt.astype(float) - ref
    details.update(
        plays=len(ref),
        rescued=int((alt & ~ref).sum()),
        lost=int((ref & ~alt).sum()),
        delta=delta.mean(),
    )
    if len(ref) > 1:
        rng = np.random.default_rng(7000 + number)
        values = np.concatenate(
            [
                delta[rng.integers(len(ref), size=(32, len(ref)))].mean(1)
                for _ in range(32)
            ]
        )
        details["paired_play_interval"] = np.quantile(values, [0.025, 0.975]).tolist()
    if number == 47:
        details["tail_overlap"] = (
            len(set(np.argsort(peaks[0])[-n:]) & set(np.argsort(peaks[1])[-n:])) / n
        )
    return details
