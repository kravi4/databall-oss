"""Train-only discovery, frozen comparisons and game-level sign inference."""

import hashlib
import json
from pathlib import Path
import platform
import numpy as np
import pandas as pd
import scipy
from scipy.stats import binom

from .metrics import Panel, SEARCH

VERSION = "0.2.0"
POLICIES = ("magnitude", "stability", "balanced", "credit")
DEPTHS = (10, 50, 100, 500)


def digest(frame):
    canonical = frame.sort_values(["game", "possession"]).to_csv(
        index=False, lineterminator="\n"
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def by_adjust(p):
    """Benjamini-Yekutieli step-up adjustment including all reserved slots."""
    p = np.asarray(p, dtype=float)
    n = len(p)
    if not n:
        return []
    order = np.argsort(p)
    r = np.arange(1, n + 1)
    q = np.ones(n)
    q[order] = np.minimum(
        1, np.minimum.accumulate((p[order] * n * np.sum(1 / r) / r)[::-1])[::-1]
    )
    return q.tolist()


def discover(panel, games=4, mass=30):
    family = [k for k in SEARCH if k in panel.names]
    rows = []
    for a, b in panel.candidates():
        pair = panel.pair(a, b, games, mass)
        if pair is None:
            continue
        w = pair.mass.astype(float)
        change = pair.summary()
        err = (
            np.sqrt(
                len(w)
                / (len(w) - 1)
                * np.sum((w[:, None] * (pair.change - change)) ** 2, axis=0)
            )
            / w.sum()
        )
        direct = pair.names.index("direct") if panel.rich else None
        for metric in family:
            j = pair.names.index(metric)
            credit = 0.0
            if panel.rich and metric not in ("team", "turnovers"):
                linked = (pair.events[:, direct] > 0) & (pair.events[:, j] > 0)
                ids = pair.keys[linked, 0]
                n = len(np.unique(ids))
                if n >= 3:
                    weighted = (w / pair.counts[:, 1])[
                        np.searchsorted(pair.games, ids)
                    ].sum()
                    credit = (
                        100
                        * weighted
                        / (w.sum() + 100)
                        * np.sqrt(n / (n + 3))
                        * np.clip(change[j], 0, 1)
                    )
            rows.append(
                dict(
                    source=a,
                    target=b,
                    metric=metric,
                    games=len(w),
                    mass=int(w.sum()),
                    ess=float(w.sum() ** 2 / (w @ w)),
                    delta=float(change[j]),
                    se=float(err[j]),
                    stability=float(
                        change[j] / (1 + err[j]) * np.sqrt(w.sum() / (w.sum() + 100))
                    ),
                    credit=float(credit),
                )
            )
    return rows


def rank(rows, policy):
    """Positive screens only. Equal interleaving visits one lead per channel."""
    if policy not in POLICIES:
        raise ValueError("Unknown retrieval policy")
    field = {"magnitude": "delta", "balanced": "stability"}.get(policy, policy)
    eligible = [i for i, x in enumerate(rows) if x["delta"] > 0 and x[field] > 0]
    queue = sorted(eligible, key=lambda i: (-rows[i][field], i))
    if policy in ("balanced", "credit"):
        counts = {}

        def priority(i):
            key = rows[i]["metric"]
            counts[key] = counts.get(key, 0) + 1
            return counts[key]

        queue.sort(key=priority)
    return queue


def freeze(frame, cutoff):
    """Require sequential game IDs. Never consult later rows to choose a pair."""
    train = frame[frame.game <= cutoff]
    panel = Panel(train)
    rows = discover(panel)
    if not rows:
        raise ValueError("Insufficient discovery support")
    return dict(
        version=VERSION,
        cutoff=int(cutoff),
        train_sha256=digest(train),
        support=dict(games=4, mass=30),
        margin=1,
        alpha=0.05,
        rows=rows,
        orders={method: rank(rows, method) for method in POLICIES},
    )


def score(frame, plan):
    """Rebuild the discovery lock before opening the held panel."""
    if not isinstance(plan, dict) or type(plan.get("cutoff")) is not int:
        raise ValueError("Invalid research plan")
    cutoff = plan["cutoff"]
    locked = freeze(frame, cutoff)
    if locked != plan:
        raise ValueError("Plan or discovery input changed")
    held = frame[frame.game > cutoff]
    if held.game.nunique() < 4:
        raise ValueError("Need at least four later games")
    panel = Panel(held)
    rows = []
    last = None
    for x in locked["rows"]:
        key = x["source"], x["target"]
        if key != last:
            pair = panel.pair(*key, min_games=4, min_mass=30)
            last = key
        row = dict(**x, held=None, p=1.0, hit=False, reversal=False)
        if pair is not None:
            j = pair.names.index(x["metric"])
            h = float(pair.summary()[j])
            diff = pair.change[:, j]
            nonzero = int((abs(diff) > 1e-10).sum())
            if x["delta"] > 0 and nonzero:
                row["p"] = float(binom.sf(int((diff > 1e-10).sum()) - 1, nonzero, 0.5))
            row.update(
                held=h,
                hit=x["delta"] > 0 and h >= 1,
                reversal=x["delta"] > 0 and h <= -1,
            )
        rows.append(row)
    for x, q in zip(rows, by_adjust([r["p"] for r in rows])):
        x.update(q=q, passed=x["hit"] and q <= 0.05)
    stats = []
    for method, indices in locked["orders"].items():
        for k in DEPTHS:
            top = [rows[i] for i in indices[:k]]
            if not top:
                continue
            discounts = 1 / np.log2(np.arange(len(top)) + 2)
            hits = sum(x["hit"] for x in top)
            ideal = min(len(top), sum(x["hit"] for x in rows))
            stats.append(
                dict(
                    policy=method,
                    k=k,
                    returned=len(top),
                    hits=hits,
                    precision=hits / len(top),
                    channels=len({x["metric"] for x in top}),
                    abstentions=sum(x["held"] is None for x in top),
                    reversed=sum(x["reversal"] for x in top),
                    ndcg=float(
                        discounts @ [x["hit"] for x in top] / discounts[:ideal].sum()
                    )
                    if ideal
                    else None,
                )
            )
    losses = {}
    for metric in sorted({r["metric"] for r in rows}):
        group = [r for r in rows if r["metric"] == metric and r["held"] is not None]
        if not group:
            continue
        y = np.array([r["held"] for r in group])
        d = np.array([r["delta"] for r in group])
        m = np.array([r["mass"] for r in group])
        losses[metric] = {
            "n": len(y),
            **{
                name: float(np.sqrt(np.mean((y - pred) ** 2)))
                for name, pred in (
                    ("zero", 0),
                    ("raw", d),
                    ("pooled", d * m / (m + 500)),
                )
            },
        }
    return dict(
        version=VERSION,
        train_sha256=locked["train_sha256"],
        held_sha256=digest(held),
        cutoff=cutoff,
        family=len(rows),
        passed=sum(r["passed"] for r in rows),
        retrieval=stats,
        rmse=losses,
        rows=rows,
    )


def write_bundle(frame, cutoff, destination):
    """Write once. Reusing a directory cannot replace an existing study."""
    plan = freeze(frame, cutoff)
    root = Path(destination)
    root.mkdir(exist_ok=False)

    def save(name, data):
        with (root / name).open("x", encoding="utf-8") as f:
            json.dump(data, f, sort_keys=True, indent=2, allow_nan=False)
            f.write("\n")

    save("plan.json", plan)
    result = score(frame, json.loads((root / "plan.json").read_text()))
    save("results.json", result)
    save(
        "environment.json",
        dict(
            python=platform.python_version(),
            dependencies={m.__name__: m.__version__ for m in (np, pd, scipy)},
            sources={
                p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(Path(__file__).parent.glob("*.py"))
            },
        ),
    )
    with (root / "SHA256SUMS").open("x") as f:
        for name in ("plan.json", "results.json", "environment.json"):
            f.write(
                hashlib.sha256((root / name).read_bytes()).hexdigest()
                + "  "
                + name
                + "\n"
            )
    return {k: v for k, v in result.items() if k != "rows"}
