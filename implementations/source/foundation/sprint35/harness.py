"""Scoring accepts only aligned, fixed-roster spans. No reference joins in inference."""

import numpy as np
from itertools import combinations


def norm(v):
    return np.linalg.norm(v, axis=-1)


def idtp(x, y):
    # Exact maximum-weight bipartite matching by subset DP, secondary only.
    n, t, k, _ = x.shape
    w = (norm(x[:, :, :, None] - y[:, :, None]) <= 5).sum(1)
    dp = {0: np.zeros(n, int)}
    for i in range(k):
        for cols in combinations(range(k), i + 1):
            mask = sum(1 << j for j in cols)
            dp[mask] = np.maximum.reduce(
                [dp[mask ^ (1 << j)] + w[:, i, j] for j in cols]
            )
    return dp[(1 << k) - 1]


def score(x, y, pair):
    if x.shape != y.shape or y.shape[2:] != (10, 2) or not np.isfinite(y).all():
        raise ValueError("incomplete reference")
    if (
        pair.shape != (len(x), 2)
        or (pair[:, 0] == pair[:, 1]).any()
        or (pair < 0).any()
        or (pair >= 10).any()
    ):
        raise ValueError("pair")
    d = norm(x - y)
    hit = d <= 5
    two = np.take_along_axis(hit, pair[:, None, :], axis=2).all((1, 2))
    allten = hit.all((1, 2))
    assert np.all(~allten | two)
    return allten, two, d, idtp(x, y)


def segments(pts, clock, live, cut, period, rosters):
    """Consume observed OCR, edit and lineup records. Never span a discontinuity."""
    if not np.all(np.diff(pts) > 0):
        raise ValueError("PTS")
    if len(rosters) != len(pts) or any(
        len(set(q)) != 10 or len(q) != 10 for q in rosters
    ):
        raise ValueError("roster")
    boundary = np.r_[
        True,
        (np.diff(clock) >= 0)
        | (np.diff(period) != 0)
        | (np.diff(pts) > 0.1)
        | np.any(rosters[1:] != rosters[:-1], axis=1)
        | ~live[:-1],
    ]
    return np.where(live, np.cumsum(boundary | cut), -1)


def match(pts, anchors, check, physical, tol=0.020):
    """One uninterrupted segment. Inputs in seconds. Reject ambiguous joins."""
    if len(anchors) < 2 or len(check) < 1 or len(physical) < 1:
        raise ValueError("support")
    if not all(
        np.isfinite(v).all() and np.all(np.diff(v) > 0)
        for v in [pts, *anchors.T, physical]
    ):
        raise ValueError("clock")
    if np.intersect1d(check[:, 0], anchors[:, 0]).size:
        raise ValueError("reused anchor")
    slope = np.diff(anchors[:, 1]) / np.diff(anchors[:, 0])
    if np.any(abs(slope - 1) > 0.02):
        raise ValueError("speed")
    convert = lambda v: np.interp(v, *anchors.T, left=np.nan, right=np.nan)
    if not np.all(abs(convert(check[:, 0]) - check[:, 1]) <= tol):
        raise ValueError("holdout")
    d = abs(convert(pts)[:, None] - physical)
    if not np.all((d <= tol).sum(1) == 1):
        raise ValueError("unsupported")
    ix = d.argmin(1)
    if not np.all(np.diff(ix) > 0):
        raise ValueError("duplicate")
    return ix


def court(x, reverse):
    return np.array([94.0, 50.0]) - x if reverse else x.copy()


def join(parts):
    """Logical AND across eligible spans of a single complete possession."""
    return bool(parts) and all(v is True for v in parts)


def native(frame, pts_ns, event, tokens):
    """Stream interface consumes annotated states, never infers missing identities."""
    if (
        frame.ndim != 3
        or frame.shape[2] != 3
        or frame.dtype != np.uint8
        or not isinstance(pts_ns, int)
    ):
        raise ValueError("native pixel or time contract")
    if event not in ("live", "replay", "ad", "stop", "cut", "sub"):
        raise ValueError("unknown")
    if event != "live":
        return None
    if len(set(tokens)) != 10 or len(tokens) != 10 or None in tokens:
        raise ValueError("identity")
    return pts_ns, frame, tuple(tokens)


def ledger(expected, references, forecasts):
    """references[pid] is a list of (truth,pair) batches of one, or a frozen exclusion reason."""
    if set(expected) != set(references) or len(expected) != len(references):
        raise ValueError("denominator")
    rows = []
    for pid in expected:
        parts = references[pid]
        if isinstance(parts, str) and parts:
            rows.append((pid, parts, None, None, 0))
            continue
        if not parts:
            raise ValueError("support")
        one = []
        two = []
        missing = 0
        for j, (y, pair) in enumerate(parts):
            x = forecasts.get((pid, j), np.full_like(y, np.nan, dtype=float))
            missing += int((~np.isfinite(x).all(-1)).sum())
            a, b, _, _ = score(x, y, pair)
            one.append(bool(a.item()))
            two.append(bool(b.item()))
        rows.append((pid, "", join(one), join(two), missing))
    return rows
