"""Half-court geometry from the measured SportVU sample. Never label a play call."""

from pathlib import Path
import numpy as np
import pandas as pd
from . import CACHE
from ..shotvalue.attention import assignments
from ..statrapm.fit import LINE


def lane_margin(ball, receivers, defenders):
    """Nearest defender to the interior of each pass segment in feet."""
    line = receivers - ball[:, None, :]
    vec = defenders[:, None, :, :] - ball[:, None, None, :]
    frac = (vec * line[:, :, None, :]).sum(-1) / np.maximum(
        (line**2).sum(-1)[:, :, None], 1e-6
    )
    dist = np.linalg.norm(vec - frac[:, :, :, None] * line[:, :, None, :], axis=-1)
    return np.where((frac > 0.12) & (frac < 0.88), dist, np.inf).min(-1)


def sample(file, g, episodes=None):
    with np.load(file, allow_pickle=False) as d:
        c, ids, xy, b = [d[k] for k in ("clock", "ids", "xy", "ball")]
    start = (1000 * g.q - g.start_sec).to_numpy()
    end = (1000 * g.q - g.end_sec).to_numpy()
    when = 1000 * c[:, 0] - c[:, 1]
    index = np.searchsorted(start, when, side="right") - 1
    off = ids[:, :, 0] == g.team.to_numpy()[index, None]
    de = ids[:, :, 0] == g.opponent.to_numpy()[index, None]
    left = (xy[:, :, 0] < 47).sum(1)
    valid = (
        (index >= 0)
        & (when > start[index])
        & (when < end[index])
        & (off.sum(1) == 5)
        & (de.sum(1) == 5)
    )
    valid &= ((left >= 8) & (b[:, 0] < 47)) | ((left <= 2) & (b[:, 0] > 47))
    valid &= (
        np.sort(ids[:, :, 1], axis=1) == np.sort(g[LINE].to_numpy()[index], axis=1)
    ).all(1)
    valid &= ((xy >= 0) & (xy <= [94, 50])).all((1, 2)) & (
        (b >= 0) & (b <= [94, 50, 7.5])
    ).all(1)
    ix = np.flatnonzero(valid)

    def group(mask):
        ix2 = np.where(mask[ix])[1].reshape(-1, 5)
        order = np.argsort(ids[ix[:, None], ix2, 1], axis=1)
        cols = np.take_along_axis(ix2, order, axis=1)
        return ids[ix[:, None], cols, 1], xy[ix[:, None], cols]

    oname, a = group(off)
    dname, d = group(de)
    ball = b[ix, :2]
    hoop = np.column_stack([np.where(left[ix] >= 8, 5.25, 88.75), np.full(len(ix), 25)])
    reach = np.linalg.norm(a - ball[:, None], axis=2)
    dist = np.linalg.norm(d[:, :, None] - a[:, None], axis=3)
    near = dist.min(1)
    handler = reach.argmin(1)
    sort = np.sort(reach, axis=1)
    clean = (sort[:, 0] < 3.5) & ((sort[:, 1] - sort[:, 0]) > 0.65)
    h = np.arange(5) == handler[:, None]
    receiver = (~h) & clean[:, None]
    eligible = receiver & (reach > 6)
    lane = lane_margin(ball, a, d)
    wide = (near >= 6) & eligible
    threat = (np.linalg.norm(a - hoop[:, None], axis=2) > 21) & receiver
    guard = dist.argmin(1)
    opp = dist.argmin(2)
    chaser = guard[np.arange(len(a)), handler]
    next_to_guard = dist[np.arange(len(a)), chaser]
    # Proximity to the ball handler and his nearest defender is a screen candidate only.
    candidate = receiver & (reach <= 8) & (next_to_guard < 3.5)
    continuous = (
        (np.diff(when[ix]) > 0) & (np.diff(when[ix]) <= 0.8) & (np.diff(index[ix]) == 0)
    )
    continuous &= (np.diff(oname, axis=0) == 0).all(1) & (
        np.diff(dname, axis=0) == 0
    ).all(1)
    motion = np.r_[False, continuous][:, None] & clean[:, None]
    nearest = dist.min(2)
    changed = opp != np.roll(opp, 1, axis=0)
    closing = (np.roll(nearest, 1, axis=0) > 6) & (nearest < 4) & ~changed
    to_ball = np.linalg.norm(d - ball[:, None], axis=2)
    rim = np.linalg.norm(d - hoop[:, None], axis=2)
    helping = (to_ball < 6) & (rim < 12) & (np.arange(5) != chaser[:, None])
    if episodes is not None:
        # Keep repeated proximity and inspect the same players roughly 1.5 s later.
        row, col = np.nonzero(
            candidate
            & np.roll(candidate, 1, axis=0)
            & motion
            & (handler == np.roll(handler, 1))[:, None]
        )
        future = np.minimum(
            np.searchsorted(when[ix], when[ix[row]] + 1.35), len(ix) - 1
        )
        ok = (
            (index[ix[row]] == index[ix[future]])
            & (when[ix[future]] - when[ix[row]] <= 2.0)
            & (when[ix[future]] - when[ix[row]] >= 1.35)
        )
        ok &= (oname[row] == oname[future]).all(1) & (dname[row] == dname[future]).all(
            1
        )
        row, col, future = row[ok], col[ok], future[ok]
        ballhandler = handler[row]
        radial = np.linalg.norm(a - hoop[:, None, :], axis=2)
        delta = radial[future, col] - radial[row, col]
        old = guard[row, ballhandler]
        new = guard[future, ballhandler]
        events = pd.DataFrame(
            dict(
                game_id=file.stem,
                source_row=g.source_row.to_numpy()[index[ix[row]]],
                moment=when[ix[row]],
                follow=when[ix[future]],
                screener=oname[row, col],
                handler=oname[row, ballhandler],
                defender=dname[row, old],
                toward_rim=delta <= -4,
                away_from_rim=delta >= 4,
                handler_drive=radial[future, ballhandler] - radial[row, ballhandler]
                <= -5,
                guard_change=old != new,
                guard_exchange=(old != new)
                & (guard[future, col] == old)
                & (guard[row, col] == new),
                handler_gain=near[future, ballhandler] - near[row, ballhandler],
                screener_receives=(handler[future] == col) & clean[future],
            )
        )
        episodes.append(events.drop_duplicates(["source_row", "screener", "handler"]))

    def counts(keys, features):
        return (
            pd.DataFrame({k: v.ravel().astype(float) for k, v in features.items()})
            .groupby(keys.ravel())
            .sum()
        )

    offense = counts(
        oname,
        dict(
            offball=receiver,
            lane_n=eligible,
            available_lane=(lane > 3) & wide,
            screened_lane=(lane <= 2) & wide,
            attention=assignments(dist).sum(1) * receiver,
            perimeter_tight=threat & (near < 4),
            perimeter_n=threat,
            screen_near=candidate,
            handle=h & clean[:, None],
            crowded=h & clean[:, None] & ((to_ball < 6).sum(1) >= 2)[:, None],
        ),
    )
    defense = counts(
        dname,
        dict(
            def_n=np.broadcast_to(clean[:, None], nearest.shape),
            help_near=helping & clean[:, None],
            pair_n=np.broadcast_to(motion, nearest.shape),
            nearest_changed=changed & motion,
            close_gap=closing & motion,
        ),
    )
    data = offense.join(defense, how="outer").fillna(0)
    return (
        data.rename_axis("player_id")
        .reset_index()
        .assign(
            game_id=file.stem,
            available_at=g.available_at.iloc[0],
            trusted=g.trusted.iloc[0],
        )
    )


def run():
    groups = pd.read_parquet(
        "var/court/chains.parquet", filters=[("season", "=", 2016)]
    ).groupby("game_id")
    out = []
    episodes = []
    for i, file in enumerate(sorted(Path("var/court/frames").glob("*.npz")), 1):
        out.append(sample(file, groups.get_group(file.stem), episodes))
        if i % 100 == 0:
            print(i, flush=True)
    pd.concat(episodes, ignore_index=True).to_parquet(
        CACHE / "candidates.parquet", index=False
    )
    result = pd.concat(out, ignore_index=True)
    result.to_parquet(CACHE / "geometry.parquet", index=False)
    print(len(out), len(result), result.offball.sum())


if __name__ == "__main__":
    run()
