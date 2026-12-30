"""Retain observed frame windows only. No interpolated identity labels."""

import zipfile
import json
import gzip
import numpy as np
import pandas as pd
from .base import ROOT, save, csv, L


def games():
    for f in sorted((ROOT / "var/court/frames").glob("*.npz")):
        with np.load(f) as h:
            yield (
                2016,
                f.stem,
                h["clock"][:, 0] * 1000 - h["clock"][:, 1],
                h["ids"][:, :, 1],
                h["xy"],
                h["ball"],
            )
    archive = next((ROOT / "var/gamepulse").glob("*.zip"))
    with zipfile.ZipFile(archive) as z:
        for k in sorted(z.namelist()):
            gid = k.split("/")[-2] if "/" in k else ""
            if not k.endswith("tracking.jsonl.gz") or not gid.startswith("002"):
                continue
            t = []
            ids = []
            x = []
            b = []
            with gzip.GzipFile(fileobj=z.open(k)) as src:
                for line in src:
                    if b'"all_ten_and_ball_observed":true' not in line:
                        continue
                    v = json.loads(line)
                    if (
                        not v["period"]
                        or v["game_clock_ms"] is None
                        or v["phase"] != "period"
                    ):
                        continue
                    f = [
                        u
                        for u in v["home_players"] + v["away_players"]
                        if u["on_court"]
                    ]
                    if len(f) != 10 or not v["ball"]:
                        continue
                    t.append(1000 * v["period"] - v["game_clock_ms"] / 1000)
                    ids.append([u["player_id"] for u in f])
                    x.append([u["xyz"][:2] for u in f])
                    b.append(v["ball"]["xyz"])
            if len(t):
                yield (
                    2026,
                    gid,
                    np.array(t),
                    np.array(ids),
                    np.array(x, float),
                    np.array(b, float),
                )


def run():
    shots = {}
    for y in [2016, 2026]:
        s = pd.read_parquet(ROOT / f"var/shotvalue/actions_{y}.parquet").query(
            "shot==1"
        )
        shots.update(dict(list(s.groupby("game_id"))))
    records = []
    counts = []
    for i, (y, g, t, ids, x, b) in enumerate(games()):
        if g not in shots:
            continue
        s = shots[g]
        n = 0
        if i % 50 == 0:
            print(i, y, g, len(t), len(records), flush=True)
        ix = np.argsort(t, kind="stable")
        t, ids, x, b = [a[ix] for a in [t, ids, x, b]]
        for r in s.itertuples():
            goal = r.q * 1000 - r.sec
            j = np.arange(*np.searchsorted(t, [goal - 1.9, goal - 0.2]))
            if not len(j):
                continue
            team = np.array([getattr(r, k) for k in L])
            if len(set(team)) != 10 or r.actor not in team[:5]:
                continue
            eligible = np.all(np.sort(ids[j]) == np.sort(team), axis=1) & (
                b[j, 2] <= 10
            )
            j = j[eligible]
            if not len(j):
                continue
            dist = np.linalg.norm(
                x[j, (ids[j] == r.actor).argmax(1)] - b[j, :2], axis=1
            )
            a = np.argmin(dist + 0.5 * abs(goal - t[j] - 0.85))
            if not dist[a] < 4:
                continue
            frame = j[a]
            d = np.searchsorted(t, t[frame] - 0.4, side="right") - 1
            if (
                d < 0
                or t[frame] - t[d] > 1.25
                or not np.array_equal(np.sort(ids[d]), np.sort(team))
            ):
                continue

            def pos(k):
                return x[k, (team[:, None] == ids[k]).argmax(1)]

            xx = pos(frame)
            prev = pos(d)
            if not np.isfinite([xx, prev]).all():
                continue
            n += 1
            records.append(
                [
                    y,
                    g,
                    r.action_id,
                    r.available_at,
                    r.trusted,
                    r.actor,
                    r.made_points,
                    r.distance,
                    r.three,
                    r.rim,
                    goal - t[frame],
                    dist[a],
                    t[frame] - t[d],
                    int(np.where(team == r.actor)[0][0]),
                    *team,
                    *xx.flatten(),
                    *prev.flatten(),
                ]
            )
        counts.append([y, g, len(t), len(s), n])
        if i == 630:
            print("SportVU complete", len(records))
    save(
        pd.DataFrame(
            records,
            columns="season game_id action_id available_at trusted actor points distance three rim lag ballgap dt actorix".split()
            + L
            + [f"{a}{j}" for a in "xp" for j in range(20)],
        ),
        "coords",
    )
    csv(
        pd.DataFrame(
            counts, columns=["season", "game_id", "frames", "shots", "linked"]
        ),
        "coord_support",
    )


if __name__ == "__main__":
    run()
