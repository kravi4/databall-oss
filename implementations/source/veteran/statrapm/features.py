"""Before/after rotation changes, held fixed across the model comparisons."""

import numpy as np
import pandas as pd
from .archive import CACHE, OUT
from .fit import SHOTS, ENDS

RESULTS = OUT.parent.parent / "results"
KEY = ["move_date", "team_id", "arm"]
SAMPLE = ["snapshot", "season", "arm", "player_id"]
OFF = ["off_" + s for s in SHOTS + ENDS]
DEF = ["suppress_" + s for s in SHOTS + ENDS]
AMP = ["amp_" + s for s in SHOTS]
DIRECT = ["direct_" + s for s in SHOTS]
RATES = OFF + DEF + AMP + DIRECT


def load(name):
    return pd.read_csv(RESULTS / (name + ".csv"), parse_dates=["move_date"])


def profiles(frame):
    frame = frame.copy()
    frame["snapshot"] = pd.to_datetime(
        frame.move_date.dt.strftime("%Y-%m-01"), utc=True
    )
    rates = pd.read_parquet(CACHE / "profiles.parquet")
    x = frame.merge(
        rates[SAMPLE + RATES + ["latest", "off_fga", "own_fga"]],
        on=SAMPLE,
        how="left",
        validate="many_to_one",
    )
    assert not (x.latest >= x.snapshot).any()
    x["rated"] = x.latest.notna().astype(float)
    x[RATES] = x[RATES].fillna(0)
    t = pd.read_parquet(CACHE / "tracking.parquet")
    fields = [c for c in t if c not in ["season", "player_id"]]
    t = t.rename(columns={c: "trk_" + c for c in fields})
    t["arm"] = "full"
    x = x.merge(
        t, on=["player_id", "arm", "season"], how="left", validate="many_to_one"
    )
    names = ["trk_" + c for c in fields]
    x[names] = x[names].fillna(0.0)
    return x, names


def allocation(weights, amount):
    # Upper bound each modeled player at 42 minutes. Neutral replacement
    # minutes fill the balance in early or very thin windows.
    w = np.asarray(weights, float)
    assigned = np.zeros_like(w)
    while amount > 1e-8 and w.sum() > 0:
        share = amount * w / w.sum()
        capped = share > 42
        if not capped.any():
            assigned += share
            break
        assigned[capped] = 42
        amount -= 42 * capped.sum()
        w = np.where(capped, 0, w)
    return assigned


def rotation():
    roster = pd.read_parquet(CACHE / "roster.parquet")
    roster["move_date"] = pd.to_datetime(roster.move_date)
    roster = roster.merge(
        load("expanded_features")[KEY + ["season"]], on=KEY, validate="many_to_one"
    )
    frames = []
    for _, g in roster.groupby(KEY):
        demand = g.demand.to_numpy()
        if demand.sum() > 240:
            raise ValueError("excess demand")
        frames.append(
            g.assign(
                before=allocation(g.workload, 240),
                after=demand + allocation(g.retained, 240 - demand.sum()),
            )
        )
    r, tracking = profiles(pd.concat(frames, ignore_index=True))
    cols = RATES + tracking + ["rated"]
    stats = r[cols].mul((r.after - r.before) / 48, axis=0)
    pairs = pd.concat([r[KEY], stats], axis=1).groupby(KEY, as_index=False).sum()
    audit = r[
        KEY
        + [
            "season",
            "snapshot",
            "latest",
            "player_id",
            "before",
            "after",
            "rated",
            "trk_coverage",
        ]
    ]
    audit.to_csv(OUT / "rotation.csv", index=False, float_format="%.6f")
    return pairs, tracking
