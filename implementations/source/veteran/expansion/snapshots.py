"""Reuse one strictly backward-looking league fit per month for new acquisitions."""

from threadpoolctl import threadpool_limits
import pandas as pd
from ..impact import read, history, rates, memberships, rapm
from .population import CACHE


def dates(pk):
    # Offseason forecasts use completed prior regular-season data.
    dt = pd.to_datetime(pk.move_date)
    return dt.dt.to_period("M").dt.start_time.dt.date


@threadpool_limits.wrap(limits=1)
def build():
    pk = pd.read_parquet(CACHE / "expanded.parquet")
    pk["snapshot"] = dates(pk)
    frames = []
    games = read("matchups")
    box = read("style")
    for year, date in sorted(set(zip(pk.season, pk.snapshot))):
        for arm in ("full", "strict"):
            cutoff = pd.Timestamp(date, tz="UTC")
            g = history(games, year, date, cutoff, arm)
            if len(g) == 0:
                continue
            b = history(box, year, date, cutoff, arm)
            p, mins = rates(b)
            probs = (
                memberships(p, mins, 10)[0]
                if (mins >= 100).sum() >= 20
                else pd.DataFrame(0.1, index=p.index, columns=range(10))
            )
            prof = rapm(g).join(probs.add_prefix("role_"), how="outer").reset_index()
            frames.append(
                prof.assign(
                    snapshot=date,
                    arm=arm,
                    season=year,
                    latest=max(g.available_at.max(), b.available_at.max()),
                )
            )
        print(year, date, flush=True)
    pd.concat(frames, ignore_index=True).to_parquet(
        CACHE / "snapshots.parquet", index=False
    )


if __name__ == "__main__":
    build()
