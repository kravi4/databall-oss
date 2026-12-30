"""Value in discounted regular season minutes. Realized names never enter prices."""

import numpy as np
import pandas as pd
from ..cba.rules import S
from ..expansion.population import RESULTS


def contract(curve, round_no, delay, protected=0, roll=(), swap=False):
    """Uniform slot prior. roll lists next-year protection cutoffs after nonconveyance."""
    if (
        round_no not in (1, 2)
        or delay < 0
        or not 0 <= protected <= 30
        or (swap and roll)
    ):
        raise ValueError("Invalid pick")
    v = np.asarray(curve[(round_no - 1) * 30 : round_no * 30])
    if len(v) != 30:
        raise ValueError("Need 60 slot prices")
    if swap:
        payoff = np.maximum(v[:, None] - v[None, :], 0).mean(axis=1)
    else:
        payoff = v
    fallback = contract(curve, round_no, 1, roll[0], roll[1:]) if roll else 0
    return (payoff[protected:].sum() + protected * fallback) / 30 / 1.05**delay


def curves(db):
    # Each training label must have three complete league seasons by the prior June.
    drafted = db.sql("""select d.season,d.overall_pick slot,d.person_id,
        sum(coalesce(p.minutes,0)/pow(1.05,coalesce(p.season-d.season,0))) volume
        from 'datasets/specialty/draft/draft_*.parquet' d
        left join player_games p on p.player_id=d.person_id and p.competition='regular_season'
          and p.season between d.season and d.season+2
        where d.season between 2015 and 2026 and d.overall_pick between 1 and 60
        group by all order by 1,2""").df()
    assert not drafted.duplicated(["season", "slot"]).any()
    prices = {}
    rows = []
    for y in S:
        # Freeze before July 1. Delayed 2020 and 2021 finals exclude incomplete years.
        last = y - 2 if y in (2021, 2022) else y - 1
        prior = drafted[drafted.season + 2 <= last]
        slots = np.arange(1, 61)
        w = np.exp(-0.5 * ((slots[:, None] - prior.slot.to_numpy()) / 5) ** 2)
        cold = 5000 * np.exp(-slots / 24)
        raw = (w @ prior.volume.to_numpy() + 4 * cold) / (4 + w.sum(axis=1))
        prices[y] = np.minimum.accumulate(raw).round(8)
        for i, v in enumerate(prices[y], 1):
            rows.append(
                (
                    y,
                    i,
                    len(prior),
                    last if len(prior) else None,
                    v,
                    contract(prices[y], 1 if i <= 30 else 2, 0),
                )
            )
    frame = pd.DataFrame(
        rows, columns="season slot prior_n latest_label value round_mean".split()
    )
    audit = drafted.merge(frame, on=["season", "slot"])
    audit = audit[audit.season.between(2018, 2024)]
    audit.to_csv(
        RESULTS / "franchise_draft_audit.csv", index=False, float_format="%.8f"
    )
    frame.to_csv(RESULTS / "franchise_prices.csv", index=False)
    return prices
