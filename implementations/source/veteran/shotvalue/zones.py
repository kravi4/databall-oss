"""Descriptive breakdown of the tracked sample, separate from the backtests."""

import duckdb
import numpy as np
import pandas as pd
from . import CACHE
from .attention import COLS, residuals


def run():
    with duckdb.connect() as db:
        db.execute("set threads=2")
        cells = db.sql(f"""select player_id,cell,trusted,sum(n)::bigint n,
        sum(attention) attention,sum(pull) pull,sum(tight) tight
        from '{CACHE}/cells_*.parquet' group by all""").df()
    # Decode the leading rim-distance bin in attention.summarize.
    radius_bin = cells.cell // (6 * 4 * 3 * 3 * 2 * 2)
    cells["zone"] = np.select(
        [radius_bin < 2, radius_bin >= 5], ["Interior", "Perimeter"], default="Middle"
    )
    parts = []
    for arm in ("full", "strict"):
        rows = cells[(arm == "full") | cells.trusted]
        reference = rows.groupby("cell")[COLS + ["n"]].sum()
        for zone, subset in rows.groupby("zone"):
            parts.append(
                residuals(subset, reference).reset_index().assign(zone=zone, arm=arm)
            )
    pd.concat(parts).to_csv(CACHE / "zones.csv", index=False)


if __name__ == "__main__":
    run()
