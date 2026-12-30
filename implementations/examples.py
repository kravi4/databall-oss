"""Five entirely fictional input tables. Write one CSV to stdout."""

import argparse
import sys
import pandas as pd
from portable import simulator


def fixture(name):
    if name == "tracking":
        x, *_ = simulator.play(42, (0, 1, 0, 1))
        return pd.DataFrame(
            [
                (1, t, i, a, b, a + 6 * (t == 10 and i == 9), b)
                for t, row in enumerate(x)
                for i, (a, b) in enumerate(row[:10])
            ],
            columns="possession frame slot x y px py".split(),
        )
    if name == "collective":
        return pd.DataFrame(
            [
                ("A", "01", "R", 50, -1, 0, -1, 0, -2, 3, 0, 2, -1),
                ("A", "02", "S", 50, 1, 1, 0, 0, 0, 2, 0, 1, 1),
            ],
            columns="id game_id opp mass total shots throws losses src rec fta fga credited".split(),
        )
    if name == "forecast":
        return pd.DataFrame(
            [
                (y, f"{y}-01-01", f"{y}-04-01", 0, i, 12, 12 + i)
                for y in [2020, 2021]
                for i in range(5)
            ],
            columns="season cutoff label_at released x base actual".split(),
        )
    if name == "history":
        return pd.DataFrame(
            [(y, 1, 12, 10, 11) for y in range(2020, 2025)],
            columns="season w actual control candidate".split(),
        )
    if name == "shots":
        return pd.DataFrame(
            [
                (j, k, int((i + j + k) % 3 == 0), 0.4)
                for j in range(2)
                for k in range(7)
                for i in range(8)
            ],
            columns="j z hit prior".split(),
        )
    raise ValueError(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("method")
    fixture(parser.parse_args().method).to_csv(sys.stdout, index=False)
