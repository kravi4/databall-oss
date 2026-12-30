"""Held-out duration checks and fixed-network channel removal tests."""

from tempfile import TemporaryDirectory
from pathlib import Path
import pandas as pd
import numpy as np
from .model import load, pair, INDEX, CHANNELS
from .data import OUT, ARMS, YEARS, require
from .benchmark import B, PLAN, aggregate, fit, Scores


def main():
    rows = []
    p = pd.read_parquet(OUT / "profiles.parquet")
    with TemporaryDirectory() as tmp:
        a = Scores(Path(tmp), PLAN)
        for arm in ARMS:
            fixed = pd.read_parquet(B / f"cases/unseen__{arm}.parquet")
            for limit in [1, 2, 5, 10, 20]:
                f = fixed[fixed.weight >= limit]
                for name in ["anchor", "refit_V4", "v5_ensemble", "v5_pair"]:
                    rows.append(
                        [
                            arm,
                            limit,
                            len(f),
                            f.weight.sum(),
                            name,
                            np.sqrt(
                                np.average((f[name] - f.actual) ** 2, weights=f.weight)
                            ),
                        ]
                    )
            g = (
                pd.read_parquet(OUT / f"games_{arm}.parquet")
                .query("unseen")
                .reset_index(drop=True)
            )
            pieces = []
            for y in list(YEARS)[1:]:
                m, x, _ = load(p, y, arm)
                t = pd.read_parquet(OUT / f"match_{y}_{arm}.parquet").query("unseen")
                ix = t[INDEX].to_numpy(int)
                w = m.pairs.weight.detach()[:, :10] * 8
                pieces.append(
                    (pair(x[ix[:, :5]]) * w[0] - pair(x[ix[:, 5:]]) * w[1]).numpy()
                )
                require(
                    np.array_equal(t.game_id, g.game_id[g.season == y]), "game order"
                )
            cols = ["Vchannel_" + k for k in CHANNELS]
            g[cols] = np.concatenate(pieces)
            h, keys = aggregate(g, "unseen")
            h["released"] = ~h.supported
            mask = h.season >= 2018
            for scope, ref in [("only", "anchor"), ("without", "complete")]:
                names = []
                for col in ["pair"] + cols:
                    name = "complete" if col == "pair" else scope + col[8:]
                    if col != "pair" and scope == "without":
                        h[col] = h.pair - h[col]
                    h[name] = fit(h, [col], "anchor", PLAN, "weight")[0]
                    if col != "pair":
                        names.append(name)
                require(
                    np.allclose(
                        h[mask].sort_values(keys).complete,
                        fixed.sort_values(keys).v5_pair,
                    ),
                    "pair replay",
                )
                a.panel(
                    h[mask].copy(),
                    "unseen_" + scope,
                    arm,
                    ref,
                    names,
                    keys,
                    "weight",
                    "rmse",
                    scope,
                    save=False,
                )
        z = a.finish()
        require(len(z) == 40, "channel count")
        z.to_csv(B / "channel_tests.csv", index=False)
    pd.DataFrame(
        rows, columns="panel minimum cases possessions model rmse".split()
    ).to_csv(B / "duration.csv", index=False)


if __name__ == "__main__":
    main()
