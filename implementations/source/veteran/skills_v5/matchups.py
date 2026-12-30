"""Case-level projections for exact units with genuinely unseen combinations and opponents."""

import pandas as pd
from .model import ALL, INDEX, load, units, baseline, table
from .data import OUT, ARMS, YEARS, OLD, LINE, require


def older(p):
    return {
        k: table(p, [v if k == "V4" else k + v for v in vals])
        for k, vals in OLD.items()
    }


def main():
    p = pd.read_parquet(OUT / "profiles.parquet")
    arrays = older(p)
    rapm = table(p, ["off", "stop"])
    for arm in ARMS:
        rows = []
        for y in list(YEARS)[1:]:
            m, x, meta = load(p, y, arm)
            g = pd.read_parquet(OUT / f"match_{y}_{arm}.parquet")
            g = g[g.unseen | g.novel.eq(True)].reset_index(drop=True)
            require(pd.Timestamp(meta["through"]) < g.cutoff.min(), "training")
            ix = g[INDEX].to_numpy(int)
            _, offset = baseline(g, rapm)
            g["anchor"] = meta["average"] + offset
            g["supported"] = g.known >= 8
            scores = units(m, x, ix.reshape(-1, 5))
            for j, name in enumerate(ALL):
                g[name] = scores[::2, j, 0] - scores[1::2, j, 1]
            for version, t in arrays.items():
                for side, idx in [("o", ix[:, :5]), ("d", ix[:, 5:])]:
                    f = t[idx].mean(1)
                    for j in range(f.shape[1]):
                        g[version + side + str(j)] = f[:, j]
            rows.append(
                g[
                    [
                        "season",
                        "arm",
                        "game_id",
                        "team",
                        "opponent",
                        "available_at",
                        "cutoff",
                        "snapshot",
                        "size",
                        "actual",
                        "home",
                        "anchor",
                        "supported",
                        "novel",
                        "distance",
                        "unseen",
                        *LINE,
                        *ALL,
                    ]
                    + [k for k in g if k.startswith("V")]
                ]
            )
        a = pd.concat(rows, ignore_index=True)
        a.rename(columns={"size": "weight", "available_at": "label_at"}, inplace=True)
        a.to_parquet(OUT / f"games_{arm}.parquet", index=False)
        print(arm, len(a), flush=True)


if __name__ == "__main__":
    main()
