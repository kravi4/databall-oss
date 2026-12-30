"""Next offensive five, restricted to returning bench players already seen this game."""

from .base import V6, L, pd, ARMS, save, csv
from scipy.special import softmax
from scipy.optimize import minimize
import numpy as np


def riskset(z):
    rows = []
    for (game, team), group in z.groupby(["game_id", "team"], sort=False):
        last = {}
        count = {}
        prior = None
        starters = set()
        for i, row in enumerate(group.itertuples(index=False, name=None)):
            curr = set(row[:5])
            if prior and curr != prior:
                bench = sorted(set(last) - prior)
                if len(curr - prior) == 1:
                    enter = next(iter(curr - prior))
                    if enter in bench and len(bench) > 1:
                        feats = np.array(
                            [
                                [np.log(i - last[k]), np.log1p(count[k]), k in starters]
                                for k in bench
                            ]
                        )
                        rows.append((game, team, i, bench, bench.index(enter), feats))
            if not i:
                starters = curr
            for k in curr:
                last[k] = i
                count[k] = count.get(k, 0) + 1
            prior = curr
    return rows


def fit(rows):
    x = np.concatenate([r[-1] for r in rows])
    offsets = np.cumsum([0] + [len(r[-1]) for r in rows])
    ix = np.repeat(np.arange(len(rows)), np.diff(offsets))
    chosen = offsets[:-1] + [r[-2] for r in rows]

    def obj(b):
        v = x @ b
        s = v - np.maximum.reduceat(v, offsets[:-1])[ix]
        u = np.exp(s)
        den = np.add.reduceat(u, offsets[:-1])
        return (np.log(den) - s[chosen]).sum() + 10 * b @ b, (u / den[ix]) @ x - x[
            chosen
        ].sum(0) + 20 * b

    m = minimize(obj, np.zeros(3), jac=True, method="L-BFGS-B")
    assert m.success
    return m.x


def run():
    result = []
    paths = []
    prev = {}
    for y in range(2017, 2027):
        d = pd.read_parquet(
            V6.parent / f"pos_{y}.parquet",
            columns=L[:5]
            + ["game_id", "team", "source_row", "trusted", "available_at"],
        ).sort_values(["game_id", "team", "source_row"])
        for arm in ARMS:
            h = d if arm == "full" else d[d.trusted]
            rows = riskset(h)
            if y > 2017:
                t, release = prev[arm]
                assert release < h.available_at.min() - pd.Timedelta(days=2)
                b = fit(t)
                errors = []
                for game, team, i, bench, j, x in rows:
                    p = softmax(x @ b)
                    errors.append(
                        [
                            np.log(len(p)),
                            -np.log(p[j]),
                            1 / len(p),
                            float(p.argmax() == j),
                        ]
                    )
                    paths.append(
                        [
                            arm,
                            y,
                            game,
                            team,
                            i,
                            bench[j],
                            len(p),
                            p[j],
                            bench[p.argmax()],
                        ]
                    )
                result.append([arm, y, len(rows), *np.mean(errors, 0), *b])
            prev[arm] = (rows, h.available_at.max())
        print(y, flush=True)
    csv(
        pd.DataFrame(
            result,
            columns="arm season n uniform fitted chance hit rest usage start".split(),
        ),
        "entry",
    )
    save(
        pd.DataFrame(
            paths, columns="arm season game team step actual n prob predicted".split()
        ),
        "entries",
    )


if __name__ == "__main__":
    run()
