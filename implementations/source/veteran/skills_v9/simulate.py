"""Two different experiments: conditional game replay and pre-move scenarios."""

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance, energy_distance
from veteran.skills_v8.rotation import project, lineups
from .base import B, V6, KEY, TEAM, ARMS, old, read, save, L

cols = "touches9 turn9 free9 spacing9 p2 p3 pft continuation9 prevention9".split()


def cycle(a):
    w, t, f, s, u, v, h, c, d = a.T
    live = (1 - t) * (1 - f)
    repeat = live * ((1 - s) * (1 - u) + s * (1 - v)) * c
    return np.column_stack(
        (
            live * (2 * (1 - s) * u + 3 * s * v) + (1 - t) * f * 2 * h,
            repeat,
            t,
            (1 - t) * f,
            live * s,
        )
    )


def unit(a):
    w = a[:, 0] / a[:, 0].sum()
    x = w @ cycle(a)
    return w, x / (1 - x[1])


def allocation(m, a):
    v = project(m, m > 0)
    out = np.zeros(len(v))
    mins = out.copy()
    for ix, d in lineups(v):
        mins[ix] += d
        out[ix] += d * unit(a[ix])[0] / 48
    assert np.max(abs(v - mins)) < 1e-6 and abs(out.sum() - 1) < 1e-7
    return v, out


def draw(a, w, u):
    y = np.zeros(len(u))
    live = np.arange(len(y))
    for z in u.transpose(1, 0, 2):
        if not len(live):
            break
        r, t, f, s, h, c, h2 = z[live].T
        x = a[np.searchsorted(w.cumsum(), r)]
        active = t >= x[:, 1]
        ft = active & (f < x[:, 2])
        field = active & ~ft
        three = s < x[:, 3]
        made = h < np.where(three, x[:, 5], x[:, 4])
        y[live] = ft * ((h < x[:, 6]) * 1.0 + (h2 < x[:, 6])) + field * made * (
            2.0 + three
        )
        live = live[field & ~made & (c < x[:, 7])]
    assert not len(live)
    return y


def roster():
    p = read("profiles")
    r = old("rotations")[
        TEAM + ["player_id", "before", "after", "actual", "cutoff"]
    ].merge(p[KEY + cols + ["latest9"]], on=KEY, how="left", validate="m:1")
    assert (r.latest9.isna() | (r.latest9 < r.cutoff)).all()
    r[cols] = r[cols].fillna(r.groupby(["arm", "season"])[cols].transform("mean"))
    rng = np.random.default_rng(9402)
    rows = []
    actors = []
    for k, g in r.groupby(TEAM):
        a = g[cols].to_numpy(float)
        m, w = allocation(g.before.to_numpy(float), a)
        n, v = allocation(g.after.to_numpy(float), a)
        b = w @ cycle(a)
        z = v @ cycle(a)
        exact = z[0] / (1 - z[1]) - b[0] / (1 - b[1])
        pairs = []
        for _ in range(4):
            u = rng.random((2048, 16, 7))
            pairs.append(np.array([draw(a, x, u) for x in [w, v]]))
            pre, post = np.hstack(pairs)
            delta = post - pre
            se = delta.std(ddof=1) / np.sqrt(len(delta))
            if se <= 0.03:
                break
        keep = (m > 0) & (n > 0)
        rows.append(
            [
                *k,
                len(delta),
                exact,
                delta.mean(),
                se,
                pre.var(),
                post.var(),
                np.cov(pre, post, ddof=0)[0, 1],
                delta.var(),
                abs(v - w).sum() / 2,
                (v - w)[keep].sum(),
                abs(n - g.actual.to_numpy()).mean(),
                (n - m) @ a[:, -1] / 48,
            ]
        )
        actors.append(g[TEAM + ["player_id"]].assign(pre=m, post=n, share0=w, share1=v))
    z = pd.DataFrame(
        rows,
        columns=TEAM
        + "draws exact estimate mcse pre_var post_var paired_cov diff_var turnover retained minutes_mae defense".split(),
    )
    save(z, "scenario")
    save(pd.concat(actors), "actors")
    print(z.describe().T)


def games():
    p = read("profiles")
    out = []
    rows = []
    for arm in ARMS:
        last = None
        for year in range(2015, 2027):
            h = pd.read_parquet(V6.parent / f"pos_{year}.parquet")
            if arm == "strict":
                h = h[h.trusted]
            league = h.points.mean()
            if year >= 2018:
                b = (
                    p[(p.arm == arm) & (p.season == year)]
                    .set_index("player_id")[cols]
                    .astype(float)
                )
                a = np.zeros((len(h), 5))
                w = np.zeros(len(h))
                d = np.zeros(len(h))
                for k in L:
                    x = b.reindex(h[k]).fillna(b.mean()).to_numpy(float)
                    if k in L[:5]:
                        w += x[:, 0]
                        a += cycle(x) * x[:, :1]
                    else:
                        d += x[:, -1] / 100
                a /= (w - a[:, 1])[:, None]
                g = h[
                    [
                        "game_id",
                        "team",
                        "opponent",
                        "points",
                        "three",
                        "line",
                        "giveaway",
                        "repeatshot",
                    ]
                ].copy()
                g[["epv", "repeat", "to_pred", "ft_pred", "three_pred"]] = a
                g["expected"] = g.epv + d
                g["pace"] = 1
                g["baseline"] = last
                cells = (
                    g.assign(**{k: h[k] for k in L})
                    .groupby(["game_id", "team"] + L)
                    .sum(numeric_only=True)
                )
                q = g.groupby(["game_id", "team"]).sum(numeric_only=True)
                out.append(q.reset_index().assign(arm=arm, season=year))
                for name, z in [("unit", cells), ("game", q)]:

                    def err(k):
                        return np.sqrt(np.mean((z.points - z[k]) ** 2))

                    rows.append(
                        [
                            arm,
                            year,
                            name,
                            len(z),
                            len(h),
                            league,
                            last,
                            g.expected.mean(),
                            err("baseline"),
                            err("epv"),
                            err("expected"),
                            wasserstein_distance(z.points, z.expected),
                            energy_distance(z.points, z.expected),
                            g.giveaway.mean(),
                            g.to_pred.mean(),
                            g.three.mean(),
                            g.three_pred.mean(),
                            g.line.mean(),
                            g.ft_pred.mean(),
                            g.repeatshot.mean(),
                            g["repeat"].mean(),
                        ]
                    )
            last = league
            print(arm, year)
    save(pd.concat(out), "game_replay")
    pd.DataFrame(
        rows,
        columns="arm season level n possessions actual lag expected anchor_rmse raw_rmse rmse wasserstein energy turnover pred_to three pred_three ft pred_ft repeat pred_repeat".split(),
    ).to_csv(B / "replay.csv", index=False)


if __name__ == "__main__":
    roster()
    games()
