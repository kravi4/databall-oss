"""Post hoc challengers and conditional substitution contrasts."""

from .base import ARMS, pd, read, csv, save, V6, L
from .focus import compare
from .features import actions
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge


def run():
    q = read("monitor")
    out = []
    pred = []
    op = []
    for arm in ARMS:
        a = q[q.arm == arm].copy()
        fields = [
            "home",
            "net10",
            "net82",
            "rate10",
            "rate82",
            "three10",
            "three82",
            "rep10",
            "rep82",
            "after10",
            "after82",
        ]
        sides = read("sides").query("arm==@arm").sort_values(["game_id", "team"])
        # opponent-adjusted exponentially weighted least squares with off-season decay
        s = sides.iloc[1::2].copy()
        s["opp"] = sides.team.iloc[::2].values
        s["margin"] = 100 * (s.rate - sides.rate.iloc[::2].values)
        teams = sorted(set(s.team) | set(s.opp))
        X = (
            np.eye(len(teams))[pd.Categorical(s.team, categories=teams).codes]
            - np.eye(len(teams))[pd.Categorical(s.opp, categories=teams).codes]
        )
        s["margin"] -= (2 * s.home.astype(float) - 1) * 2.5
        a = a.merge(s[["game_id", "opp"]], on="game_id", validate="1:1")
        a["schedule"] = a.venue
        gram = np.zeros((30, 30))
        b = np.zeros(30)
        last = s.closed.min()
        order = np.argsort(s.closed.values)
        ix = 0
        dates = s.closed.sort_values()
        for day, group in a.groupby("day"):
            stop = dates.searchsorted(day, side="left")
            m = order[ix:stop]
            decay = 2 ** (-(day - last).days / 60)
            gram *= decay
            b *= decay
            weight = 2 ** (
                -(day - s.closed.iloc[m]).dt.total_seconds().values / 86400 / 60
            )
            gram += X[m].T @ (X[m] * weight[:, None])
            b += X[m].T @ (s.margin.values[m] * weight)
            ratings = dict(zip(teams, np.linalg.solve(gram + 8 * np.eye(30), b)))
            # margin table stores first (smaller ID), so retrieve both explicitly
            second = s.set_index("game_id").team.reindex(group.game_id).values
            a.loc[group.index, "schedule"] += np.array(
                [ratings[j] - ratings[k] for j, k in zip(second, group.team)]
            )
            ix = stop
            last = day
        for name, cols in [
            ("netOnly", fields[:3]),
            ("ratesOnly", fields[:5]),
            ("tactic", fields),
            ("adjusted", fields + ["schedule"]),
            ("basic", fields[:3] + ["schedule"]),
        ]:
            a[name] = a.pre
            for y in range(2019, 2027):
                z = a[a.season == y]
                t = a[(a.season < y) & (a.closed < z.day.min())]
                sc = StandardScaler().fit(t[cols])
                a.loc[z.index, name] = (
                    Ridge(alpha=0.05 * len(t))
                    .fit(sc.transform(t[cols]), t.pts)
                    .predict(sc.transform(z[cols]))
                )
        for k in [
            "candidate",
            "simple",
            "netOnly",
            "ratesOnly",
            "schedule",
            "basic",
            "adjusted",
        ]:
            out.append([arm, k, *compare(a, "season", "pts", k, "tactic", 0.5)])
        pred.append(a)
        for y in range(2015, 2027):
            g = pd.read_parquet(V6.parent / f"pos_{y}.parquet")
            g = actions(g if arm == "full" else g[g.trusted])
            o = np.sort(g[L[:5]].values, axis=1)
            d = np.sort(g[L[5:]].values, axis=1)
            ok = (
                g.duplicated(["game_id", "team"]).values
                & (g.q == g.q.shift()).values
                & np.all(d == np.roll(d, 1, axis=0), axis=1)
            )
            ix = np.where(ok)[0]
            shared = (o[ix, :, None] == o[ix - 1, None, :]).any(2)
            for n in [4, 5]:
                take = ix[shared.sum(1) == n]
                for period in [1, 2, 3, 4]:
                    m = take[g.q.values[take] == period]
                    op.append(
                        [
                            arm,
                            y,
                            period,
                            n,
                            len(m),
                            g.reward.values[m].mean(),
                            g.reward.values[m - 1].mean(),
                            g.three.values[m].mean(),
                            g.three.values[m - 1].mean(),
                        ]
                    )
        print(arm, flush=True)
    save(pd.concat(pred), "sensitivity")
    csv(
        pd.DataFrame(
            out, columns="arm model n years base score low high p mde".split()
        ),
        "sensitivity",
    )
    csv(
        pd.DataFrame(
            op, columns="arm season period shared n points prior three prior3".split()
        ),
        "substitutions",
    )


if __name__ == "__main__":
    run()
