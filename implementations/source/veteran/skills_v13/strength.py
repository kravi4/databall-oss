import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from .base import ARMS, parent, pd, csv, save, B
from veteran.skills_v12.focus import compare


def state(s, half=60, walk=False):
    # Snapshot at midnight UTC on historical game day, even for initialization years.
    ids = np.sort(s.team.unique())
    assert len(ids) == 30
    a = s.sort_values(["game_id", "team"]).copy()
    a["day"] = a.closed.dt.floor("D") - pd.Timedelta(days=1)
    known = parent("monitor").set_index(["arm", "game_id"]).day
    a["day"] = (
        known.reindex(pd.MultiIndex.from_frame(a[["arm", "game_id"]]))
        .set_axis(a.index)
        .fillna(a.day)
    )
    a["opponent"] = a.team.values[np.arange(len(a)) ^ 1]
    assert (a.game_id == a.game_id.values[np.arange(len(a)) ^ 1]).all()
    a = a.sort_values(["closed", "game_id", "team"]).reset_index(drop=True)
    i, j = [np.searchsorted(ids, a[k]) for k in ["team", "opponent"]]
    H = np.eye(60)[i] - np.eye(60)[30 + j]
    proj = np.kron(np.eye(2), np.eye(30) - 1 / 30)
    m = np.zeros(60)
    P = 25 * proj
    last = a.day.min()
    ix = 0
    ans = np.zeros((len(a), 7))
    obs = 100 * a.rate.values - 1.25 * (2 * a.home.values.astype(float) - 1)
    n = a.n.values
    pace = np.zeros(30)
    games = np.zeros(30)
    total = count = 0.0
    for d, g in a.groupby("day"):
        stop = a.closed.searchsorted(d, side="left")
        dt = (d - last).days
        rho = 2 ** (-dt / half)
        m *= 1 if walk else rho
        P = (
            P + proj * 0.15 * dt
            if walk
            else rho * rho * P + 25 * (1 - rho * rho) * proj
        )
        r = 2 ** (-dt / 90)
        total *= r
        count *= r
        pace *= r
        games *= r
        for k in range(ix, stop):
            total += obs[k]
            count += 1
            u = P[:, i[k]] - P[:, 30 + j[k]]
            v = u[i[k]] - u[30 + j[k]] + 12100 / n[k]
            m += u * ((obs[k] - (total + 110 * 100) / (count + 100) - H[k] @ m) / v)
            P -= np.outer(u, u) / v
            pace[i[k]] += n[k]
            games[i[k]] += 1
        indices = g.index
        ans[indices] = np.c_[
            m[i[indices]],
            m[30 + i[indices]],
            m[30 + j[indices]],
            m[j[indices]],
            (pace[i[indices]] + 980) / (games[i[indices]] + 10),
            np.sqrt(P.diagonal()[i[indices]]),
            np.full(len(indices), (total + 110 * 100) / (count + 100)),
        ]
        last = d
        ix = stop
    a[["O", "D", "oppD", "oppO", "pace", "sdO", "league"]] = ans
    return a


def fit(t, z, cols):
    sc = StandardScaler().fit(t[cols])
    model = Ridge(alpha=0.05 * len(t)).fit(sc.transform(t[cols]), t.pts)
    return model.predict(sc.transform(z[cols])), np.r_[
        model.intercept_, model.coef_, sc.mean_, sc.scale_
    ]


def run():
    from .control import replay

    replay()
    out = []
    rows = []
    states = []
    params = {}
    annual = []
    for arm in ARMS:
        s = parent("sides").query("arm==@arm")
        a = parent("sensitivity").query("arm==@arm").copy()
        for name, h, w in [("ou", 60, False), ("slow", 180, False), ("walk", 60, True)]:
            b = state(s, h, w)
            if name == "ou":
                states.append(b)
            b = b.sort_values(["game_id", "team"])
            t = b.iloc[1::2].set_index("game_id").reindex(a.game_id)
            a[name] = a.venue + (t.O + t.D - t.oppO - t.oppD).values
            if name == "ou":
                a["tempo"] = b.groupby("game_id").pace.mean().reindex(a.game_id).values
                a["pace_adj"] = a.schedule * a.tempo / 100
                a["ou_pace"] = a.ou * a.tempo / 100
        a["h1"] = a.basic
        a["shuffle"] = a.groupby("season").ou.transform(
            lambda x: x.sample(frac=1, random_state=13401).values
        )
        a["placebo"] = a.basic
        for y in range(2019, 2027):
            z = a[a.season == y]
            tr = a[(a.season < y) & (a.closed < z.day.min())]
            for name, col in [("h1", "ou"), ("placebo", "shuffle")]:
                a.loc[z.index, name], params[arm + str(y) + name] = fit(
                    tr, z, ["home", "net10", "net82", "schedule", col]
                )
            sd = np.sqrt(np.mean((tr.h1 - tr.pts) ** 2))
            a.loc[z.index, "sigma"] = sd
        for k in [
            "baseline",
            "candidate",
            "schedule",
            "basic",
            "adjusted",
            "ou",
            "slow",
            "walk",
            "pace_adj",
            "ou_pace",
            "placebo",
            "h1",
        ]:
            for start in [2018, 2019]:
                z = a[a.season >= start]
                rows.append(
                    [arm, start, k, *compare(z, "season", "pts", "basic", k, 0.5)]
                )
            for year, z in a.groupby("season"):
                annual.append(
                    [arm, year, k, len(z), np.mean((z.pts - z[k]) ** 2) ** 0.5]
                )
        out.append(a)
    np.savez(B / "strength.npz", **params)
    save(pd.concat(states), "states")
    save(pd.concat(out), "margins")
    csv(
        pd.DataFrame(
            rows, columns="arm start model n blocks base score low high p mde".split()
        ),
        "strength",
    )
    csv(pd.DataFrame(annual, columns="arm season model n rmse".split()), "annual")


if __name__ == "__main__":
    run()
