from .features import actions
from .base import V6, L, read, csv, pd, B, ARMS
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.preprocessing import StandardScaler


def run():
    rng = np.random.default_rng(122)
    summary = []
    prev = {}
    profiles = read("profiles")
    for y in range(2017, 2027):
        h = pd.read_parquet(V6.parent / f"pos_{y}.parquet")
        for arm in ARMS:
            z = actions(h if arm == "full" else h[h.trusted])
            v = profiles.query("season==@y and arm==@arm").set_index("player_id")

            def avg(keys, cols):
                return (
                    v[cols]
                    .reindex(z[keys].values.flatten())
                    .fillna(0)
                    .values.reshape(len(z), 5, -1)
                    .mean(1)
                )

            off = avg(L[:5], ["attack12", "space12", "repeat12"])
            defense = avg(L[5:], ["stop12", "deny12", "counter12"])
            five = np.sort(z[L[:5]].values, axis=1)
            first = ~z.duplicated(["game_id", "team"]).values
            last = z.duplicated(["game_id", "team"], keep="last").values
            change = first | np.r_[True, np.any(five[1:] != five[:-1], axis=1)]
            age = z.groupby(change.cumsum()).cumcount().clip(upper=19).values
            prior = np.eye(6)[z.lag.astype(int) + 1]
            states = np.zeros((len(z), 5))
            for j in range(1, 6):
                lag = z.groupby(["game_id", "team"]).act.shift(j).fillna(-1).astype(int)
                states += np.eye(6)[lag + 1, 1:] * np.exp(-j / 3)
            x = np.c_[
                z.home,
                z.q,
                z.start_sec,
                off,
                defense,
                age,
                prior,
                states,
                z.prevrep,
                z["last"],
                z.prevrep * (off[:, 2] - defense[:, 2]),
            ].astype(float)
            x = np.nan_to_num(x)
            clock = (z.end_sec.clip(0, 720) // 120).fillna(0).astype(int)
            hz = np.c_[
                np.eye(7)[clock],
                np.eye(4)[z.q.clip(1, 4).astype(int) - 1],
                np.eye(20)[age],
                x,
                z.reward,
                z.rep,
            ]
            a = z.act.values
            r = z.reward.values
            e = np.r_[change[1:], False] * 1
            if y >= 2018:
                tx, ta, tr, th, te, tl, td = prev[arm]
                idx = np.flatnonzero(td < z.available_at.min() - pd.Timedelta(days=2))[
                    ::4
                ]
                predictions = z[
                    ["game_id", "source_row", "trusted", "act", "reward"]
                ].copy()
                predictions["changed"] = np.where(last, e, np.nan)
                for k, n in [
                    ("static", 10),
                    ("adaptive", x.shape[1]),
                    ("placebo", x.shape[1]),
                ]:
                    train = tx[idx, :n].copy()
                    if k == "placebo":
                        train[:, 10:] = train[rng.permutation(len(idx)), 10:]
                    sc = StandardScaler().fit(train)
                    X = sc.transform(train)
                    xx = sc.transform(x[:, :n])
                    m = LogisticRegression(C=0.1, max_iter=200).fit(X, ta[idx])
                    p = m.predict_proba(xx)
                    reg = Ridge(alpha=len(idx) * 0.1).fit(X, tr[idx])
                    q = reg.predict(xx)
                    i = idx[tl[idx]]
                    width = 31 if k == "static" else th.shape[1]
                    hs = StandardScaler().fit(th[i, :width])
                    hm = LogisticRegression(C=0.1, max_iter=200).fit(
                        hs.transform(th[i, :width]), te[i]
                    )
                    hp = hm.predict_proba(hs.transform(hz[last, :width]))[:, 1]
                    predictions[k + "Reward"] = q.astype("f")
                    predictions[k + "Prob"] = p[np.arange(len(a)), a].astype("f")
                    predictions.loc[last, k + "Hazard"] = hp.astype("f")
                    tree = HistGradientBoostingRegressor(
                        max_iter=25,
                        max_leaf_nodes=12,
                        random_state=12401,
                        early_stopping=False,
                    ).fit(X, tr[idx])
                    qt = tree.predict(xx)
                    predictions[k + "Tree"] = qt.astype("f")
                    summary.append(
                        [
                            arm,
                            y,
                            k,
                            len(z),
                            last.sum(),
                            np.mean(((p - np.eye(5)[a]) ** 2).sum(1)),
                            -np.log(p[np.arange(len(a)), a]).mean(),
                            np.mean((r - q) ** 2) ** 0.5,
                            np.mean((r - qt) ** 2) ** 0.5,
                            np.mean((e[last] - hp) ** 2),
                        ]
                    )
                    with (B / f"dynamic{arm}{y}{k}.pkl").open("wb") as f:
                        pickle.dump((sc, m, reg, hs, hm, tree), f)
                predictions.to_parquet(
                    B / f"play{arm}{y}.parquet", index=False, compression="zstd"
                )
            prev[arm] = (x, a, r, hz, e, last, z.available_at)
            print(y, arm, flush=True)
    csv(
        pd.DataFrame(
            summary,
            columns="arm season model n transitions brier logloss rmse tree hazard".split(),
        ),
        "dynamic",
    )


if __name__ == "__main__":
    run()
