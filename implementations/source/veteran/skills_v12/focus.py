import numpy as np
from itertools import product
import pickle
from scipy.stats import t as student
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from veteran.skills_v11.spatial import gap, weights
from veteran.validation.score import holm
from .base import parent, read, pd, B, save, csv, ARMS

rng = np.random.default_rng(12401)
results = []
annual = []
stats = []


def compare(g, u, y, base, k, root=1):
    h = (
        pd.DataFrame(
            dict(unit=g[u], a=(g[y] - g[base]) ** 2, b=(g[y] - g[k]) ** 2, n=1)
        )
        .groupby("unit")
        .sum()
    )
    a, b, n = h.values.T

    def delta(a, b, n):
        return (b / n) ** root - (a / n) ** root

    d = delta(a, b, n)
    N = len(h)
    draws = []
    p = []
    for _ in range(100):
        idx = rng.integers(N, size=(100, N))
        draws.extend(delta(a[idx].sum(1), b[idx].sum(1), n[idx].sum(1)))
        if N > 15:
            p.extend(rng.choice([-1, 1], (200, N)) @ d)
    if N <= 15:
        p = np.array(list(product([-1, 1], repeat=N))) @ d
    prob = (np.sum(np.abs(p) >= abs(d.sum()) - 1e-10) + (N > 15)) / (len(p) + (N > 15))
    return [
        len(g),
        N,
        (a.sum() / n.sum()) ** root,
        (b.sum() / n.sum()) ** root,
        *np.quantile(draws, [0.025, 0.975]),
        prob,
        (student.ppf(0.9875, N - 1) + 0.842) * d.std(ddof=1) / N**0.5,
    ]


def fit(t, g, cols, y, k, log=False):
    sc = StandardScaler()
    x = sc.fit_transform(t[cols])
    m = (LogisticRegression(C=0.1, max_iter=500) if log else Ridge(alpha=len(t))).fit(
        x, y
    )
    with open(B / (k + ".pkl"), "wb") as f:
        pickle.dump((cols, sc, m), f)
    xx = sc.transform(g[cols])
    return m.predict_proba(xx)[:, 1] if log else m.predict(xx)


def spatial():
    g = parent("coords").dropna(subset=["distance"]).reset_index(drop=True)
    x, p = [g[[f"{a}{i}" for i in range(20)]].values.reshape(-1, 10, 2) for a in "xp"]
    v = (x - p) / g.dt.values[:, None, None]
    idx = (np.arange(len(g)), g.actorix.values)
    d = gap(x)
    s = d[idx]
    g["raw"] = s.mean(1)
    g["near"] = s.min(1)
    g["shift"] = gap(x + v * (g.lag.values[:, None, None] - 0.85).clip(-0.2, 0.2))[
        idx
    ].mean(1)
    g["target"] = (g.points > 0) * 1
    g["sq"] = g.distance**2
    g["cross"] = g.distance * g.three
    for k, dt in zip(["early", "late"], [-0.2, 0.2]):
        g[k] = gap(x + v * dt)[idx].mean(1)
    a = np.exp(-d / 3)
    for _ in range(40):
        a /= a.sum(1, keepdims=True) ** 0.75
        a /= a.sum(2, keepdims=True) ** 0.75
    # soft column constraint, each defender has unit attention
    a /= a.sum(1, keepdims=True)
    r = a[idx]
    g["mass"] = r.sum(1)
    r /= r.sum(1, keepdims=True)
    g["ambiguity"] = -(r * np.log(r + 1e-12)).sum(1) / np.log(5)
    g["soft"] = (r * s).sum(1)
    g["balanced"] = (weights(d / 3)[idx] * s).sum(1)
    draws = np.stack([gap(x + rng.normal(size=x.shape))[idx].min(1) for _ in range(24)])
    g["noise"] = draws.mean(0)
    g["uncertainty"] = draws.std(0)
    g["shuf"] = g.groupby("season").raw.transform(
        lambda r: r.sample(frac=1, random_state=12401).values
    )
    base = ["distance", "sq", "cross", "rim", "three"]
    models = dict(
        location=[],
        mean=["raw"],
        nearest=["near"],
        corrected=["shift"],
        early=["early"],
        late=["late"],
        balanced=["balanced"],
        attention=["soft", "mass", "ambiguity"],
        integrate=["noise", "uncertainty"],
        shuffle=["shuf"],
    )
    out = []
    for arm in ARMS:
        h = g[g.trusted] if arm == "strict" else g
        z = h[h.season == 2026].copy()
        dates = np.array_split(np.sort(z.available_at.unique()), 5)
        for j in range(5):
            t = h[h.season == 2016] if not j else z[z.available_at < dates[j][0]]
            f = z.copy() if not j else z[z.available_at.isin(dates[j])].copy()
            assert t.available_at.max() < f.available_at.min()
            for k, c in models.items():
                f["p" + k] = fit(
                    t, f, base + c, t.target, "shot" + arm + str(j) + k, True
                )
                pr = f["p" + k]
                y = f.target
                stats.append(
                    [
                        arm,
                        j,
                        k,
                        len(f),
                        np.mean((pr - y) ** 2),
                        np.mean(pr - y),
                        -np.mean(y * np.log(pr) + (1 - y) * np.log1p(-pr)),
                    ]
                )
            out.append(
                f[
                    [
                        "game_id",
                        "action_id",
                        "available_at",
                        "target",
                        "raw",
                        "shift",
                        "mass",
                        "ambiguity",
                        "uncertainty",
                    ]
                    + ["p" + k for k in models]
                ].assign(arm=arm, fold=j)
            )
            if not j:
                results.append(
                    ["H1", arm, *compare(f, "game_id", "target", "pmean", "pcorrected")]
                )
    save(pd.concat(out), "shots")
    csv(
        pd.DataFrame(stats, columns="arm fold model n brier bias logloss".split()),
        "spatial",
    )


def margin():
    out = []
    for arm in ARMS:
        s = read("sides").query("arm==@arm").sort_values("closed").copy()
        s["net"] = 100 * (2 * s.rate - s.groupby("game_id").rate.transform("sum"))
        fields = ["net", "rate", "rep", "three", "after"]
        sides = []
        for team, f in s.groupby("team"):
            sums = np.vstack([np.zeros(len(fields)), f[fields].cumsum().values])
            z = f[f.season >= 2018].merge(parentday, on="game_id", validate="1:1")
            ix = f.closed.searchsorted(z.day, side="left")
            for w in [10, 82]:
                z[[k + str(w) for k in fields]] = (
                    sums[ix] - sums[np.maximum(0, ix - w)]
                ) / np.maximum(1, np.minimum(ix, w))[:, None]
            z["latest"] = f.closed.to_numpy()[ix - 1]
            assert (z.latest < z.day).all()
            sides.append(z)
        q = pd.concat(sides).sort_values(["game_id", "team"])
        x = q.iloc[1::2].copy().set_index("game_id")
        f = ["home"] + [k + str(w) for w in [10, 82] for k in fields]
        x[f] = x[f].astype(float) - q.iloc[::2][f].astype(float).values
        x["latest"] = q.groupby("game_id").latest.max()
        g = (
            parent("margins")
            .query("arm==@arm")
            .merge(x[f + ["latest"]], on="game_id", validate="1:1")
        )
        g["venue"] = g.home * 2.5
        g["form"] = g.venue + g.net82
        g["baseline"] = g.pre
        g["candidate"] = g.pre
        g["simple"] = g.pre
        g["winner"] = "pre"
        g["through"] = pd.NaT
        g["through"] = pd.to_datetime(g.through, utc=True)
        for y in range(2019, 2027):
            z = g[g.season == y]
            t = g[(g.season < y) & (g.closed < z.day.min())]
            k = min(
                ["pre", "team_pre", "venue", "form"],
                key=lambda k: np.mean((t.pts - t[k]) ** 2),
            )
            g.loc[z.index, "winner"] = k
            g.loc[z.index, "baseline"] = z[k]
            g.loc[z.index, "through"] = t.closed.max()
            for model, cols in [
                ("candidate", f),
                ("simple", ["home", "net82", "net10"]),
            ]:
                g.loc[z.index, model] = z[k] + fit(
                    t, z, cols, t.pts - t[k], model + arm + str(y)
                )
        results.append(
            ["H2", arm, *compare(g, "season", "pts", "baseline", "candidate", 0.5)]
        )
        for y, z in g.groupby("season"):
            annual.append(
                [
                    arm,
                    y,
                    len(z),
                    z.winner.iloc[0],
                    *[
                        np.mean((z.pts - z[k]) ** 2) ** 0.5
                        for k in [
                            "pre",
                            "venue",
                            "form",
                            "baseline",
                            "simple",
                            "candidate",
                        ]
                    ],
                ]
            )
        out.append(g)
    save(pd.concat(out), "games")
    csv(
        pd.DataFrame(
            annual,
            columns="arm season n chosen V11 venue form control simple candidate".split(),
        ),
        "yearly",
    )


if __name__ == "__main__":
    spatial()
    parentday = parent("margins")[["game_id", "day"]].drop_duplicates()
    margin()
    h = pd.DataFrame(
        results, columns="test arm n blocks control score low high p mde".split()
    )
    h["delta"] = h.score - h.control
    h.loc[h.arm == "strict", "holm"] = holm(h.loc[h.arm == "strict", "p"])
    csv(h, "focused")
    print(h)
