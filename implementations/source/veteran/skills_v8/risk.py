import numpy as np
import pandas as pd
from scipy.stats import norm, t as student
from scipy.optimize import minimize
from sklearn.neighbors import NearestNeighbors
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from veteran.skills_v6.legs import attach_legs
from veteran.validation.score import designs, holm
from .base import B, V7, ROOT, ALL, save, read
from . import decisions


def gaussian(X, y, Z):
    scale = max(np.std(y), 1e-5)
    X = np.c_[np.ones(len(X)), X]
    Z = np.c_[np.ones(len(Z)), Z]

    def loss(b):
        m, h = np.split(b, 2)
        e = y / scale - X @ m
        log_variance = X @ h
        s = np.exp(-log_variance)
        return 0.5 * np.mean(log_variance + s * e**2) + 0.05 * b @ b, np.r_[
            -X.T @ (s * e), 0.5 * X.T @ (1 - s * e**2)
        ] / len(X) + 0.1 * b

    r = minimize(
        loss,
        np.zeros(2 * X.shape[1]),
        jac=True,
        method="L-BFGS-B",
        bounds=[(-2, 2)] * (2 * X.shape[1]),
    )
    assert r.success, r.message
    m, h = np.split(r.x, 2)
    return scale * (Z @ m), scale * np.exp(0.5 * np.clip(Z @ h, -6, 6))


def score(x, w, y, rng):
    order = np.argsort(x)
    x = x[order]
    w = w[order]
    w = w / w.sum()
    c = w.cumsum()
    p = np.clip(w @ (x > 0), 0, 1)
    logp = np.clip(p, 1e-6, 1 - 1e-6)
    q = dict(
        crps=w @ abs(x - y) - w @ (x * (2 * c - w - 1)),
        positive=p,
        brier=(p - (y > 0)) ** 2,
        logloss=-np.log(logp if y > 0 else 1 - logp),
        mean=w @ x,
        tail=x @ np.minimum(w, np.maximum(0.1 - c + w, 0)) / 0.1,
        pit=w @ (x < y) + rng.random() * (w @ (x == y)),
        ess=1 / (w @ w),
    )
    for k in [50, 80, 90, 95]:
        a = 1 - k / 100
        lo, hi = x[np.searchsorted(c, [a / 2, 1 - a / 2])]
        q["coverage" + str(k)] = float(lo <= y <= hi)
        q["width" + str(k)] = hi - lo
        q["interval" + str(k)] = hi - lo + 2 / a * max(0, lo - y, y - hi)
        q["pinball" + str(k)] = q["interval" + str(k)] * a / 2
    return q


def run():
    p = pd.read_csv(ROOT / "veteran/results/projection_players.csv")
    refs = pd.read_csv(B / "comparisons.csv")
    rng = np.random.default_rng(7401)
    grid = (np.arange(400) + 0.5) / 400
    normal = norm.ppf(grid)
    heavy = student.ppf(grid, 5) * np.sqrt(0.6)
    qs = np.array([0.025, 0.05, 0.10, 0.25, 0.5, 0.75, 0.90, 0.95, 0.975])
    rows = []
    for r in refs[
        (refs.model == "incumbent.v8_joint")
        & refs.target.isin(["wins", "relocation", "surplus_m"])
    ].itertuples():
        f = read(f"cases/{r.target}__{r.panel}")
        if r.target == "relocation":
            cols = [
                "prior_min",
                "age_input",
                "injury_games",
                "play_share",
                "role_min",
                "prior_price",
            ]
            keys = ["rid", "season", "arm", "player_id", "team_id"]
            f = f.merge(p[keys + cols], on=keys, how="left", validate="1:1")
        else:
            f = attach_legs(f)
            cols = ["lag_rate", "lag_cost", "fraction"]
        cols += ["h_support", r.reference]
        for year in range(2019, 2027):
            h = f[f.season == year]
            t = f[(f.season < year) & (f.label_at < h.cutoff.min())]
            if len(t) < 30:
                continue
            a = t[cols + ALL].fillna(0)
            b = h[cols + ALL].fillna(0)
            mu = a.mean()
            sd = a.std().clip(lower=0.001)
            x = ((a - mu) / sd).clip(-4, 4)
            z = ((b - mu) / sd).clip(-4, 4)
            nn = NearestNeighbors(n_neighbors=min(100, len(t))).fit(x[cols])
            distances, idx = nn.kneighbors(z[cols])
            radius = np.median(
                nn.kneighbors(x[cols], n_neighbors=min(101, len(t)))[0][:, -1]
            )
            residual = (t.actual - t[r.reference]).to_numpy()
            m, s = gaussian(x, residual, z)
            quant = np.stack(
                [
                    GradientBoostingRegressor(
                        loss="quantile",
                        alpha=q,
                        n_estimators=24,
                        max_depth=2,
                        min_samples_leaf=12,
                        random_state=7401,
                    )
                    .fit(x, residual)
                    .predict(z)
                    for q in qs
                ],
                axis=1,
            )
            err8 = (t.actual - t.v8_joint).to_numpy()
            through = t.label_at.max()
            for i, (_, v) in enumerate(h.iterrows()):
                loc = idx[i]
                alpha = min(0.9, 0.8 * radius / max(distances[i, -1], 0.001))
                weight = np.full(len(t), (1 - alpha) / len(t))
                weight[loc] += alpha / len(loc)
                base = v[r.reference]
                y = v.actual
                for name, atoms in [
                    ("local", base + residual[loc]),
                    ("pooled", base + residual),
                    ("adaptive", base + residual),
                    ("gaussian", base + m[i] + s[i] * normal),
                    ("student", base + m[i] + s[i] * heavy),
                    ("quantile", base + np.interp(grid, qs, np.sort(quant[i]))),
                    ("joint", v.v8_joint + err8[loc]),
                ]:
                    metrics = score(
                        atoms,
                        weight if name == "adaptive" else np.ones(len(atoms)),
                        y,
                        rng,
                    )
                    metrics["nll"] = (
                        -norm.logpdf(y, base + m[i], s[i])
                        if name == "gaussian"
                        else -student.logpdf(
                            y, 5, loc=base + m[i], scale=s[i] * np.sqrt(0.6)
                        )
                        if name == "student"
                        else np.nan
                    )
                    rows.append(
                        dict(
                            target=r.target,
                            panel=r.panel,
                            season=year,
                            rid=v.rid,
                            cutoff=v.cutoff,
                            through=through,
                            method=name,
                            actual=y,
                            anchor=base,
                            crossing=np.any(np.diff(quant[i]) < 0),
                            **metrics,
                        )
                    )
            print(r.target, r.panel, year, flush=True)
    d = pd.DataFrame(rows)
    assert (d.through < d.cutoff).all()
    save(d, "risk")
    keys = ["target", "panel", "season", "rid"]
    ref = pd.read_parquet(V7 / "risk.parquet").query("method=='local'")
    match = d.query("method=='local'").merge(ref, on=keys, validate="1:1")
    assert len(match) == len(ref)
    np.testing.assert_allclose(match.crps_x, match.crps_y, atol=1e-7)
    aggregate(d)
    decisions.run()


def aggregate(d):
    results = []
    cal = []
    for (target, panel), u in d.groupby(["target", "panel"]):
        b = u[u.method == "local"].set_index(["season", "rid"])
        for name, g in u.groupby("method"):
            y = g.actual.gt(0)
            logit = np.log(
                (g.positive.clip(0.001, 0.999)) / (1 - g.positive.clip(0.001, 0.999))
            )
            params = [np.nan, np.nan]
            if y.nunique() > 1:
                fit = LogisticRegression(C=1000).fit(logit.to_numpy()[:, None], y)
                params = [fit.intercept_[0], fit.coef_[0, 0]]
            cal.append(
                [
                    target,
                    panel,
                    name,
                    len(g),
                    *params,
                    g.pit.mean(),
                    g.pit.var(),
                    g.nll.mean(),
                    g.crossing.mean(),
                ]
            )
            f = g.set_index(["season", "rid"]).reindex(b.index)
            for k in ["crps", "brier", "logloss"] + [
                v
                for v in g
                if v.startswith(("pinball", "coverage", "width", "interval"))
            ]:
                a = (f[k] - b[k]).groupby(level=0).agg(["sum", "size", "mean"])
                boot, sign = designs(len(a), 10000, 7401)
                delta = boot @ a["sum"].to_numpy() / (boot @ a["size"].to_numpy())
                z = a["mean"].to_numpy()
                results.append(
                    [
                        target,
                        panel,
                        name,
                        k,
                        len(f),
                        b[k].mean(),
                        f[k].mean(),
                        *np.quantile(delta, [0.025, 0.975]),
                        (z < 0).sum(),
                        np.mean(abs(sign @ z) >= abs(z.sum()) - 1e-12),
                    ]
                )
    z = pd.DataFrame(
        results,
        columns="target panel method metric n base score low high better p_flip".split(),
    )
    z["holm"] = holm(z.p_flip)
    z.to_csv(B / "risk_scores.csv", index=False)
    pd.DataFrame(
        cal,
        columns="target panel method n intercept slope pit_mean pit_variance nll quantile_crossing".split(),
    ).to_csv(B / "risk_calibration.csv", index=False)
    d = d.assign(bin=np.minimum(9, (d.positive * 10).astype(int)))
    d.groupby(["target", "panel", "method", "bin"]).agg(
        n=("actual", "size"),
        pred=("positive", "mean"),
        observed=("actual", lambda x: (x > 0).mean()),
    ).to_csv(B / "reliability.csv")


if __name__ == "__main__":
    run()
