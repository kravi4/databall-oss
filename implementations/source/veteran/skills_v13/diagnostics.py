from .base import read, cases, pd, csv, ARMS
from veteran.validation.score import holm
from scipy.stats import norm
from sklearn.linear_model import LogisticRegression
import numpy as np


def distributions():
    rows = []
    bins = []
    for arm in ARMS:
        g = read("margins").query("arm==@arm and season>=2019")
        for k in ["basic", "schedule", "h1"]:
            for year in [0, *range(2019, 2027)]:
                t = g[g.season == year] if year else g
                sd = t.sigma
                y = t.pts.gt(0).astype(int)
                u = (t.pts - t[k]) / sd
                p = norm.cdf(t[k] / sd).clip(1e-7, 1 - 1e-7)
                lr = LogisticRegression(C=1e6).fit(np.log(p / (1 - p))[:, None], y)
                crps = sd * (
                    u * (2 * norm.cdf(u) - 1) + 2 * norm.pdf(u) - 1 / np.sqrt(np.pi)
                )
                for level in [0.5, 0.8, 0.9, 0.95]:
                    q = norm.ppf(0.5 + level / 2)
                    rows.append(
                        [
                            arm,
                            k,
                            year,
                            len(t),
                            level,
                            (abs(u) <= q).mean(),
                            2 * q * sd.mean(),
                            (u > q).mean(),
                            (u < -q).mean(),
                            ((y - p) ** 2).mean(),
                            -(y * np.log(p) + (1 - y) * np.log1p(-p)).mean(),
                            crps.mean(),
                            lr.intercept_[0],
                            lr.coef_[0, 0],
                        ]
                    )
                if not year:
                    for j in range(10):
                        m = (p * 10).astype(int) == j
                        bins.append(
                            [
                                arm,
                                k,
                                j,
                                m.sum(),
                                p[m].mean(),
                                y[m].mean(),
                                ((norm.cdf(u) * 10).astype(int) == j).sum(),
                            ]
                        )
    csv(
        pd.DataFrame(
            rows,
            columns="arm model year n level coverage width upper lower brier logloss crps intercept slope".split(),
        ),
        "distribution",
    )
    csv(
        pd.DataFrame(bins, columns="arm model bin n probability frequency pit".split()),
        "reliability",
    )


def focused():
    out = []
    years = []
    for arm in ["strict", "full"]:
        for h, k, u, v in [
            ("H1", "margins", "basic", "h1"),
            ("H2", "unseen", "v13_def_role", "v13_joint"),
            ("H3", "actual_pra", "champion", "v13_joint"),
        ]:
            if h == "H1":
                g = (
                    read(k)
                    .query("arm==@arm and season>=2019")
                    .rename(columns={"pts": "actual"})
                )
            else:
                name = k + "__" + arm
                g = cases(name)
                if h == "H3":
                    g = g.merge(
                        read("selector_" + name), on="case_id", validate="1:1"
                    ).query("released==False")
                    assert len(g) == 1675
            w = g.weight if h == "H2" else np.ones(len(g))
            t = (
                pd.DataFrame(
                    dict(
                        season=g.season,
                        w=w,
                        a=w * (g.actual - g[u]) ** 2,
                        b=w * (g.actual - g[v]) ** 2,
                    )
                )
                .groupby("season")
                .sum()
            )
            a, b, n = t.a.values, t.b.values, t.w.values
            d = np.sqrt(b / n) - np.sqrt(a / n)
            for y, r in t.iterrows():
                years.append([arm, h, y, r.w, np.sqrt(r.a / r.w), np.sqrt(r.b / r.w)])
            from veteran.validation.score import designs
            from scipy.stats import t as student

            M, S = designs(len(n), 10000, 13401)
            draws = np.sqrt((M @ b) / (M @ n)) - np.sqrt((M @ a) / (M @ n))
            base, score = np.sqrt(a.sum() / n.sum()), np.sqrt(b.sum() / n.sum())
            out.append(
                [
                    arm,
                    h,
                    len(g),
                    len(n),
                    np.sum(w) ** 2 / np.sum(w * w),
                    base,
                    score,
                    score - base,
                    1 - score / base,
                    *np.quantile(draws, [0.025, 0.975]),
                    np.mean(abs(S @ d) >= abs(d.sum()) - 1e-10),
                    (d < 0).sum(),
                    (student.ppf(1 - 0.05 / 6, len(n) - 1) + 0.842)
                    * d.std(ddof=1)
                    / len(n) ** 0.5,
                ]
            )
    f = pd.DataFrame(
        out,
        columns="arm hypothesis n blocks kish base score delta gain low high p wins mde".split(),
    )
    f.loc[:2, "holm"] = holm(f.p[:3])
    csv(f, "focus")
    csv(
        pd.DataFrame(years, columns="arm hypothesis season weight base score".split()),
        "focus_year",
    )
    print(f.to_string(index=False))


if __name__ == "__main__":
    distributions()
    focused()
