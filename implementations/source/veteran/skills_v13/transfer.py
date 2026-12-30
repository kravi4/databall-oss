import numpy as np
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from .base import ROOT, TEAM, KEY, read, save, csv, old, pd, digest, ARMS
from veteran.skills_v12.base import parent as previous


def tracking():
    files = []
    out = []
    panels = []
    for y in range(2015, 2027):
        path = ROOT / f"datasets/context/nba_tracking_value_{y}.parquet"
        z = pd.read_parquet(path).assign(year=y)
        assert not z.player_id.duplicated().any()
        files.append([y, len(z), digest(path)])
        panels.append(z)
    csv(pd.DataFrame(files, columns=["season", "rows", "hash"]), "tracking_inputs")
    g = pd.concat(panels)
    stats = []
    for arm in ARMS:
        h = read("profiles").query("arm==@arm").assign(year=lambda x: x.season - 1)
        t = g.merge(h, on=["player_id", "year"], validate="1:1")
        for num, den in [
            ("drives", "min"),
            ("drive_pts", "drives"),
            ("drive_ast", "drives"),
            ("drive_tov", "drives"),
            ("cs_pts", "cs_fga"),
            ("pu_pts", "pu_fga"),
            ("ast", "passes"),
            ("reb", "reb_chances"),
            ("d_fgm", "d_fga"),
            ("touch_pts", "touches"),
            ("time_of_poss", "min"),
        ]:
            z = t[t[den].gt(0) & t[num].notna()].copy()
            z["rate"] = z[num] / z[den]
            z["exposure"] = np.log1p(z[den])
            r = z.merge(
                g[["year", "player_id", num, den]]
                .assign(year=lambda x: x.year - 1)
                .rename(columns={num: "future", den: "n"}),
                on=["year", "player_id"],
                validate="1:1",
            )
            r = r[r.n.gt(0) & r.future.notna()].copy()
            r["actual"] = r.future / r.n
            for year in range(2017, 2026):
                # first pair completes before the origin season, no shared season at the training boundary
                train = r[r.year < year - 1]
                test = r.year == year
                for k, cols in [
                    ("base", ["rate", "exposure"]),
                    ("adjusted", ["rate", "exposure", "sos13"]),
                    (
                        "profile",
                        [
                            "rate",
                            "exposure",
                            "sos13",
                            "off13",
                            "def13",
                            "rim13",
                            "arc13",
                            "ball13",
                        ],
                    ),
                ]:
                    sc = StandardScaler().fit(train[cols])
                    model = Ridge(alpha=0.1 * len(train)).fit(
                        sc.transform(train[cols]),
                        train.actual,
                        sample_weight=train.n / train.n.mean(),
                    )
                    r.loc[test, k] = model.predict(sc.transform(r.loc[test, cols]))
            r = r[r.year >= 2017].copy()
            for k in ["base", "adjusted", "profile"]:
                err = (r.actual - r[k]) ** 2
                stats.append(
                    [
                        arm,
                        num,
                        k,
                        len(r),
                        r.n.sum(),
                        np.average(err, weights=r.n) ** 0.5,
                        r.rate.corr(r.sos13),
                    ]
                )
            out.append(
                r[
                    [
                        "player_id",
                        "year",
                        "n",
                        "actual",
                        "rate",
                        "sos13",
                        "base",
                        "adjusted",
                        "profile",
                    ]
                ].assign(metric=num, arm=arm)
            )
    save(pd.concat(out), "tracking")
    csv(
        pd.DataFrame(
            stats,
            columns="arm metric model players_years exposure rmse correlation".split(),
        ),
        "tracking_scores",
    )


def rotations():
    r = old("rotations").merge(read("profiles"), on=KEY, how="left", validate="m:1")
    assert (r.latest.isna() | (r.latest < r.cutoff)).all()
    rng = np.random.default_rng(13401)
    out = []
    players = []
    for key, t in r[r.season >= 2018].groupby(TEAM):
        b = t.before.to_numpy(float)
        a = t.after.to_numpy(float)
        s = (t.off13 + t.def13).fillna(0).to_numpy(float)
        sd = t.se.fillna(3).to_numpy(float) * np.sqrt(2)
        hi = np.where(a > 0, np.minimum(48, a + 6), 0)
        if hi.sum() < 240:
            continue

        # Risk penalized minutes move relative to archived after forecast
        def cost(x):
            return -x @ s + 0.25 * np.sum((x - a) ** 2) + 0.015 * np.sum((x * sd) ** 2)

        sol = minimize(
            cost,
            a,
            method="SLSQP",
            bounds=list(zip(np.zeros(len(t)), hi)),
            constraints=[dict(type="eq", fun=lambda x: x.sum() - 240)],
        )
        if not sol.success:
            raise ValueError(sol.message)
        sim = rng.normal(s, sd, (1024, len(s)))
        for method, m in [
            ("fixed", a),
            ("conservative", 0.5 * (a + sol.x)),
            ("optimized", sol.x),
        ]:
            delta = sim @ ((m - b) / 48)
            out.append(
                [
                    *key,
                    method,
                    len(t),
                    t.off13.isna().sum(),
                    delta.mean(),
                    delta.std(),
                    (delta < 0).mean(),
                    *np.quantile(delta, [0.05, 0.95]),
                    np.mean(abs(t.actual - m)),
                ]
            )
        players.append(
            t[TEAM + ["player_id", "before", "after", "actual"]].assign(optimized=sol.x)
        )
    save(pd.concat(players), "allocations")
    save(
        pd.DataFrame(
            out,
            columns=TEAM
            + "method players missing mean sd downside q05 q95 mae".split(),
        ),
        "scenarios",
    )


def horizons():
    h = previous("history")
    p = pd.read_csv(ROOT / "veteran/results/projection_players.csv")
    p = p[(~p.released) & (p.season >= 2018)].copy()
    p["decision"] = pd.to_datetime(p.cutoff, utc=True, format="mixed")
    p["id"] = np.arange(len(p))
    k = ["player_id", "arm", "team_id", "season"]
    a = p.merge(h, on=k)
    a = a[
        pd.to_datetime(a.game_date, utc=True) >= a.decision.dt.floor("D")
    ].sort_values(["id", "game_date"])
    out = []
    for n in [1, 10, 20, 82]:
        u = a.groupby("id").head(n)
        q = u.groupby("id").agg(
            observed=("known", "sum"),
            games=("game_id", "size"),
            active=("active", "sum"),
            minutes=("m", "mean"),
            pra_mean=("pra", "mean"),
        )
        x = p[
            [
                "id",
                "arm",
                "season",
                "kind",
                "player_id",
                "rid",
                "blend_pra",
                "prior_min",
            ]
        ].join(q, on="id")
        x["error"] = (x.blend_pra - x.pra_mean) ** 2
        out.append(x.assign(horizon=n))
    save(pd.concat(out), "followup")


if __name__ == "__main__":
    tracking()
    rotations()
    horizons()
