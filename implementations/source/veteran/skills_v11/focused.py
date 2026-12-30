"""Three preregistered historical tests and paired inference."""

import numpy as np
import pandas as pd
import pickle
from scipy.stats import t as student, norm
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.preprocessing import StandardScaler
from scipy.special import logit
from veteran.validation.score import designs, holm
from .base import B, ALL, KEY, ARMS, parent, read, save, csv


def fit(t, z, k, y, tag, log=False):
    sc = StandardScaler()
    x = sc.fit_transform(t[k].fillna(0))
    reg = LogisticRegression(C=0.25) if log else Ridge(alpha=len(t))
    reg.fit(x, y)
    with open(B / (tag + ".pkl"), "wb") as f:
        pickle.dump((k, sc, reg), f)
    test = sc.transform(z[k].fillna(0))
    return reg.predict_proba(test)[:, 1] if log else reg.predict(test)


def fit_models():
    out = [[], [], []]
    for arm in ARMS:
        g = (
            parent("pregame")
            .merge(
                read("context"), on=["season", "arm", "game_id", "team"], validate="1:1"
            )
            .query("arm==@arm")
            .sort_values(["game_id", "team"])
        )
        assert (
            len(g) == len(parent("pregame").query("arm==@arm"))
            and g.groupby("game_id").size().eq(2).all()
        )
        w = g[["arm", "season", "game_id", "team", "day", "closed"]].iloc[::2].copy()
        for k in [
            "pts",
            "reverse",
            "epv",
            "def10",
            "adapt",
            "attack",
            "context",
            "team_pre",
            "off_pre",
            "league_pre",
        ]:
            w[k] = np.diff(g[k].values.reshape(-1, 2)).ravel()
        w["model"] = w.reverse
        w["pre"] = w.team_pre
        w["no_context"] = w.reverse
        r = (
            parent("rotations")
            .merge(read("profiles")[KEY + ALL], on=KEY, how="left", validate="m:1")
            .query("arm==@arm")
            .copy()
        )
        r["model"] = np.where(r.new.eq(1), r.direct, r.partial)
        e = parent("economic").query("panel==@arm").copy()
        e["rank11"] = e.mu - 0.25 * e.scale
        e["odds"] = logit(e.platt.clip(0.001, 0.999))
        e["prob"] = e.platt
        for y in range(2019, 2027):
            tag = arm + str(y)
            z = w[w.season == y]
            t = w[(w.season < y) & (w.closed < z.day.min())]
            for name, k, base in [
                (
                    "model",
                    ["epv", "reverse", "def10", "adapt", "attack", "context"],
                    "reverse",
                ),
                (
                    "no_context",
                    ["epv", "reverse", "def10", "adapt", "attack"],
                    "reverse",
                ),
                ("pre", ["league_pre", "team_pre", "off_pre", "attack"], "team_pre"),
            ]:
                w.loc[z.index, name] = z[base] + fit(
                    t, z, k, t.pts - t[base], name + tag
                )
            z = r[(r.season == y) & (r.new == 1)]
            t = r[
                (r.season < y)
                & (r.new == 1)
                & (r.label_at < r.loc[r.season == y, "cutoff"].min())
            ]
            r.loc[z.index, "model"] = (
                z.direct
                + fit(
                    t,
                    z,
                    ["direct", "route", "before", "after"] + ALL,
                    t.actual - t.direct,
                    "incoming" + tag,
                )
            ).clip(0, 48)
            if y > 2020:
                z = e[e.season == y]
                t = e[(e.season < y) & (e.label_at < z.cutoff.min())]
                e.loc[z.index, "prob"] = fit(
                    t, z, ["odds", "rank11"], t.label, "sign" + tag, True
                )
        for k in ["rank11", "platt", "stack", "phase_logit", "mu", "location"]:
            e["sel_" + k] = e.groupby("season")[k].rank(
                method="first", ascending=False
            ) <= e.groupby("season").flag.transform("sum")
        assert (e.sel_mu == e.flag).all()
        for a, b in zip(out, [w, r, e]):
            a.append(b)
    for k, f in zip(["margins", "rotations", "economic"], out):
        save(pd.concat(f), k)


def run():
    fit_models()
    results = []
    annual = []
    power = []
    clusters = []
    tests = []
    for arm in ARMS:
        w = read("margins").query("arm==@arm")
        r = read("rotations").query("arm==@arm")
        e = read("economic").query("panel==@arm")
        for key, h, base, models in [
            ("margin", w, "reverse", ["epv", "adapt", "def10", "no_context", "model"]),
            ("pregame", w, "team_pre", ["league_pre", "off_pre", "pre"]),
            ("incoming", r[r.new == 1], "direct", ["route", "balanced", "model"]),
            ("returning", r[r.new == 0], "partial", ["direct", "balanced", "model"]),
            ("overall", r, "route", ["direct", "balanced", "model"]),
            ("sign", e, "platt", ["phase_logit", "stack", "prob"]),
            (
                "screen",
                e,
                "flag",
                [
                    "sel_" + k
                    for k in [
                        "mu",
                        "rank11",
                        "platt",
                        "stack",
                        "phase_logit",
                        "location",
                    ]
                ],
            ),
        ]:
            for k in models:
                q = h.copy()
                m = 1 if key in ["sign", "screen"] else 2
                for c, name in [("a", k), ("b", base)]:
                    q[c] = (
                        -q.actual * q[name]
                        if key == "screen"
                        else (
                            (
                                q.pts
                                if key in ["margin", "pregame"]
                                else q.label
                                if key == "sign"
                                else q.actual
                            )
                            - q[name]
                        )
                        ** 2
                    )
                q["n"] = q.flag.astype(int) if key == "screen" else 1
                v = q.groupby("season")[["n", "a", "b"]].sum()
                n = len(v)
                weights, sign = designs(n, 10000, 11401)

                def score(u):
                    return (u[..., 1:] / u[..., 0:1]) ** (1 / m)

                def delta(u):
                    z = score(u)
                    return z[..., 0] - z[..., 1]

                a, b = score(v.values.sum(0))
                low, high = np.quantile(delta(weights @ v.values), [0.025, 0.975])
                results.append([arm, key, k, int(v.n.sum()), b, a, a - b, low, high])
                phase = {
                    ("margin", "model"): "4W",
                    ("incoming", "model"): "4X",
                    ("screen", "sel_rank11"): "4Y",
                }.get((key, k))
                if not phase or arm != "strict":
                    continue
                x = delta(v.values)
                x[abs(x) < 1e-7] = 0
                p = np.mean(abs(sign @ x) >= abs(x.sum()) - 1e-12)
                gain = 1 - a / b if phase != "4Y" else b - a
                tests.append(
                    [
                        phase,
                        int(v.n.sum()),
                        b,
                        a,
                        a - b,
                        gain,
                        low,
                        high,
                        p,
                        phase == "4X",
                    ]
                )
                power.append(
                    [
                        phase,
                        n,
                        x.std(ddof=1),
                        (student.ppf(1 - 0.05 / 6, n - 1) + norm.ppf(0.8))
                        * x.std(ddof=1)
                        / np.sqrt(n),
                        min(1, 2.0 ** (1 - int(np.count_nonzero(x)))),
                    ]
                )
                for year, nn, (aa, bb), omit in zip(
                    v.index, v.n, score(v.values), delta(v.values.sum(0) - v.values)
                ):
                    annual.append([phase, year, nn, bb, aa, aa - bb, omit])
                for field in [
                    "game_id",
                    "team_id",
                    "player_id",
                    "trade_id",
                    "move_date",
                ]:
                    if field not in q or (phase == "4Y" and field != "move_date"):
                        continue
                    u = q.groupby(field)[["n", "a", "b"]].sum()
                    if phase == "4Y":
                        # On dates, selections differ. Resample both denominators.
                        u["na"] = q.groupby(field)[k].sum()
                    rng = np.random.default_rng(11401)
                    vals = []
                    for _ in range(50):
                        s = (
                            rng.multinomial(len(u), np.ones(len(u)) / len(u), 100)
                            @ u.values
                        )
                        vals.extend(
                            s[:, 1] / s[:, 3] - s[:, 2] / s[:, 0]
                            if phase == "4Y"
                            else delta(s)
                        )
                    clusters.append(
                        [phase, field, len(u), *np.quantile(vals, [0.025, 0.975])]
                    )
    for name, rows, fields in [
        ("annual", annual, "phase season n base score delta omit"),
        ("secondary", results, "arm endpoint model n base score delta low high"),
        ("power", power, "phase n sd mde floor"),
        ("clusters", clusters, "phase cluster n low high"),
    ]:
        csv(pd.DataFrame(rows, columns=fields.split()), name)
    z = pd.DataFrame(
        tests, columns="phase n base score delta gain low high p guard".split()
    )
    z["holm"] = holm(z.p)
    z["passes"] = (
        z.guard
        & (z.high < 0)
        & (z.holm < 0.05)
        & (z.gain >= np.where(z.phase == "4Y", 0.25, 0.005))
    )
    csv(z, "focused")
    print(z)


if __name__ == "__main__":
    run()
