"""Common-support scoring for the public study endpoint replays."""

import numpy as np
import pandas as pd
from scipy.stats import binom
from portable import player, teammates
from run import run


def require(ok, message):
    if not ok:
        raise ValueError(message)


def check(g, keys, numbers, flags=""):
    require(not g.empty and not g.isna().any().any(), "empty or missing data")
    require(not g.duplicated(keys.split()).any(), f"duplicate key {keys}")
    for field in numbers.split() + flags.split():
        g[field] = pd.to_numeric(g[field], errors="raise")
        require(np.isfinite(g[field]).all(), f"nonfinite {field}")
    for field in flags.split():
        require(g[field].isin([0, 1]).all(), f"invalid binary {field}")


def summary(a, b):
    return dict(reference=float(a), challenger=float(b), difference=float(b - a))


def loss(g, kind):
    if kind == "history":
        check(g, "case", "season w actual control candidate")
        return {
            k: float(v) if np.isfinite(v) else None
            for k, v in run("history", g).iloc[0].items()
        }
    if kind == "draws":
        check(g, "case draw", "actual control candidate")
        result = []
        for _, v in g.groupby("case"):
            require(
                len(v) >= 2 and v.actual.nunique() == 1 and v.phase.nunique() == 1,
                "draws need a fixed case",
            )
            result.append(
                [
                    v.phase.iloc[0],
                    v.actual.iloc[0],
                    *[
                        player.distribution(
                            v[x].to_numpy(), np.ones(len(v)), v.actual.iloc[0]
                        )
                        for x in ["control", "candidate"]
                    ],
                ]
            )

        def evaluate(r):
            a, b = [np.array([row[i] for row in r]) for i in [2, 3]]
            return dict(
                cases=len(r),
                crps=summary(a[:, 0].mean(), b[:, 0].mean()),
                coverage90=summary(a[:, 2].mean(), b[:, 2].mean()),
                positive_forecast_losses=sum(int(x[3][6] > 0 and x[1] <= 0) for x in r),
            )

        return dict(
            overall=evaluate(result),
            by_phase={
                str(k): evaluate([r for r in result if r[0] == k])
                for k in sorted(g.phase.unique())
            },
        )
    if kind in ("rank", "multi"):
        check(g, "case option", "control candidate", "actual")
        z = g.groupby("case")
        require(
            (z.actual.sum() == 1).all() and (z.size() >= 2).all(),
            "one observed choice per menu",
        )
        if kind == "rank":

            def top(x):
                v = g.sort_values([x, "option"], ascending=[False, True])
                return v.groupby("case").head(5).actual.sum() / len(z)

            return dict(top5=summary(top("control"), top("candidate")))
        for x in ["control", "candidate"]:
            require(
                g[x].between(0, 1).all() and np.allclose(z[x].sum(), 1),
                "invalid probability simplex",
            )
        return dict(
            brier=summary(
                *[
                    ((g[x] - g.actual) ** 2).sum() / len(z)
                    for x in ["control", "candidate"]
                ]
            )
        )
    if kind == "panel":
        check(g, "case target", "actual control candidate")
        return {k: loss(v, "rmse") for k, v in g.groupby("target")}
    check(
        g,
        "case",
        "control candidate" if kind == "stability" else "actual control candidate",
    )
    if kind == "stability":
        check(g, "case", "second_offense second_defense")

        def corr(x, y):
            require(
                len(x) >= 3 and x.nunique() > 1 and y.nunique() > 1,
                "undefined correlation",
            )
            return x.corr(y)

        return dict(
            offense=corr(g.control, g.second_offense),
            defense=corr(g.candidate, g.second_defense),
        )
    if kind == "minutes":
        require(
            g[["actual", "control", "candidate"]].ge(0).all().all(), "negative minutes"
        )
        g["candidate"] = g.candidate.astype(float)
        for _, v in g.groupby("roster"):
            require(
                (v.candidate > 0).sum() >= 5
                and np.isclose(v.actual.sum(), 240)
                and v.actual.max() <= 48,
                "invalid regulation roster",
            )
            if g.attrs.get("project"):
                require((v.candidate <= 48).all(), "minutes above 48")
                g.loc[v.index, "candidate"] = player.allocate(
                    v.candidate.to_numpy(float)[None],
                    (v.candidate.to_numpy() > 0)[None],
                    np.ones((1, len(v))),
                )[0]
    if kind in ("binary", "annual"):
        require(
            g.actual.isin([0, 1]).all()
            and g[["control", "candidate"]]
            .apply(lambda s: s.between(0, 1))
            .all()
            .all(),
            "invalid binary forecast",
        )

        def brier(key):
            e = (g[key] - g.actual) ** 2
            return e.groupby(g.season).mean().mean() if kind == "annual" else e.mean()

        return dict(brier=summary(brier("control"), brier("candidate")))
    if kind == "weighted":
        check(g, "case", "w")
        require((g.w > 0).all(), "nonpositive exposure")

    def rmse(k):
        return np.sqrt(
            np.average(
                (g.actual - g[k]) ** 2, weights=g.w if kind == "weighted" else None
            )
        )

    out = dict(rmse=summary(rmse("control"), rmse("candidate")))
    if kind == "interval":
        check(g, "case", "lower upper")
        require((g.lower <= g.upper).all(), "reversed interval")
        require(
            (
                pd.to_datetime(g.issued, utc=True) < pd.to_datetime(g.closed, utc=True)
            ).all(),
            "forecast issued too late",
        )
        out.update(
            coverage90=g.actual.between(g.lower, g.upper).mean(),
            mean_width=(g.upper - g.lower).mean(),
        )
    if kind == "minutes":
        out["max_budget_error"] = (
            (g.groupby("roster").candidate.sum() - 240).abs().max()
        )
    return out


def directional(g, kind):
    if kind == "collective":
        check(
            g, "id game_id", "mass total shots throws losses src rec fta fga credited"
        )
        z = run("collective", g)
        return dict(
            pairs=len(z),
            recipient_positive=int((z.rec > 0).sum()),
            offset=int(z.offset.sum()),
            team_mean=z.total.mean(),
            recipient_mean=z.rec.mean(),
        )
    if kind in ("search", "balanced"):
        return discovery(g, kind)
    fields = "n points attempts fg expected dunks direct"
    check(g, "id game arm", fields, "arm")
    require(
        (g.n > 0).all()
        and (g[fields.split()] >= 0).all().all()
        and (g.direct <= g.dunks).all()
        and (g.dunks <= g.attempts).all()
        and (g.fg <= g.points).all(),
        "invalid counts",
    )
    require((g.groupby(["id", "game"]).size() == 2).all(), "missing matched arm")
    require(
        (g.groupby(["id", "game"]).n.nunique() == 1).all(), "provide matched exposures"
    )
    require(
        (g.loc[g.arm == 0, "direct"] == 0).all(), "source cannot assist while absent"
    )
    rows = []
    for _, pair in g.groupby("id"):
        effects = []
        for arm in [0, 1]:
            v = pair[pair.arm == arm]
            n = v.n.sum()
            if not teammates.floor(n, len(v), n * n / (v.n**2).sum()):
                break
            s = v[fields.split()].sum()
            if kind == "volume":
                r = dict(points100=100 * s.points / n, attempts100=100 * s.attempts / n)
            elif kind == "finishing":
                r = dict(dunks100=100 * s.dunks / n, direct100=100 * s.direct / n)
            else:
                if not s.attempts:
                    break
                r = dict(
                    quality=s.expected / s.attempts,
                    execution=(s.fg - s.expected) / s.attempts,
                    value=s.fg / s.attempts,
                )
            effects.append(r)
        if len(effects) == 2:
            rows.append({k: effects[1][k] - effects[0][k] for k in effects[0]})
    require(rows, "no pair meets the support floor")
    return dict(
        eligible=len(rows),
        excluded=g.id.nunique() - len(rows),
        mean_lift=pd.DataFrame(rows).mean().to_dict(),
    )


def discovery(g, kind):
    fields = "delta se mass games ess pos neg held held_mass held_games held_ess held_pos held_neg"
    if kind == "balanced":
        fields += " theta sigma scale"
    check(g, "id channel", fields, "novel")
    require((g["se"] >= 0).all(), "negative uncertainty")
    require(
        (g.groupby("id").channel.nunique() == g.channel.nunique()).all(),
        "incomplete channel family",
    )
    for prefix in ["", "held_"]:
        a, b, n, e, m = [g[prefix + k] for k in ("pos", "neg", "games", "ess", "mass")]
        require(
            (a + b <= n).all()
            and (e <= n + 1e-8).all()
            and (m >= 0).all()
            and (e >= 0).all()
            and all(((x >= 0) & (x % 1 == 0)).all() for x in [a, b, n]),
            "invalid game support",
        )
    d = g.delta.abs()
    eligible = (g.games >= 4) & (g.ess >= 3) & (g.mass >= 30)
    ok = (
        eligible
        & (g.held_games >= 3)
        & (g.held_ess >= 2)
        & (g.held_mass >= 20)
        & (d > 1e-10)
    )
    g["repeat"] = ok & (g.held * np.sign(g.delta) >= 1)
    p = np.where(
        ok,
        binom.sf(
            np.where(g.delta > 0, g.held_pos, g.held_neg) - 1,
            g.held_pos + g.held_neg,
            0.5,
        ),
        1,
    )
    q = teammates.by(p)
    if kind == "balanced":
        from scipy.special import ndtr

        require((g.sigma > 0).all() and (g.scale > 0).all(), "invalid posterior scale")
        eligible &= d > 1e-10
        g["score"] = ndtr(
            (g.theta * np.sign(g.delta) - 2 * np.arcsinh(0.5 / g.scale)) / g.sigma
        ) / np.sqrt(1 + g.mass * g.scale / 100)
    else:
        persist = np.where(g.delta > 0, g.pos, g.neg) / g.games.clip(lower=1)
        g["score"] = (
            d
            / (1 + g.se)
            * np.sqrt(g.mass / (g.mass + 100))
            * (0.5 + 0.5 * persist)
            * (1 + 0.1 * g.novel)
            * d.clip(upper=1)
        )
    g["magnitude"] = d
    v = (
        g[eligible]
        .sort_values(["score", "id", "channel"], ascending=[False, True, True])
        .copy()
    )
    require(len(v), "no eligible leads")
    v["within"] = v.groupby("channel").cumcount()
    ref, alt = (
        (v, v.sort_values("within", kind="stable"))
        if kind == "balanced"
        else (
            v.sort_values(
                ["magnitude", "id", "channel"], ascending=[False, True, True]
            ),
            v,
        )
    )

    def top(v):
        z = v.head(50)
        return dict(
            selected=len(z),
            channels=z.channel.nunique(),
            repeats=int(z["repeat"].sum()),
        )

    return dict(
        hypotheses=len(g),
        eligible=len(v),
        testable=int(ok.sum()),
        confirmed=int(((q <= 0.05) & g["repeat"]).sum()),
        reference=top(ref),
        challenger=top(alt),
    )
