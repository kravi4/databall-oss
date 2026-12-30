"""Fit models on user-supplied observations. No prediction columns accepted."""

import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from scipy.special import expit
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from kernels import lineup, choice, hurdle
from portable import player
from replay_stats import require, check


def split(g):
    require(set(g.split) == {"train", "test"}, "both train and test splits required")
    return tuple(
        g[g.split == name].copy().reset_index(drop=True) for name in ["train", "test"]
    )


def table_example(i, k):
    rng = np.random.default_rng(700 + i)
    if i == 1:
        rows = []
        for j in range(48):
            y = rng.normal(size=(10, len(lineup.SKILLS)))
            pts = 110 + 8 * y[:5, 0].mean() + 5 * rng.normal()
            for slot, v in enumerate(y):
                rows.append(
                    ["train" if j < 36 else "test", j, slot, 5 + j % 15, j % 2, pts, *v]
                )
        return pd.DataFrame(
            rows,
            columns=["split", "case", "slot", "w", "home", "actual", *lineup.SKILLS],
        )
    if i == 23:
        x = rng.normal(size=(40, 29, len(choice.FIELDS)))
        best = (x[:, :, 0] + x[:, :, 1] + rng.gumbel(size=(40, 29))).argmax(1)
        return pd.DataFrame(
            [
                [("train" if j < 30 else "test"), j, a, int(a == best[j]), *x[j, a]]
                for j in range(40)
                for a in range(29)
            ],
            columns=["split", "case", "option", "chosen", *choice.FIELDS],
        )
    n = 360
    x = rng.normal(size=(n, 4))
    y = x[:, 0] + x[:, 1] * 0.7 + x[:, 2] * x[:, 3] * 0.25 + rng.normal(size=n)
    idx = np.arange(n)
    g = pd.DataFrame(
        dict(
            split=np.where(idx < 240, "train", "test"),
            case=idx,
            season=2015 + idx // 30,
            actual=y,
            prior=x[:, 0] * 0.5,
            x1=x[:, 0],
            x2=x[:, 1],
            x3=x[:, 2] * x[:, 3],
        )
    )
    if k in ["binary", "annual"]:
        g.actual = rng.binomial(1, expit(y))
        g.prior = expit(g.prior)
    if k == "minutes":
        g["roster"] = idx // 10
        v = (y.reshape(-1, 10) * 6 + 25).clip(1, 44)
        v[:, 0] = 0
        g.actual = player.normalize(v).ravel()
        g.prior = 24.0
    if k == "panel":
        g["target"] = "T" + (g.case % 9).astype(str)
    if k in ("weighted", "history"):
        g["w"] = rng.integers(1, 20, n)
    if k == "draws":
        g["phase"] = np.where(idx % 2, "summer", "season")
    if k == "multi":
        g.actual = (x + rng.gumbel(size=x.shape)).argmax(1)
        g.prior = 0.25
    if k == "stability":
        g["defense"] = x[:, 1] + rng.normal(size=n)
        g["second_offense"] = x[:, 0] + rng.normal(size=n)
        g["second_defense"] = x[:, 1] + rng.normal(size=n)
    return g


def fit_lineup(g, path):
    check(g, "case slot", "slot w actual " + " ".join(lineup.SKILLS), "home")
    require(not g.duplicated(["case", "slot"]).any(), "duplicate normalized slot")
    g = g.sort_values(["case", "slot"])
    groups = g.groupby("case")
    require(
        g.slot.isin(range(10)).all()
        and (groups.size() == 10).all()
        and groups[["split", "actual", "home", "w"]].nunique().eq(1).all().all()
        and (g.w > 0).all(),
        "invalid lineup",
    )
    train, test = split(g)
    p = g[lineup.SKILLS].reset_index(drop=True).assign(off=0.0, stop=0.0)
    z = g.iloc[::10].reset_index(drop=True).copy()
    z[lineup.INDEX] = np.arange(1, len(g) + 1).reshape(-1, 10)
    z["size"] = z.w.astype(float)
    z["available_at"] = "training partition"
    tr, te = split(z)
    lineup.OUT = path
    lineup.train(p, tr, 2024, "local")
    model, x, d = lineup.load(p, 2024, "local")
    with torch.no_grad():
        a = model(x[te[lineup.INDEX].to_numpy().reshape(-1, 5)])
    te["control"] = d["average"] + 2.5 * (te.home - 0.5)
    te["candidate"] = te.control + 8 * (a[::2, :, 0] - a[1::2, :, 1]).mean(1).numpy()
    return te


def fit_table(g, i, k, path):
    if i == 1:
        return fit_lineup(g, path)
    if i == 23:
        check(g, "case option", " ".join(choice.FIELDS), "chosen")
        require(g.groupby("case").split.nunique().eq(1).all(), "split menu")
        tr, te = split(g.sort_values(["case", "option"]))
        for v in [tr, te]:
            require(
                v.groupby("case").size().eq(29).all()
                and v.groupby("case").chosen.sum().eq(1).all(),
                "need 29 options and one winner",
            )
        beta = choice.fit(tr)
        np.save(path / "beta.npy", beta)
        return te.assign(
            actual=te.chosen, control=0.0, candidate=te[choice.FIELDS].values @ beta
        )
    cols = sorted(c for c in g if c.startswith("x") and c[1:].isdigit())
    require(cols, "provide x1 or additional numeric features")
    extra = {
        "history": "w",
        "weighted": "w",
        "stability": "defense second_offense second_defense",
    }.get(k, "")
    check(g, "case", "season actual prior " + extra + " " + " ".join(cols))
    tr, te = split(g)
    require(
        tr.season.max() < te.season.min() and len(tr) >= 8,
        "training must precede testing, minimum 8 rows",
    )
    if k == "panel":
        require(set(te.target) <= set(tr.target), "untrained target")
        rows = []
        for j, (target, z) in enumerate(te.groupby("target")):
            sub = path / str(j)
            sub.mkdir()
            rows.append(
                fit_table(
                    pd.concat([tr[tr.target == target], z], ignore_index=True),
                    i,
                    "rmse",
                    sub,
                )
            )
        return pd.concat(rows)
    scaler = StandardScaler()
    x = scaler.fit_transform(tr[cols])
    h = scaler.transform(te[cols])
    require(np.any(scaler.var_ > 0), "no feature variation")
    y = tr.actual.to_numpy(float)
    te["control"] = te.prior
    state = {"mean": scaler.mean_, "scale": scaler.scale_, "features": np.array(cols)}
    if k == "minutes":
        require(not set(tr.roster) & set(te.roster), "split roster")
        te["candidate"], _ = hurdle.hurdle(tr, te, cols)
    elif k == "draws":
        mu, sd = player.gaussian(x, y, h)
        rng = np.random.default_rng(200 + i)
        draws = 64
        noise = rng.normal(size=(len(te), draws))
        a = np.repeat(te.index, draws)
        out = te.loc[a].reset_index(drop=True)
        out["draw"] = np.tile(np.arange(draws), len(te))
        out["control"] = (
            te.prior.to_numpy()[:, None]
            + rng.choice(y - tr.prior.to_numpy(), noise.shape)
        ).ravel()
        out["candidate"] = (mu[:, None] + sd[:, None] * noise).ravel()
        return out
    elif k in ("binary", "annual", "multi"):
        if k != "multi":
            require(set(y) == {0, 1}, "binary labels required")
        model = LogisticRegression(C=0.2, max_iter=500).fit(x, y)
        state.update(weights=model.coef_, bias=model.intercept_, classes=model.classes_)
        prob = model.predict_proba(h)
        if k == "multi":
            n = len(model.classes_)
            require(set(te.actual) <= set(model.classes_), "unseen class")
            te = pd.DataFrame(
                dict(
                    case=np.repeat(te.case.to_numpy(), n),
                    option=np.tile(model.classes_, len(te)),
                    actual=(te.actual.to_numpy()[:, None] == model.classes_)
                    .astype(int)
                    .ravel(),
                    control=1 / n,
                    candidate=prob.ravel(),
                )
            )
        else:
            te["candidate"] = prob[:, 1]
    elif k == "stability":
        model = Ridge(alpha=10).fit(x, tr[["actual", "defense"]])
        te[["control", "candidate"]] = model.predict(h)
        state.update(weights=model.coef_, bias=model.intercept_)
    else:
        # A common origin freezes held-out labels for the whole projection.
        z = pd.concat([tr, te], ignore_index=True)
        z["cutoff"] = pd.to_datetime(z.season.astype(str) + "-01-01")
        z["label_at"] = z.cutoff + pd.Timedelta(days=364)
        z.loc[len(tr) :, "actual"] = 0.0
        z.loc[len(tr) :, "season"] = te.season.min()
        z["released"] = False
        weight = "w" if k in ["weighted", "history"] else None
        if weight:
            require((z.w > 0).all(), "positive weights required")
        version = next(
            v
            for v, start in reversed(
                list(enumerate([1, 2, 3, 4, 10, 15, 21, 25, 30], 5))
            )
            if i >= start
        )
        plan = json.loads(
            (
                Path(__file__).parent / f"source/veteran/skills_v{version}/plan.json"
            ).read_text()
        )
        plan["min_train"] = 8
        pred, used, _ = player.fit(z, cols, "prior", plan, weight)
        require(used[-len(te) :].all(), "learner abstained")
        te["candidate"] = pred[-len(te) :]
        sd = tr[cols].std(ddof=1).to_numpy()
        keep = sd > 1e-10
        design = np.clip(
            (tr[cols].to_numpy()[:, keep] - scaler.mean_[keep]) / sd[keep], -4, 4
        )
        w = tr.w.to_numpy() if weight else np.ones(len(tr))
        cross = design.T * (w / w.mean())
        b = np.linalg.solve(
            cross @ design + np.eye(keep.sum()) * plan["regularization"] * len(tr),
            cross @ (y - tr.prior.to_numpy()),
        )
        state.update(weights=b, scale=sd, active=keep)
        np.testing.assert_allclose(
            te.prior
            + np.clip(
                (te[cols].to_numpy()[:, keep] - scaler.mean_[keep]) / sd[keep], -4, 4
            )
            @ b,
            te.candidate,
            atol=1e-7,
        )
        if k == "interval":
            q = np.quantile(abs(y - tr.prior.to_numpy() - design @ b), 0.9)
            te = te.assign(
                lower=te.candidate - q,
                upper=te.candidate + q,
                issued=te.season.astype(str) + "-01-01",
                closed=te.season.astype(str) + "-12-31",
            )
    np.savez(path / "state.npz", **state)
    return te
