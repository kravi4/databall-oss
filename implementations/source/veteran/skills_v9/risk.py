"""Replay V8 quantile atoms before testing later phase-specific adjustments."""

import numpy as np
import pandas as pd
import pickle
from sklearn.ensemble import GradientBoostingRegressor
from scipy.special import logsumexp
from veteran.skills_v6.legs import attach_legs
from veteran.skills_v8.base import ALL as F
from veteran.skills_v8.risk import score
from .base import B, ROOT, V8, old, save

GRID = (np.arange(400) + 0.5) / 400
Q8 = [0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.975]
Q9 = [
    0.01,
    0.025,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.35,
    0.5,
    0.65,
    0.75,
    0.8,
    0.85,
    0.9,
    0.95,
    0.975,
    0.99,
]


def adjust(a, prior):
    if not len(prior):
        return a
    m = a.mean()
    return (
        m
        + prior.err.sum() / (len(prior) + 80)
        + (a - m)
        * np.clip(np.sqrt((prior.sq.sum() + 80) / (len(prior) + 80)), 0.75, 1.5)
    )


def run():
    p = pd.read_csv(ROOT / "veteran/results/projection_players.csv")
    refs = pd.read_csv(V8 / "comparisons.csv")
    rng = np.random.default_rng(7401)
    v8 = old("risk").query("method=='quantile'")
    rows = []
    for r in refs[
        (refs.model == "incumbent.v8_joint")
        & refs.target.isin(["wins", "relocation", "surplus_m"])
    ].itertuples():
        f = old(f"cases/{r.target}__{r.panel}")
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
            f = f.merge(
                p[keys + cols + ["kind", "offseason"]],
                on=keys,
                how="left",
                validate="1:1",
            )
            f["phase"] = f.kind + "_" + np.where(f.offseason == 1, "summer", "season")
        else:
            f = attach_legs(f)
            cols = ["lag_rate", "lag_cost", "fraction"]
        cols += ["h_support", r.reference]
        bank = []
        for year in range(2019, 2027):
            h = f[f.season == year]
            cut = h.cutoff.min()
            t = f[(f.season < year) & (f.label_at < cut)]
            if len(t) < 30:
                continue
            a = t[cols + F].fillna(0)
            b = h[cols + F].fillna(0)
            mu = a.mean()
            sd = a.std().clip(lower=0.001)
            x = ((a - mu) / sd).clip(-4, 4)
            z = ((b - mu) / sd).clip(-4, 4)
            res = (t.actual - t[r.reference]).to_numpy()
            models = [
                GradientBoostingRegressor(
                    loss="quantile",
                    alpha=q,
                    n_estimators=24,
                    max_depth=2,
                    min_samples_leaf=12,
                    random_state=7401,
                ).fit(x, res)
                for q in Q9
            ]
            pred = np.stack([m.predict(z) for m in models], axis=1)
            with open(B / f"qr_{r.target}_{r.panel}_{year}.pkl", "wb") as handle:
                pickle.dump((mu, sd, models), handle)
            prior = pd.DataFrame(bank, columns=["label_at", "phase", "err", "sq"])
            if bank:
                prior = prior[prior.label_at < cut]
            for i, v in enumerate(h.itertuples()):
                base = h.iloc[i][r.reference]
                q = pred[i]
                a8 = base + np.interp(GRID, Q8, np.sort(q[np.isin(Q9, Q8)]))
                a9 = base + np.interp(GRID, Q9, np.sort(q))
                part = prior[prior.phase == v.phase]
                err = v.actual - a8.mean()
                bank.append(
                    (v.label_at, v.phase, err, (err / max(a8.std(), 0.01)) ** 2)
                )
                for name, atoms in [
                    ("v8", a8),
                    ("phase", adjust(a8, part)),
                    ("global", adjust(a8, prior)),
                    ("dense", a9),
                    ("dense_phase", adjust(a9, part)),
                    ("unpooled", a8 + (part.err.mean() if len(part) else 0)),
                ]:
                    sc = score(atoms, np.ones(len(atoms)), v.actual, rng)
                    rows.append(
                        dict(
                            target=r.target,
                            panel=r.panel,
                            season=year,
                            rid=v.rid,
                            player_id=v.player_id,
                            cutoff=v.cutoff,
                            label_at=v.label_at,
                            through=t.label_at.max(),
                            phase=v.phase,
                            history=len(part),
                            method=name,
                            actual=v.actual,
                            anchor=base,
                            crossing=(np.diff(q) < 0).any(),
                            sd=atoms.std(),
                            ce=-(logsumexp(-0.1 * atoms) - np.log(len(atoms))) / 0.1,
                            loss5=(atoms < -5).mean(),
                            **sc,
                        )
                    )
            print(r.target, r.panel, year)
    d = pd.DataFrame(rows)
    assert (d.through < d.cutoff).all()
    g = d.query("method=='v8'").merge(
        v8, on=["target", "panel", "rid", "season"], validate="1:1"
    )
    assert len(g) == len(v8)
    for k in ["mean", "crps", "positive", "actual"]:
        np.testing.assert_allclose(g[k + "_x"], g[k + "_y"], atol=1e-7)
    save(d, "risk")


if __name__ == "__main__":
    run()
