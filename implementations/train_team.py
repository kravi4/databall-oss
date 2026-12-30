"""Matched on/off cell accounting, game-level discovery and posterior fitting."""

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from replay_stats import check, require
from kernels import posterior
from portable import teammates
from train_tables import split

CHANNELS = dict(dunk=0.45, rim=0.25, cut=0.45, layup=0.35, lob=0.65)


def cells(i):
    rng = np.random.default_rng(i)
    rows = []
    for j in range(14):
        for game in range(24):
            for arm in [0, 1]:
                n = 30
                attempts = rng.integers(4, 10)
                dunks = rng.binomial(2, 0.12 + arm * 0.18)
                fg = 2 * (
                    rng.binomial(dunks, 0.8) + rng.binomial(attempts - dunks, 0.43)
                )
                rec = fg + rng.integers(3)
                src = arm * rng.integers(2, 11)
                total = src + rec + rng.integers(10, 22)
                rows.append(
                    [
                        "train" if game < 12 else "test",
                        j,
                        100 + j % 4,
                        200 + j,
                        game,
                        arm,
                        n,
                        rec,
                        attempts,
                        fg,
                        dunks,
                        rng.binomial(attempts - dunks, 0.4) + dunks,
                        rng.binomial(attempts, 0.15),
                        rng.binomial(attempts - dunks, 0.3),
                        rng.binomial(dunks, 0.45),
                        arm * rng.binomial(dunks, 0.55),
                        total,
                        src,
                    ]
                )
    out = pd.DataFrame(
        rows,
        columns="split id i j game arm n points attempts fg dunk rim cut layup lob direct total src".split(),
    )

    if i == 69:
        out = out.assign(
            shots=25,
            throws=out.points - out.fg,
            losses=2,
            fta=2,
            credited=out.total,
            opp="team" + (out.game % 7).astype(str),
        )
    return out


def fit_cells(g, i, path):
    identifiers = "split id i j game".split() + (["opp"] if i == 69 else [])
    check(g, "id game arm", " ".join(c for c in g if c not in identifiers), "arm")
    require(not g.duplicated(["id", "game", "arm"]).any(), "duplicate normalized arm")
    require(
        (g.groupby(["id", "game"]).size() == 2).all()
        and g.groupby(["id", "game"]).n.nunique().eq(1).all(),
        "unmatched arms",
    )
    require(
        (g.n > 0).all()
        and (g.attempts > 0).all()
        and (g.fg <= g.points).all()
        and (g.points + g.src <= g.total).all()
        and (g.direct <= g.dunk).all()
        and ((g.arm == 1) | (g.direct + g.src == 0)).all(),
        "invalid exposure or credit",
    )
    require(
        (g[list(CHANNELS)].le(g.attempts, axis=0)).all().all()
        and g.drop(columns=identifiers).ge(0).all().all(),
        "invalid counts",
    )
    require(
        g.groupby("id")[["i", "j"]].nunique().eq(1).all().all() and (g.i != g.j).all(),
        "inconsistent pair",
    )
    train, test = split(g)
    require(
        set(train.id) == set(test.id) and not set(train.game) & set(test.game),
        "require same pairs and separate games",
    )
    if i in (61, 63, 64):
        if i == 63:
            # Prior field points per attempt with a common ten-attempt prior.
            a = train.groupby("j")[["attempts", "fg"]].sum()
            prior = (a.fg + 10) / (a.attempts + 10)
            prior.to_csv(path / "prior.csv")
            test["expected"] = test.attempts * test.j.map(prior)
        else:
            test["expected"] = 0.0
        return test.rename(columns={"dunk": "dunks"})
    if i == 69:
        a, b = [
            test[test.arm == j].set_index(["id", "game"]).sort_index() for j in range(2)
        ]
        z = (
            b[["total", "points", "src", "attempts"]]
            - a[["total", "points", "src", "attempts"]]
        )
        # Require explicit non-recipient team accounting for the collective endpoint.
        for c in ["shots", "throws", "losses", "fta", "credited"]:
            z[c] = b[c] - a[c]
        z["opp"] = a.opp
        require(a.opp.equals(b.opp), "opponent mismatch")
        z["mass"] = a.n
        return z.reset_index().rename(
            columns=dict(game="game_id", points="rec", attempts="fga")
        )

    def stats(v, k):
        a, b = [v[v.arm == j].set_index(["id", "game"]).sort_index() for j in range(2)]
        diff = b[k] - a[k]
        mass = a.n.groupby(level=0).sum()
        games = diff.groupby(level=0).size()
        delta = 100 * diff.groupby(level=0).sum() / mass
        error = 100 * diff - a.n * delta.reindex(a.index, level=0)
        se = (error.pow(2).groupby(level=0).sum() * games / (games - 1)).pow(0.5) / mass
        return pd.DataFrame(
            dict(
                delta=delta,
                mass=mass,
                games=games,
                ess=mass**2 / a.n.pow(2).groupby(level=0).sum(),
                se=se,
                pos=(diff > 0).groupby(level=0).sum(),
                neg=(diff < 0).groupby(level=0).sum(),
            )
        )

    rows = []
    for k, prior in CHANNELS.items():
        a = stats(train, k)
        b = (
            stats(test, k)
            .rename(columns={"delta": "held"})
            .rename(columns=lambda x: x if x == "held" else "held_" + x)
        )
        z = a.join(b).assign(channel=k, novel=0).reset_index()
        if i == 68:
            x = train.assign(comp="regular", tier="local", k=0, m=train.n)
            fitted, weights = posterior.fit(x, x[k].to_numpy(float), prior)
            np.save(path / (k + ".npy"), weights)
            z = z.merge(fitted, on="id", validate="1:1")
        rows.append(z)
    return pd.concat(rows, ignore_index=True)


def shot_example():
    rng = np.random.default_rng(63)
    n = 1680
    j = np.arange(n) % 12
    z = rng.integers(0, 7, n)
    prior = 0.65 - 0.05 * z
    hits = rng.binomial(1, expit(logit(prior) + 0.7 * np.sin(j)))
    return pd.DataFrame(
        dict(
            split=np.where(np.arange(n) < 840, "train", "test"),
            case=np.arange(n),
            j=j,
            z=z,
            hit=hits,
            prior=prior,
        )
    )


def zone_fit(g, path):
    check(g, "case", "z prior", "hit")
    require(
        g.z.isin(range(7)).all() and g.prior.between(0, 1, inclusive="neither").all(),
        "invalid zone inputs",
    )
    a, b = split(g)
    ids, global_effect, local, *_ = teammates.fit(a, "prior", True)
    ix = pd.Index(ids).get_indexer(b.j)
    require((ix >= 0).all(), "unseen player")
    np.savez(
        path / "offsets.npz",
        ids=np.asarray(ids, dtype=str),
        player=global_effect,
        zone=local,
    )
    p = expit(logit(b.prior) + global_effect[ix] + local[ix, b.z.to_numpy(int)])
    return dict(
        base_brier=float(((b.prior - b.hit) ** 2).mean()),
        adjusted_brier=float(((p - b.hit) ** 2).mean()),
    )
