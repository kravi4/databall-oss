import numpy as np
from scipy.sparse import csr_matrix
from .base import V5, V6, TEAM, L, KEY, ALL, ARMS, old, save, read, csv, pd
from veteran.skills_v12.base import parent as previous
from itertools import combinations


def profile(z, g, prior=None):
    ids, ix = np.unique(z[L].values.flatten(), return_inverse=True)
    n = len(ids)
    ix = ix.reshape(-1, 10)
    ix[:, 5:] += n
    X = csr_matrix(
        (np.ones(ix.size), ix.flatten(), np.arange(0, ix.size + 1, 10)),
        shape=(len(z), 2 * n),
    )
    A = X[:, :n]
    w = np.where(z.trusted, 1.0, 0.5)
    y = np.c_[
        100 * z.points.astype(float)
        - z.league
        + z.oppD
        - (z.home.astype(float) * 2 - 1) * 1.25,
        z.three,
        z.rim,
        z.giveaway,
    ].astype(float)
    y = np.nan_to_num(y)
    y -= np.average(y, axis=0, weights=w)
    gram = (X.T @ X.multiply(w[:, None])).toarray()
    precision = gram + 800 * np.eye(2 * n)
    rhs = X.T @ (y * w[:, None])
    if prior is not None:
        lag = prior.reindex(ids).fillna(0)
        rhs[:, 0] += 400 * np.r_[lag.off13, -lag.def13]
    b = np.linalg.solve(precision, rhs)
    residual = y[:, 0] - X @ b[:, 0]
    exposure = A.T @ w

    def mean(v):
        return A.T @ (w * v) / np.maximum(exposure, 1)

    p = pd.DataFrame(
        dict(
            off13=b[:n, 0],
            def13=-b[n:, 0],
            sos13=mean(z.oppD.values),
            arc13=100 * b[:n, 1],
            rim13=100 * b[:n, 2],
            ball13=-100 * b[:n, 3],
            poss=exposure,
        ),
        index=pd.Index(ids, name="player_id"),
    )
    p["se"] = np.sqrt(np.linalg.inv(precision).diagonal()[:n]) * np.std(residual)
    g = g[g.known].copy()
    x = g.m.fillna(0)
    v = g.pra.fillna(0)
    grp = g.player_id
    x = x - x.groupby(grp).transform("mean")
    v = v - v.groupby(grp).transform("mean")
    for k, u, d in [
        ("role13", x, 600),
        ("curve13", x**2 - (x**2).groupby(grp).transform("mean"), 60000),
    ]:
        p[k] = (u * v).groupby(grp).sum() / ((u**2).groupby(grp).sum() + d)
    p["depth13"] = mean((A @ b[:n, 0])) - b[:n, 0]
    count = (A.T @ A.multiply(w[:, None])).toarray()
    r = (A.T @ A.multiply((w * residual)[:, None])).toarray()
    np.fill_diagonal(count, 0)
    np.fill_diagonal(r, 0)
    pair = r / (count + 1500)
    p["pair13"] = (pair * count).sum(1) / np.maximum(count.sum(1), 1)
    p["spread13"] = p.arc13 * p.rim13
    p["synergy13"] = p.role13 * p.depth13
    i, j = np.where(count > 0)
    edges = pd.DataFrame(
        dict(
            i=ids[i],
            j=ids[j],
            n=count[i, j],
            pair=pair[i, j],
            direction=p.role13.values[i] * p.arc13.values[j],
        )
    )
    return p, edges


def prepare():
    history = previous("history")
    states = read("states")
    out = []
    pairs = []
    stats = []
    last = {}
    for y in range(2015, 2027):
        data = pd.read_parquet(V6.parent / f"pos_{y}.parquet")
        freeze = pd.Timestamp(f"{y}-06-01", tz="UTC")
        for arm in ARMS:
            z = data[
                (data.available_at < freeze) & (data.trusted | (arm == "full"))
            ].merge(
                states.query("arm==@arm")[["game_id", "team", "league", "oppD"]],
                on=["game_id", "team"],
                validate="m:1",
                how="left",
            )
            assert z.oppD.notna().all()
            h = history.query("season==@y and arm==@arm and available_at<@freeze")
            p, e = profile(z, h, last.get(arm))
            last[arm] = p
            out.append(
                p.reset_index().assign(
                    season=y + 1,
                    arm=arm,
                    latest=max(z.available_at.max(), h.available_at.max()),
                )
            )
            pairs.append(e.assign(season=y + 1, arm=arm))
            halves = [
                profile(v, h[h.game_id.isin(v.game_id)])[0]
                for _, v in z.groupby(pd.factorize(z.game_id)[0] % 2)
            ]
            stats.extend(
                [[y, arm, k, r] for k, r in halves[0].corrwith(halves[1]).items()]
            )
        print(y, flush=True)
    p = pd.concat(out)
    save(p, "profiles")
    save(pd.concat(pairs), "pairs")
    csv(pd.DataFrame(stats, columns=["season", "arm", "metric", "split"]), "halves")
    roster(p)


def roster(p):
    r = old("rotations")[TEAM + ["player_id", "before", "after", "cutoff"]].merge(
        p, on=KEY, how="left", validate="m:1"
    )
    assert (r.latest.isna() | (r.latest < r.cutoff)).all()
    r[ALL] = (
        r[ALL]
        .fillna(
            p.groupby(["arm", "season"])[ALL]
            .mean()
            .reindex(pd.MultiIndex.from_frame(r[["arm", "season"]]))
            .set_axis(r.index)
        )
        .mul((r.after - r.before) / 48, axis=0)
    )
    save(r.groupby(TEAM)[ALL].sum().reset_index(), "team")


def lineup(arm):
    u = read("profiles").query("arm==@arm")
    g = pd.read_parquet(
        V5.parent / f"games_{arm}.parquet",
        columns=["season", "team", "game_id", "unseen", "novel", "weight", *L],
    )
    edges = read("pairs").query("arm==@arm")
    blocks = []
    for y, z in g[g.season >= 2018].groupby("season"):
        b = u[u.season == y].set_index("player_id")[ALL]
        a = np.zeros((len(z), len(ALL)))
        for i, k in enumerate(L):
            a += (1 if i < 5 else -1) * b.reindex(z[k]).fillna(0).to_numpy(dtype=float)
        # Differences of interactions on each side. Unobserved shared residuals shrink to zero.
        a[:, -3:] = 0
        e = edges[edges.season == y]
        ids = np.unique(np.r_[z[L].values.ravel(), e.i.values, e.j.values])
        matrix = np.zeros((len(ids), len(ids)))
        matrix[np.searchsorted(ids, e.i), np.searchsorted(ids, e.j)] = e.pair
        skills = b.reindex(ids).fillna(0)
        for sign, line in [(1, L[:5]), (-1, L[5:])]:
            it = np.searchsorted(ids, z[line].values)
            arc = skills.arc13.values[it]
            role = skills.role13.to_numpy(float)[it]
            rim = skills.rim13.values[it]
            a[:, -3] += sign * sum(
                matrix[it[:, i], it[:, j]] for i, j in combinations(range(5), 2)
            )
            a[:, -2] += sign * (arc.sum(1) * rim.sum(1) - (arc * rim).sum(1))
            a[:, -1] += sign * (role.sum(1) * arc.sum(1) - (role * arc).sum(1))
        z = z.copy()
        z[ALL] = a
        blocks.append(z)
    a = pd.concat(blocks)
    for target, mask in [("unseen", a.unseen), ("opponent", a.novel.eq(True))]:
        keys = ["game_id", "team"] + (L[:5] if target == "unseen" else [])
        f = a[mask].copy()
        f[ALL] = f[ALL].mul(f.weight, axis=0)
        t = f.groupby(keys)[ALL + ["weight"]].sum()
        save(t[ALL].div(t.weight, axis=0).reset_index(), target + "_" + arm)


if __name__ == "__main__":
    prepare()
    for arm in ARMS:
        lineup(arm)
