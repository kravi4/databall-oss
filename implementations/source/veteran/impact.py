"""Cutoff-specific offensive and defensive RAPM and soft player archetypes."""

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, diags
from scipy.sparse.linalg import cg
from scipy.special import softmax
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from .prepare import CACHE

STYLE = "twos threes fta ast tov reb stl blk rim midrange".split()
LINEUPS = "o1 o2 o3 o4 o5 d1 d2 d3 d4 d5".split()
IMPACT = ["rapm_off", "rapm_def", "incoming_rapm"]
ROLE = ["role_overlap", "role_balance", "role_replacement"]
SIZES = (6, 10, 16)


def rapm(frame, penalty=2500.0):
    """Solve weighted ridge on lineup means with free intercept and home indicator."""
    ids, idx = np.unique(frame[LINEUPS].to_numpy().ravel(), return_inverse=True)
    k = len(ids)
    idx = idx.reshape(-1, 10)
    idx[:, 5:] += k
    n = frame.n.to_numpy(float)
    home = frame.home.to_numpy(float)
    cols = np.column_stack([idx, np.full(len(n), 2 * k), np.full(len(n), 2 * k + 1)])
    values = np.column_stack(
        [np.ones((len(n), 5)), -np.ones((len(n), 5)), np.ones(len(n)), home]
    )
    x = csr_matrix(
        (values.ravel(), cols.ravel(), np.arange(0, 12 * len(n) + 1, 12)),
        shape=(len(n), 2 * k + 2),
    )
    gram = x.T @ x.multiply(n[:, None]) + diags([penalty] * (2 * k) + [0.0, 0.0])
    rhs = x.T @ (100 * frame.pts.to_numpy(float))
    beta, status = cg(gram, rhs, M=diags(1 / gram.diagonal()), rtol=1e-10)
    if status != 0:
        raise ArithmeticError(status)
    return pd.DataFrame(
        dict(
            off=beta[:k],
            defense=beta[k : 2 * k],
            exposure=gram.diagonal()[: 2 * k].reshape(2, k).sum(axis=0) - 2 * penalty,
        ),
        index=pd.Index(ids, name="player_id"),
    )


def rates(box, tracking=None):
    sums = box.groupby("player_id")[["minutes", *STYLE]].sum()
    mins = sums.pop("minutes")
    # Stabilize small samples with 100 league-average minutes.
    profile = 36 * (sums + 100 * sums.sum() / mins.sum()).div(mins + 100, axis=0)
    if tracking is not None and len(tracking):
        profile = profile.join(tracking)
    return profile, mins


def memberships(profile, mins, k):
    train = mins >= 100
    x = profile.fillna(profile.loc[train].median()).fillna(0)
    scale = StandardScaler().fit(x.loc[train])
    z = scale.transform(x).clip(-4, 4)
    pca = PCA(n_components=0.9, svd_solver="full").fit(z[train])
    factors = pca.transform(z)
    km = KMeans(k, n_init=5, random_state=42).fit(factors[train])
    distances = km.transform(factors) ** 2
    temperature = max(np.median(distances[train].min(axis=1)), 1e-6)
    probs = softmax(-distances / (2 * temperature), axis=1)
    centers = scale.inverse_transform(pca.inverse_transform(km.cluster_centers_))
    return pd.DataFrame(probs, index=x.index), pd.DataFrame(centers, columns=x.columns)


def history(df, year, date, cutoff, arm):
    mask = (
        (df.season >= year - 1)
        & (df.season <= year)
        & (df.game_date < date)
        & (df.available_at < cutoff)
    )
    if arm == "strict":
        mask &= df.trusted
    return df[mask]


def role_change(p, inc, out, rotation):
    def mix(weights):
        return (
            weights.to_numpy()
            @ p.reindex(weights.index).fillna(1 / p.shape[1]).to_numpy()
            / max(weights.sum(), 1e-9)
        )

    incoming, departing = mix(inc), mix(out)
    retained = mix(rotation.drop(out.index, errors="ignore"))

    def overlap(a, b):
        return np.minimum(a, b).sum()

    before = retained * (240 - out.sum()) + departing * out.sum()
    after = retained * (240 - inc.sum()) + incoming * inc.sum()
    return [
        overlap(incoming, retained),
        ((before / 240) ** 2).sum() - ((after / 240) ** 2).sum(),
        overlap(incoming, departing),
    ]


def read(name):
    return pd.read_parquet(CACHE / f"{name}.parquet")


@threadpool_limits.wrap(limits=1)
def build():
    games, box, lag, players, rot, packages = map(
        read, ["matchups", "style", "lagged", "player_features", "rotation", "features"]
    )
    rows = []
    profiles = []
    centers = []
    for (year, date, cutoff, arm), group in packages.groupby(
        ["season", "move_date", "cutoff", "arm"]
    ):
        g = history(games, year, date, cutoff, arm)
        b = history(box, year, date, cutoff, arm)
        rating = rapm(g)
        moves = players[(players.move_date == date) & (players.arm == arm)].set_index(
            "player_id"
        )
        rotation = rot[(rot.move_date == date) & (rot.arm == arm)]
        past = (
            lag[lag.end_year == year - 1]
            .drop(columns="end_year")
            .set_index("player_id")
        )
        meta = dict(season=year, move_date=date, arm=arm, cutoff=cutoff)
        prof, mins = rates(b)
        member = {}
        for k in SIZES:
            member[str(k)], center = memberships(prof, mins, k)
            centers.append(
                center.rename_axis("cluster")
                .reset_index()
                .assign(**meta, k=k, tracking=False)
            )
        if arm == "full":
            enriched, _ = rates(b, past)
            member["tracked"], center = memberships(enriched, mins, 10)
            centers.append(
                center.rename_axis("cluster")
                .reset_index()
                .assign(**meta, k=10, tracking=True)
            )
        profiles.append(
            rating.join(prof, how="outer")
            .join(member["10"].add_prefix("role_"))
            .assign(**meta, minutes=mins)
            .reset_index()
        )
        for team in group.team_id:
            inc = moves.loc[moves.to_team_id == team, "workload"]
            out = moves.loc[moves.from_team_id == team, "workload"]
            base = rotation[rotation.team_id == team].set_index("player_id").minutes
            effect = rating[["off", "defense"]].reindex(moves.index).fillna(0)
            incoming = inc @ effect.loc[inc.index] / 48
            change = incoming - out @ effect.loc[out.index] / 48
            record = dict(
                **meta,
                team_id=team,
                latest=max(g.available_at.max(), b.available_at.max()),
                possessions=g.n.sum(),
                non_strict=g.loc[~g.trusted, "n"].sum(),
                rapm_off=change.off,
                rapm_def=change.defense,
                incoming_rapm=incoming.sum(),
                incoming_players=len(inc),
                rated=inc.index.isin(rating.index).sum(),
                profiled=inc.index.isin(prof.index).sum(),
                prior_tracking=inc.index.isin(past.index).sum() if arm == "full" else 0,
            )
            for key, p in member.items():
                record.update(
                    zip(
                        [f"{c}_{key}" for c in ROLE],
                        role_change(p, inc, out, base),
                        strict=True,
                    )
                )
            rows.append(record)
        if (
            arm == "strict"
            and date == packages.loc[packages.season == year, "move_date"].max()
        ):
            print("Completed", year, flush=True)
    path = CACHE.parent
    pd.DataFrame(rows).to_parquet(path / "impact.parquet", index=False)
    pd.concat(profiles).to_parquet(path / "profiles.parquet", index=False)
    pd.concat(centers).to_parquet(path / "centers.parquet", index=False)


if __name__ == "__main__":
    build()
