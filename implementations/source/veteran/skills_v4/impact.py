"""Separate off/def seasonal RAPM. A frozen preseason prior sees no current-season outcomes."""

import numpy as np
import pandas as pd
from scipy.linalg import solve
from veteran.statrapm.fit import LINE, design
from .state import YEARS, OUT, ROOT, V3, require
from .representation import learn, PRIORS, EMBED
from threadpoolctl import threadpool_limits

RAPM = [
    "season_ridge",
    "decayed",
    "age_prior",
    "box_prior",
    "tracking_prior",
    "skill_prior",
    "adaptive",
    "dynamic_rapm",
]
REPS = ["emb_" + m for m in EMBED]


def solve_map(g, b, prior, precision):
    # Columns share the same regularization. Intercept and home advantage remain free.
    penalty = np.r_[np.broadcast_to(precision, g.shape[0] - 2), 0.0, 0.0]
    lhs = g.copy()
    lhs.flat[:: len(g) + 1] += penalty
    rhs = b[:, None] + penalty[:, None] * np.vstack(
        [prior, np.zeros((2, prior.shape[1]))]
    )
    return solve(lhs, rhs, assume_a="pos", check_finite=True)[:-2]


def stats(g, ids):
    ix = np.searchsorted(ids, g[LINE].to_numpy())
    x = design(ix, len(ids), g.home.to_numpy(float))
    return (x.T @ x).toarray(), x.T @ (100 * g.points.to_numpy(float))


def merge_gram(ids, old):
    k = len(ids)
    gram = np.zeros((2 * k + 2, 2 * k + 2))
    rhs = np.zeros(2 * k + 2)
    for j, (prior, G, B) in enumerate(old[::-1], 1):
        ii = np.searchsorted(ids, prior)
        idx = np.r_[ii, k + ii, 2 * k, 2 * k + 1]
        gram[np.ix_(idx, idx)] += (0.55**j) * G
        rhs[idx] += (0.55**j) * B
    return gram, rhs


def main():
    states = pd.read_parquet(OUT / "states.parquet")
    require(states.age.dropna().between(16, 50).all(), "invalid birth date")
    dates = pd.read_parquet(
        V3 / "profiles.parquet", columns=["season", "snapshot"]
    ).drop_duplicates()
    cal = pd.read_csv(OUT / "calendar.csv", index_col=0, parse_dates=["start", "end"])
    frames = []
    audit = []
    training = {"full": [], "strict": []}
    history = {"full": [], "strict": []}
    emb_rows = []
    for year in YEARS:
        start = cal.loc[year, "start"]
        end = cal.loc[year, "end"]
        stop = (
            cal.loc[year + 1, "start"]
            if year < 2026
            else pd.Timestamp("2027-01-01", tz="UTC")
        )
        c = pd.read_parquet(
            ROOT / "var/court/chains.parquet", filters=[("season", "=", year)]
        ).sort_values("available_at")
        valid = c[LINE].fillna(-1).to_numpy()
        c = c[(valid.min(1) > 0) & (np.diff(np.sort(valid, axis=1), axis=1) > 0).all(1)]
        require(
            c.available_at.min() >= start and c.available_at.max() <= end, "calendar"
        )
        for arm in ["full", "strict"]:
            a = c if arm == "full" else c[c.trusted]
            old = history[arm][-2:]
            ids = np.unique(
                np.concatenate([a[LINE].to_numpy().ravel(), *[h[0] for h in old]])
            )
            k = len(ids)
            carry, rhs = merge_gram(ids, old)
            gram = np.zeros_like(carry)
            b = np.zeros_like(rhs)
            current = (
                states[
                    (states.arm == arm)
                    & (states.snapshot >= start)
                    & (states.snapshot < stop)
                ]
                .copy()
                .reset_index(drop=True)
            )
            opening = current[current.snapshot == start].copy()
            fitted = len(training[arm]) > 0
            pred = {}
            if fitted:
                t = pd.concat(training[arm], ignore_index=True)
                require(t.closed.max() < start, "late prior")
                pred, embedding = learn(t, current)
                for method, coords in embedding.items():
                    f = current[["player_id", "arm", "snapshot"]].copy()
                    for j in range(coords.shape[1]):
                        f["z" + str(j)] = coords[:, j]
                    emb_rows.append(f.assign(method=method, basis=year))
                for m, arr in pred.items():
                    current["emb_" + m] = arr.sum(1)
                current["filtered"] = current.emb_skill_prior
            opening_idx = opening.set_index("player_id").index
            prior = np.zeros((2 * k, len(PRIORS)))
            unc = np.ones(k)
            if fitted:
                for j, m in enumerate(PRIORS):
                    z = (
                        pd.DataFrame(pred[m][opening.index], index=opening_idx)
                        .reindex(ids)
                        .fillna(0)
                    )
                    prior[:, j] = z.to_numpy().T.ravel()
                unc = (
                    opening.set_index("player_id")
                    .uncertainty.reindex(ids)
                    .fillna(1.0)
                    .to_numpy()
                )
            precision = np.tile(2500 * np.clip(1.35 - 0.8 * unc, 0.5, 1.35), 2)
            left = 0
            forecast_dates = set(current.snapshot.unique()) - {start}
            for date in sorted(forecast_dates | {end + pd.Timedelta(seconds=1)}):
                right = a.available_at.searchsorted(date)
                if right > left:
                    H, h = stats(a.iloc[left:right], ids)
                    gram += H
                    b += h
                    left = right
                if not right:
                    continue
                fixed = solve_map(
                    gram, b, np.column_stack([np.zeros(2 * k), prior]), 2500.0
                )
                if date == end + pd.Timedelta(seconds=1):
                    season = pd.DataFrame(
                        dict(
                            player_id=ids,
                            off=fixed[:k, 0],
                            **{"def": fixed[k:, 0]},
                            poss=gram.diagonal()[:k],
                        )
                    )
                    tr = opening.merge(season, on="player_id", validate="1:1")
                    tr = tr[(tr.exposure >= 150) & (tr.poss >= 200)]
                    if len(tr):
                        training[arm].append(tr.assign(closed=end))
                    audit.append(
                        [
                            year,
                            arm,
                            len(a),
                            len(tr),
                            len(t) if fitted else 0,
                            t.closed.max() if fitted else None,
                            start,
                        ]
                    )
                if date not in forecast_dates:
                    continue
                decay = solve_map(gram + carry, b + rhs, np.zeros((2 * k, 1)), 2500.0)[
                    :, 0
                ]
                out = pd.DataFrame(
                    dict(
                        player_id=ids,
                        season_ridge=fixed[:k, 0] + fixed[k:, 0],
                        decayed=decay[:k] + decay[k:],
                    )
                )
                if fitted:
                    for j, m in enumerate(PRIORS, 1):
                        out[m + "_off"] = fixed[:k, j]
                        out[m + "_def"] = fixed[k:, j]
                        out[m] = fixed[:k, j] + fixed[k:, j]
                    # Both variants use fixed preseason information and disjoint current games.
                    dynamic = 0.5 * prior[:, 3] + 0.5 * prior[:, 4:].mean(1)
                    adaptive = solve_map(
                        gram, b, np.column_stack([prior[:, 3], dynamic]), precision
                    )
                    for j, m in enumerate(["adaptive", "dynamic_rapm"]):
                        out[m + "_off"] = adaptive[:k, j]
                        out[m + "_def"] = adaptive[k:, j]
                        out[m] = adaptive[:k, j] + adaptive[k:, j]
                out["poss"] = gram.diagonal()[:k]
                out.loc[out.poss < 1, "season_ridge"] = np.nan
                out = out.merge(
                    current[current.snapshot == date], on="player_id", validate="1:1"
                )
                out["lineup_latest"] = a.available_at.iloc[right - 1]
                out["prior_end"] = t.closed.max() if fitted else pd.NaT
                frames.append(out[out.exposure >= 75])
            require(left == len(a), "incomplete season")
            history[arm] = old[-1:] + [(ids, gram, b)]
        print(year, flush=True)
    profiles = pd.concat(frames, ignore_index=True).merge(
        dates, on="snapshot", how="inner"
    )
    require(
        not profiles.duplicated(["season", "arm", "snapshot", "player_id"]).any(),
        "keys",
    )
    require(
        (profiles.latest < profiles.snapshot).all()
        and (profiles.lineup_latest < profiles.snapshot).all(),
        "late profile",
    )
    profiles.to_parquet(OUT / "profiles.parquet", index=False)
    pd.concat(emb_rows, ignore_index=True).to_parquet(
        OUT / "embeddings.parquet", index=False
    )
    pd.DataFrame(
        audit,
        columns="year arm possessions new_training training last_label start".split(),
    ).to_csv(OUT / "prior_audit.csv", index=False)
    print(len(profiles))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
