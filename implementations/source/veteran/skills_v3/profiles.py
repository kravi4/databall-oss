"""Snapshot-specific profiles, also refit independently on alternating whole games."""

import numpy as np
import pandas as pd
from veteran.skills_v2.profiles import hierarchical
from .events import YEARS, V2, OUT, require

STYLE = [
    "three",
    "inside",
    "creator",
    "tempo",
    "fast",
    "perimeter",
    "paint",
    "self_created",
]


def latent(g, ids, w):
    # Estimate between-player covariance after subtracting within-player sampling noise.
    x = (
        100
        * g[["creation", "finish", "defense", "loss", "own3", "own_inside"]].to_numpy()
        / g.on.to_numpy()[:, None]
    )
    n = np.bincount(ids, weights=w)
    means = np.stack([np.bincount(ids, weights=w * v) / n for v in x.T], 1)
    within = x - means[ids]
    noise = (within.T * w) @ within / max(1, len(x) - len(n)) + np.eye(
        x.shape[1]
    ) * 0.01
    ok = n >= 200
    if ok.sum() < 10:
        ok = n > 0
    mu = means[ok].mean(0)
    cov = np.cov(means[ok].T) - noise * np.mean(1 / n[ok])
    e, u = np.linalg.eigh(cov)
    prior = (u * np.maximum(e, 0.01)) @ u.T
    post = np.linalg.inv(np.linalg.inv(prior) + n[:, None, None] * np.linalg.inv(noise))
    gain = post @ np.linalg.inv(noise) * n[:, None, None]
    b = mu + (gain @ (means - mu)[:, :, None]).squeeze(-1)
    direction = np.array([1, 1, 1, 0, 0, 0])
    return b @ direction, np.sqrt(direction @ post @ direction), b


def contrast(s):
    a = s[s.matched]

    def side(col, sign):
        return pd.DataFrame(
            dict(
                player_id=a[col], effect=sign * a.effect, placebo=sign * a.placebo, n=1
            )
        )

    z = (
        pd.concat([side("incoming", 1), side("outgoing", -1)])
        .groupby("player_id")
        .sum()
    )
    z["substitution"] = (100 * z.effect / (z.n + 80)).where(z.n >= 8)
    z["pretrend"] = (100 * z.placebo / (z.n + 80)).where(z.n >= 8)
    return z[["substitution", "pretrend", "n"]]


def fit(g, s):
    players, ids = np.unique(g.player_id, return_inverse=True)
    a = g.groupby("player_id").sum(numeric_only=True).reindex(players)
    w = g.on.to_numpy(float)
    u = pd.DataFrame(index=a.index)
    u["on"] = a.on
    u["attribution"] = 100 * (a.value + a.defense) / (a.on + 500)
    u["latent"], u["posterior_sd"], b = latent(g, ids, w)
    for i, k in enumerate(
        ["creation", "finish", "defense", "loss", "own3", "own_inside"]
    ):
        u["state_" + k] = b[:, i]
    # Responses to teammates' opening types and opponent tendencies.
    z = g[["peer3", "peer_inside", "peer_self", "peer_fast"]].to_numpy() / np.maximum(
        1, (g.on - g.own).to_numpy()[:, None]
    )
    z = np.column_stack([z, g[STYLE[4:]].to_numpy()])
    centers = np.average(z, axis=0, weights=w)
    z = ((z - centers) * 10).clip(-2, 2)
    features = np.column_stack(
        [np.ones(len(g)), z, z[:, 0] * z[:, 1], z[:, 3] * z[:, 4]]
    )
    # Estimate each player’s response to teammate styles and opponent tendencies.
    response = 100 * (g.value.to_numpy() + g.defense.to_numpy()) / w
    coeff = hierarchical(ids, features, response, w, [500] + [1700] * 8 + [2400, 2400])
    for i, key in enumerate(
        ["mean_fit"] + ["coef_" + k for k in STYLE] + ["cross_space", "cross_speed"]
    ):
        u[key] = coeff[:, i]
    u.loc[a.on < 150, ["latent", "attribution", "mean_fit"]] = np.nan
    u = u.join(contrast(s))
    styles = pd.DataFrame(z, columns=STYLE)
    styles["team_id"] = g.team.to_numpy()
    team = styles[STYLE].multiply(w, axis=0).groupby(styles.team_id).sum()
    team["volume"] = styles.assign(w=w).groupby("team_id").w.sum() / 5
    team[STYLE] = team[STYLE].div((team.volume + 400) * 5, axis=0)
    return u.reset_index(), team.reset_index()


def main():
    dates = pd.read_parquet(
        V2 / "profiles.parquet", columns=["season", "snapshot"]
    ).drop_duplicates()
    prev = last = None
    stats = []
    teams = []
    audits = []
    for y in YEARS:
        g = pd.read_parquet(OUT / f"games_{y}.parquet")
        s = pd.read_parquet(OUT / f"swaps_{y}.parquet")
        games = g.sort_values(["available_at", "game_id"]).game_id.unique()
        half = {game: i % 2 for i, game in enumerate(games)}
        g["half"] = g.game_id.map(half)
        s["half"] = s.game_id.map(half)
        for arm in ["full", "strict"]:

            def select(d):
                return d if arm == "full" else d[d.trusted]

            season = select(g)
            swap = select(s)
            matched = swap[swap.matched]
            audits.append(
                [
                    y,
                    arm,
                    len(games) if arm == "full" else season.game_id.nunique(),
                    len(swap),
                    len(matched),
                    matched.effect.mean(),
                    matched.placebo.mean(),
                    matched.effect.corr(matched.placebo),
                ]
            )
            stamps = sorted(dates[dates.season == y].snapshot.unique())
            for h in [-1, 0, 1]:
                group = (
                    select(pd.concat([prev, g], ignore_index=True))
                    if h == -1
                    else season[season.half == h]
                )
                pairs = (
                    select(pd.concat([last, s], ignore_index=True))
                    if h == -1
                    else swap[swap.half == h]
                )
                for stamp in stamps if h == -1 else stamps[-1:]:
                    eligible = group[group.available_at < stamp]
                    if eligible.empty:
                        continue
                    ss = pairs[pairs.available_at < stamp]
                    p, t = fit(eligible, ss)
                    latest = max(eligible.available_at.max(), ss.available_at.max())
                    require(latest < stamp, "date leakage")
                    stats.append(
                        p.assign(
                            arm=arm, season=y, snapshot=stamp, latest=latest, half=h
                        )
                    )
                    if h == -1:
                        teams.append(t.assign(arm=arm, season=y, snapshot=stamp))
        prev, last = g, s
        print(y, flush=True)
    p = pd.concat(stats, ignore_index=True)
    p.to_parquet(OUT / "profiles.parquet", index=False)
    pd.concat(teams, ignore_index=True).to_parquet(OUT / "styles.parquet", index=False)
    rows = []
    for (arm, season), g in p.groupby(["arm", "season"]):
        for key in [
            "attribution",
            "latent",
            "substitution",
            "pretrend",
            "coef_three",
            "coef_tempo",
            "mean_fit",
        ]:
            v = (
                g[g.half >= 0]
                .pivot(index="player_id", columns="half", values=key)
                .dropna()
            )
            rows.append([arm, season, key, len(v), v[0].corr(v[1])])
    pd.DataFrame(rows, columns="arm season signal n correlation".split()).to_csv(
        OUT / "reliability.csv", index=False
    )
    pd.DataFrame(
        audits,
        columns="season arm games isolated matched mean_effect mean_pretrend shared_window_correlation".split(),
    ).to_csv(OUT / "substitutions.csv", index=False)


if __name__ == "__main__":
    main()
