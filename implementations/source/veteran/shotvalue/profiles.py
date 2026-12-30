"""Prior-only player estimates and directional role-by-state interactions."""

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from ..court.pairs import styles
from .geometry import mapping
from .attention import END, COLS
from . import CACHE, COURT, OUT, KEY, PRIOR

SHOT = ["quality", "finishing", "early_share", "second_share"]
PVA = ["creation", "shot_choice", "turnover_loss", "line_gain", "realization"]
GRAV = ["observed_" + m for m in COLS] + ["inferred_" + m for m in COLS]
STATES = ["early", "other", "repeat"]
PEER = ["peer_" + v for v in STATES]
EFFECT = ["fit_" + v for v in STATES]
PLAYER = SHOT + PVA + GRAV + PEER


def profile(own, box, spatial, year, at):
    agg = own.groupby("player_id").sum(numeric_only=True)
    x = pd.DataFrame(index=agg.index)
    n, t = agg.n, agg.trip
    x["attempts"] = n
    x["involvements"] = t
    for field, values in [
        ("quality", agg.xp),
        ("early_share", agg.speed),
        ("second_share", agg.second),
    ]:
        x[field] = 100 * (values - n * values.sum() / max(1, n.sum())) / (n + 180)
    x["expected_per_shot"] = agg.xp / n.replace(0, np.nan)
    x["finishing"] = 100 * (agg.made - agg.xp) / (n + 250)
    for field, v in zip(PVA, ["net", "choice", "loss", "foul", "realized"]):
        x[field] = 100 * agg[v] / (t + 200)
    x[GRAV] = 0.0
    x["direct_data"] = False
    if at >= END:
        g, predict = spatial
        x["direct_data"] = x.index.isin(g.index)
        x[GRAV[:3]] = g[COLS].reindex(x.index, fill_value=0).to_numpy() * 2 ** (
            -(year - 2016) / 2
        )
        x[GRAV[3:]] = predict(box).reindex(x.index, fill_value=0).to_numpy()
    x["role"] = styles(box, x.index)
    return x


def interaction(hist, p):
    idx = p.index
    role = p.role.to_numpy()
    k = len(role)
    amps = np.zeros((k, 3))
    models = []
    for ctx in range(3):
        h = hist[hist.ctx == ctx]
        i = idx.get_indexer(h.shooter)
        j = idx.get_indexer(h.peer)
        ok = (i >= 0) & (j >= 0)
        i, j = i[ok], j[ok]
        key = i * k + j
        keys, loc = np.unique(key, return_inverse=True)
        n = np.bincount(loc, h.n.to_numpy()[ok]).astype(float)
        pts = np.bincount(loc, h.expected.to_numpy()[ok])
        i, j = np.divmod(keys, k)

        def avg(keys, y, prior, strength, size):
            return (np.bincount(keys, y, minlength=size) + prior * strength) / (
                np.bincount(keys, n, minlength=size) + strength
            )

        # Each shot appears four times among teammates. Divide counts by four
        # when estimating the shooter's baseline, but not a specific pair.
        mean = pts.sum() / max(1, n.sum())
        shooter = avg(i, pts, mean, 4 * 100, k)
        residual = pts - n * shooter[i]
        amp = avg(j, residual, 0, 600, k)
        amps[:, ctx] = 100 * amp
        residual -= n * amp[j]
        cell = role[i] * 5 + role[j]
        prior = avg(cell, residual, 0, 16000, 25).reshape(5, 5)
        w = np.bincount(cell, n, minlength=25).reshape(5, 5)
        a = w.sum(0) / max(1, n.sum())
        b = w.sum(1) / max(1, n.sum())
        prior = prior - (prior @ a)[:, None] - (b @ prior)[None, :] + b @ prior @ a
        prior[4] = 0
        prior[:, 4] = 0
        lifted = (residual + 900 * prior[role[i], role[j]]) / (n + 900)
        models.append((keys, n, lifted, prior, shooter, amp))
    p[PEER] = amps

    def get(shooter_id, peer_id, ctx):
        i = idx.get_indexer(shooter_id)
        j = idx.get_indexer(peer_id)
        keep = (i >= 0) & (j >= 0)
        i = np.maximum(i, 0)
        j = np.maximum(j, 0)
        keys, n, lifted, prior, shooter, amp = models[ctx]
        loc = pd.Index(keys).get_indexer(i * k + j)
        rate = prior[role[i], role[j]]
        exposure = np.zeros_like(rate)
        hit = (loc >= 0) & keep
        rate[hit] = lifted[loc[hit]]
        exposure[hit] = n[loc[hit]]
        return 100 * rate * keep, exposure, keep, shooter[i], amp[j]

    return get


def audit(get, test, season, arm, records):
    for ctx, tag in enumerate(STATES):
        sample = (
            test[test.ctx == ctx]
            .groupby(["shooter", "peer"], as_index=False)[["n", "expected"]]
            .sum()
        )
        delta, n, valid, base, amp = get(sample.shooter, sample.peer, ctx)
        observed = sample.expected.to_numpy() / sample.n.to_numpy()
        for label, subset in [
            ("known", valid & (n > 0)),
            ("new_pair", valid & (n == 0)),
        ]:

            def error(e):
                return 100 * np.sqrt(
                    np.average(
                        (observed[subset] - e[subset]) ** 2,
                        weights=sample.n.to_numpy()[subset],
                    )
                )

            records.append(
                [
                    season,
                    arm,
                    tag,
                    label,
                    int(subset.sum()),
                    sample.n.to_numpy()[subset].sum(),
                    error(base),
                    error(base + amp),
                    error(base + amp + delta / 100),
                ]
            )


def load_year(what, arm, y):
    return pd.read_parquet(CACHE / f"{what}_{arm}_{y}.parquet")


def build_season(arm, y, box, spatial, rot, pairs):
    years = range(max(2015, y - 1), y + 1)
    events = pd.concat([load_year("players", arm, k) for k in years])
    histories = [load_year("partners", arm, k) for k in years]
    directed = pd.concat(histories, ignore_index=True)
    sub = rot[(rot.arm == arm) & (rot.season == y)]
    combo = pairs[(pairs.arm == arm) & (pairs.season == y)]
    snaps = sorted(sub.snapshot.unique())
    dates = sorted(set(snaps + [pd.Timestamp(f"{y}-08-01", tz="UTC")]))
    outputs = []
    effects = []
    checks = []
    for at in dates:
        date = at.year * 100 + at.month
        before = events[events.month < date]
        if before.empty:
            continue
        past = box[(box.season >= y - 1) & (box.available_at < at)]
        p = profile(before, past, spatial, y, at)
        lookup = interaction(directed[directed.month < date], p)
        if y >= 2018 and at == dates[0]:
            audit(lookup, histories[-1][histories[-1].month >= date], y, arm, checks)
        p["arm"] = arm
        p["season"] = y
        p["snapshot"] = at
        p["last_seen"] = max(before.seen.max(), past.available_at.max())
        assert p.last_seen.iloc[0] < at
        outputs.append(p.reset_index())
        c = combo[combo.snapshot == at]
        if c.empty:
            continue
        for first, second in [("first_id", "second_id"), ("second_id", "first_id")]:
            out = (
                c[KEY + ["season", "before_min", "after_min", first, second]]
                .rename(columns={first: "shooter", second: "peer"})
                .copy()
            )
            for ctx, tag in enumerate(STATES):
                out["fit_" + tag], out["shared_" + tag], out["covered"], _, _ = lookup(
                    c[first], c[second], ctx
                )
            effects.append(out)
    pd.concat(outputs, ignore_index=True).to_parquet(
        CACHE / f"profile_{arm}_{y}.parquet", index=False
    )
    pd.concat(effects, ignore_index=True).to_parquet(
        CACHE / f"pair_{arm}_{y}.parquet", index=False
    )
    return checks


@threadpool_limits.wrap(limits=1)
def run(wait=False):
    from time import sleep

    box = pd.read_parquet(COURT / "box.parquet")
    pairs = pd.read_parquet(COURT / "pairs.parquet")
    rot = pd.read_csv(
        PRIOR / "statrapm/results/rotation.csv", parse_dates=["move_date", "snapshot"]
    )
    checks = []
    samples = {arm: box[(arm == "full") | box.trusted] for arm in ["full", "strict"]}
    spatial = {arm: mapping(arm, h) for arm, h in samples.items()}
    for y in range(2015, 2027):
        if wait:
            for _ in range(150):
                log = (CACHE / "aggregate.log").read_text()
                if str(y) in log.splitlines():
                    break
                if "Traceback" in log:
                    raise RuntimeError(log)
                sleep(2)
        for arm, h in samples.items():
            checks.extend(build_season(arm, y, h, spatial[arm], rot, pairs))
        print(y, flush=True)
    pd.DataFrame(
        checks,
        columns="season arm state sample pairs shots shooter main contextual".split(),
    ).to_csv(OUT / "context_test.csv", index=False)
    assemble(rot)


def assemble(rot):
    table = pd.concat(
        [pd.read_parquet(f) for f in sorted(CACHE.glob("profile_*.parquet"))],
        ignore_index=True,
    )
    table.to_parquet(CACHE / "profiles.parquet", index=False)
    directed = pd.concat(
        [pd.read_parquet(f) for f in sorted(CACHE.glob("pair_*.parquet"))],
        ignore_index=True,
    )
    directed.to_parquet(CACHE / "directions.parquet", index=False)
    change = (directed.after_min - directed.before_min) / 480
    d = (
        pd.concat([directed[KEY], directed[EFFECT].mul(change, axis=0)], axis=1)
        .groupby(KEY, as_index=False)
        .sum()
    )
    x = rot.merge(
        table[["season", "snapshot", "arm", "player_id", "last_seen", *PLAYER]],
        on=["season", "snapshot", "arm", "player_id"],
        how="left",
        validate="many_to_one",
    )
    z = x[PLAYER].fillna(0.0).mul((x.after - x.before) / 240, axis=0)
    summary = (
        pd.concat([x[KEY], z], axis=1)
        .groupby(KEY, as_index=False)
        .sum()
        .merge(d, on=KEY, how="left", validate="one_to_one")
        .fillna(0)
    )
    summary = summary.merge(
        x.groupby(KEY, as_index=False).agg(
            snapshot=("snapshot", "max"), latest=("last_seen", "max")
        ),
        on=KEY,
    )
    summary.to_csv(OUT / "team_features.csv", index=False)
    directed[(directed.after_min - directed.before_min).abs() >= 5].to_csv(
        OUT / "context_pairs.csv", index=False, float_format="%.5f"
    )


if __name__ == "__main__":
    run()
