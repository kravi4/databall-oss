"""Ex ante trade searches. No evaluation labels enter the negotiation."""

from itertools import combinations
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from ..cba.rules import S
from ..franchise.assets import contract
from ..routes.model import RESULTS

CACHE = Path("var/market")


def read(name):
    return pd.read_csv(RESULTS / (name + ".csv"))


def offices(year, teams, legs, picks, lots, claims):
    cut = pd.Timestamp(year, 2, 1)
    since = cut - pd.DateOffset(years=3)
    past = legs[legs.day.between(since, cut, inclusive="left")]
    buy = past.groupby("dst")
    sell = past.groupby("src")
    f = teams.set_index("team_id")[["abbr", "pressure", "playoff", "title"]].copy()
    f["received"] = buy.size()
    f["sent"] = sell.size()
    f["multi"] = past.groupby(["dst", "trade_id"]).size().gt(1).groupby(level=0).sum()
    f["deals"] = buy.trade_id.nunique()
    assets = picks[picks.observed.between(since, cut, inclusive="left")]
    f["pick_net"] = assets.dst.value_counts().sub(
        assets.src.value_counts(), fill_value=0
    )
    live = lots[(lots.day < cut) & (lots.expires >= cut)]
    f["exception"] = (
        live.groupby(["team_id", "lot"])
        .delta.sum()
        .clip(lower=0)
        .groupby(level=0)
        .max()
    )
    owed = claims[
        (claims.season == year)
        & (claims.observed < cut)
        & (claims.draft_year >= year)
        & (claims.draft_year <= year + 2)
    ]
    for r in [1, 2]:
        # Reserve outgoing obligations even if another pick was acquired.
        f[f"owed{r}"] = (
            owed[(owed.round_no == r) & (owed.balance < 0)].groupby("team_id").size()
        )
    f["pressure"] = f.pressure.fillna(1)
    f = f.fillna(0)
    f["tilt"] = ((f.received - f.sent) / (f.sent + f.received + 15)).clip(-0.25, 0.25)
    f["patience"] = (f.pick_net / (15 + f.sent + f.received)).clip(-0.3, 0.3)
    f["bundle"] = (f.multi + 2) / (f.deals + 8)
    f["latest"] = past.day.max()
    return f


def terms(y, curve):
    return {
        "none": 0,
        "swap": contract(curve, 1, 2, swap=True),
        "second": contract(curve, 2, 1),
        "two_seconds": contract(curve, 2, 1) + contract(curve, 2, 2),
        "lottery_protected": contract(curve, 1, 1, protected=14),
        "top5_protected": contract(curve, 1, 1, protected=5),
        "first": contract(curve, 1, 1),
        "first_second": contract(curve, 1, 1) + contract(curve, 2, 2),
    }


def matches(y, give, take, post, count, exception):
    r = S[y]
    base = give * 125 // 100
    if y < 2024:
        pct = 150 if y <= 2017 else 175
        limit = np.where(
            post <= r["tax"],
            np.maximum(
                base + 100000, np.minimum(give * pct // 100 + 100000, give + 5000000)
            ),
            base + 100000,
        )
    else:
        inc = 7500000 * r["cap"] // S[2024]["cap"]
        limit = np.where(
            post > r["first"],
            give * (110 if y == 2024 else 100) // 100,
            np.maximum(np.minimum(2 * give + 250000, give + inc), base + 250000),
        )
        if y >= 2025:
            limit = np.where((count > 1) & (post > r["second"]), -1, limit)
    match = (give > 0) & (take <= limit)
    room = post <= r["cap"]
    tpe = (give == 0) & (take <= exception) & ((y < 2025) | (post <= r["first"]))
    return (post >= 0) & (match | room | tpe)


@lru_cache(None)
def groups(n):
    return np.array(
        [list(c) + [-1] * (3 - k) for k in range(4) for c in combinations(range(n), k)],
        int,
    )


def pairs(a, b, salary):
    # All singles, pairs against singles, and unilateral transfers. Salary neighbors for larger exchanges.
    def cross(i, j):
        return np.repeat(i, len(j)), np.tile(j, len(i))

    def near(i, j):
        if not len(i) or not len(j):
            return np.array([], int), np.array([], int)
        z = j[salary[j].argsort(kind="stable")]
        k = np.searchsorted(salary[z], salary[i])
        return np.repeat(i, 2), z[
            np.stack([k - 1, k], axis=1).clip(0, len(z) - 1).ravel()
        ]

    return np.concatenate(
        [
            np.stack(e, axis=1)
            for e in [
                cross(a[1], np.r_[b[0], b[1], b[2]]),
                cross(a[2], np.r_[b[0], b[1]]),
                cross(a[0], np.r_[b[1], b[2]]),
                near(a[2], b[2]),
                near(a[3], b[1]),
                near(b[3], a[1])[::-1],
            ]
        ]
    )


def search(y, arm, p, f, curve, routes):
    cap = S[y]["cap"]
    p = p.reset_index(drop=True)
    # Contemporaneous minutes and age predict missing salary share using linked quotes only.
    a = np.column_stack([np.ones(len(p)), p.mpg, p.age_input, p.mpg**2])
    known = p.usd.gt(0)
    beta = np.linalg.lstsq(a[known], np.log(p.usd[known] / cap), rcond=None)[0]
    pay = (
        p.usd.where(known, np.exp(a @ beta).clip(0.008, 0.32) * cap).round().astype(int)
    )
    p["estimate"] = pay
    assert p.player_id.is_unique
    clubs = f.index.to_numpy()
    team = f.index.get_indexer(p.team_id)
    blocks = []
    ids = []
    offset = 0
    for t in range(30):
        ix = np.where(team == t)[0]
        local = groups(len(ix))
        blocks.append(np.r_[ix, -1][local])
        ids.append([offset + np.where((local >= 0).sum(1) == k)[0] for k in range(4)])
        offset += len(local)
    bundles = np.vstack(blocks)
    owner = np.repeat(np.arange(30), [len(z) for z in blocks])

    def total(v):
        return np.r_[v, 0][bundles].sum(1)

    dollars = total(pay)
    n = total(np.ones(len(p), int))
    estimated = total((~known).astype(int))
    ij = np.concatenate(
        [pairs(ids[t], ids[u], dollars) for t, u in combinations(range(30), 2)]
    )
    i, j = ij.T
    pre = (f.pressure.to_numpy() * cap).round().astype(int)
    exc = f.exception.to_numpy()

    def legal(i, j):
        t = owner[i]
        return matches(
            y,
            dollars[i],
            dollars[j],
            pre[t] + dollars[j] - dollars[i],
            n[i],
            np.where(n[j] == 1, exc[t], 0),
        )

    ok = legal(i, j) & legal(j, i)
    i, j = np.divmod(np.unique(i[ok] * len(bundles) + j[ok]), len(bundles))
    del ij, ok
    # Value in production minutes. Clubs that historically banked picks price them higher.
    minutes = p.mpg.clip(0, 38) * 82
    now = total(minutes + 250 * p.impact)
    future = total(
        minutes
        * (
            (27 - p.age_input).clip(-8, 8) * 0.032
            + p.growth.fillna(0).clip(-5, 5) * 0.04
        )
    )
    demand = (
        routes.pivot(index="player_id", columns="dst", values="joint")
        .reindex(index=p.player_id, columns=clubs)
        .fillna(0)
        .to_numpy()
    )
    logp = np.vstack([np.log(demand.clip(1e-9)), np.zeros(30)])

    def flow(i, j):
        return logp[bundles[i], owner[j, None]].sum(1)

    likelihood = np.exp((flow(i, j) + flow(j, i)) / (n[i] + n[j]))

    def gain(i, j, personal):
        t = owner[i]
        urgency = f.playoff.to_numpy()[t] + (f.tilt.to_numpy()[t] if personal else 0)
        budget = np.clip(f.pressure.to_numpy()[t], 0.8, 1.4)
        change = (
            (now[j] - now[i])
            + (1 - urgency) * (future[j] - future[i])
            - (dollars[j] - dollars[i]) / cap * 10500 * budget
        )
        return change - 75 * np.abs(n[i] - n[j])

    values = terms(y, curve)

    def negotiate(personal):
        left = gain(i, j, personal)
        right = gain(j, i, personal)
        high = left > right
        payer = np.where(high, owner[i], owner[j])
        w = 1 + f.patience.to_numpy() if personal else np.ones(30)
        best = np.minimum(left, right)
        code = np.zeros(len(i), int)
        for k, (name, v) in enumerate(values.items()):
            if not k:
                continue
            valid = np.ones(len(i), bool)
            if name not in ["second", "two_seconds"]:
                valid &= f.owed1.to_numpy()[payer] == 0
            if "second" in name:
                valid &= f.owed2.to_numpy()[payer] == 0
            delta = np.where(high, v, -v)
            score = np.minimum(left - delta * w[owner[i]], right + delta * w[owner[j]])
            take = valid & (score > best)
            best[take] = score[take]
            code[take] = np.where(high[take], k, -k)
        support = likelihood.copy()
        if personal:
            for sender, r in [(i, j), (j, i)]:
                pref = f.bundle.to_numpy()[owner[sender]]
                support *= np.where(n[r] > 1, pref / 0.25, (1 - pref) / 0.75) ** 0.5
        return (
            best,
            code,
            support
            * np.clip(best / 500, 0, 1)
            * np.where(estimated[i] + estimated[j] > 0, 0.5, 1),
        )

    generic, basecode, base = negotiate(False)
    floor, code, score = negotiate(True)

    # A zero-player side requires consideration even if it sheds payroll.
    def funded(c):
        return ((n[i] > 0) | (c > 0)) & ((n[j] > 0) | (c < 0))

    score[~funded(code)] = 0
    base[~funded(basecode)] = 0

    def slate(v):
        chosen = np.zeros(len(i), bool)
        taken = set()
        pos = np.flatnonzero(v > 0)
        for k in pos[np.argsort(-v[pos], kind="stable")]:
            if v[k] <= 0 or len(taken) == 30:
                break
            t, u = owner[i[k]], owner[j[k]]
            if t not in taken and u not in taken:
                taken.update((t, u))
                chosen[k] = True
        return chosen

    selected = slate(score)
    pooled = slate(base)

    def labels(ids):
        return ["+".join(map(str, pids[b[b >= 0]])) for b in bundles[ids]]

    pids = p.player_id.to_numpy()
    # Compact arrays preserve all salary-screened combinations for independent replay.
    np.savez(
        CACHE / f"{y}_{arm}",
        bundles=bundles,
        pids=pids,
        teams=clubs[owner],
        i=i,
        j=j,
        score=score,
        base=base,
        code=code,
        basecode=basecode,
        estimated=estimated,
        selected=selected,
        pooled=pooled,
    )
    keep = selected | pooled
    h = i[keep]
    k = j[keep]
    deals = pd.DataFrame(
        dict(
            season=y,
            arm=arm,
            a=clubs[owner[h]],
            b=clubs[owner[k]],
            send_a=labels(h),
            send_b=labels(k),
            salary_a=dollars[h],
            salary_b=dollars[k],
            imputed=estimated[h] + estimated[k],
            asset=[list(values)[abs(c)] for c in code[keep]],
            payer=np.where(
                code[keep] > 0,
                clubs[owner[h]],
                np.where(code[keep] < 0, clubs[owner[k]], 0),
            ),
            floor=floor[keep],
            score=score[keep],
            selected=selected[keep],
            pooled=pooled[keep],
            pooled_floor=generic[keep],
            pooled_asset=[list(values)[abs(c)] for c in basecode[keep]],
            pooled_payer=np.where(
                basecode[keep] > 0,
                clubs[owner[h]],
                np.where(basecode[keep] < 0, clubs[owner[k]], 0),
            ),
        )
    )
    valid = score > 0
    owners = np.r_[owner[i[valid]], owner[j[valid]]]
    f["options"] = np.bincount(owners, minlength=30)
    best = np.zeros(30)
    np.maximum.at(best, owners, np.tile(score[valid], 2))
    f["best"] = best
    print(y, arm, len(p), len(i), sum(score > 0), sum(selected), flush=True)
    return deals, p


def run(years=None):
    CACHE.mkdir(parents=True, exist_ok=True)
    p = read("decision_players")
    odds = read("league_odds")
    legs = read("franchise_legs")
    picks = read("franchise_picks")
    lots = read("history_lots")
    claims = read("league_claims")
    for a, c in [
        (legs, "day"),
        (lots, "day"),
        (lots, "expires"),
        (picks, "observed"),
        (claims, "observed"),
    ]:
        a[c] = pd.to_datetime(a[c], utc=True).dt.tz_localize(None)
    curves = read("franchise_prices")
    routes = pd.read_parquet(
        RESULTS / "route_predictions.parquet",
        columns=["season", "arm", "player_id", "dst", "joint"],
    )

    for (y, arm), g in p.groupby(["season", "arm"]):
        if years is not None and y not in years:
            continue
        f = offices(
            y,
            odds[(odds.season == y) & (odds.arm == arm)].sort_values("team_id"),
            legs,
            picks,
            lots,
            claims,
        )
        d, r = search(
            y,
            arm,
            g,
            f,
            curves[curves.season == y].sort_values("slot").value.to_numpy(),
            routes[(routes.season == y) & (routes.arm == arm)],
        )
        d.to_csv(CACHE / f"{y}_{arm}_slates.csv", index=False)
        r[["season", "arm", "team_id", "player_id", "usd", "estimate"]].to_csv(
            CACHE / f"{y}_{arm}_rosters.csv", index=False
        )
        f.reset_index().assign(season=y, arm=arm).to_csv(
            CACHE / f"{y}_{arm}_offices.csv", index=False
        )
    if years is None:
        publish()


def publish():
    for key in ["offices", "slates", "rosters"]:
        frames = [
            pd.read_csv(
                CACHE / f"{y}_{arm}_{key}.csv", dtype={"send_a": str, "send_b": str}
            )
            for y in range(2015, 2027)
            for arm in ["full", "strict"]
        ]
        pd.concat(frames).to_csv(RESULTS / f"market_{key}.csv", index=False)


if __name__ == "__main__":
    run()
