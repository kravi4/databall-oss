"""Align added acquisition packages with the frozen trade design."""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from threadpoolctl import threadpool_limits
from .population import CACHE
from .snapshots import dates
from ..impact import read, history
from ..rotation import pairs, simulate, ROLES
from ..strength import fit_strength, schedule_effect
from ..transfer import transfer
from ..simulate import KEYS

KEY = ["move_date", "team_id"]
SIDE = KEY + ["player_id"]
CONTEXT = ["pace", "spacing", "creation", "offense"]


def table(name):
    return pd.read_parquet(CACHE / f"{name}.parquet")


def new_data():
    pk = table("expanded").query("horizon==25").copy()
    pk["snapshot"] = dates(pk)
    pk = pk.merge(pd.DataFrame({"arm": ["full", "strict"]}), how="cross")
    team = table("team_windows")
    pk = pk.merge(team, on=KEY + ["arm"], how="left")
    pk["cold"] = pk.team_n.isna()
    pk["rolling_net"] = pk.rolling_net.fillna(0)
    pk["team_n"] = pk.team_n.fillna(1)
    for col, default in zip(CONTEXT, [98, 0.33, 24, 108]):
        pk[col] = pk[col].fillna(default)
    players = pk.merge(table("sides"), on=KEY + ["season"]).merge(
        table("player_windows").rename(columns={"team_id": "origin"}),
        on=["move_date", "origin", "arm", "player_id"],
        how="left",
        validate="many_to_one",
    )
    origin = team.rename(
        columns={
            "team_id": "origin",
            "team_n": "origin_n",
            **{c: "old_" + c for c in CONTEXT},
        }
    )
    players = players.merge(
        origin[
            ["move_date", "arm", "origin", "origin_n", *["old_" + c for c in CONTEXT]]
        ],
        on=["move_date", "arm", "origin"],
        how="left",
        validate="many_to_one",
    )
    for c in CONTEXT:
        players[c + "_change"] = (players[c] - players["old_" + c]).fillna(0)
    players["origin_n"] = players.origin_n.fillna(1)
    stats = ["old_minutes", "old_fgm", "old_fga", "old_three", "appearances", "starts"]
    players[stats] = players[stats].fillna(0)
    players["workload"] = players.old_minutes / players.origin_n
    players.loc[players.released, "workload"] = 0.0
    return pk, players


def demand(players, ratings):
    x = players.merge(
        ratings[["snapshot", "season", "arm", "player_id", "off", "defense", "latest"]],
        on=["snapshot", "season", "arm", "player_id"],
        how="left",
        validate="many_to_one",
    )
    x["rated"] = x.off.notna()
    x[["off", "defense"]] = x[["off", "defense"]].fillna(0)
    x["net_rapm"] = x.off + x.defense
    x["signed"] = x.workload * x.direction / 48
    x["impact_off"] = x.signed * x.off
    x["impact_def"] = x.signed * x.defense
    x["inc_impact"] = x.workload * x.net_rapm * (x.direction == 1) / 48
    x["price"] = x.lag_price * x.direction
    package = x.groupby(KEYS, as_index=False).agg(
        rapm_off=("impact_off", "sum"),
        rapm_def=("impact_def", "sum"),
        incoming_rapm=("inc_impact", "sum"),
        lag_cost=("price", "sum"),
        lag_missing=("price", lambda s: float(s.isna().any())),
        rated=("rated", "sum"),
        legs=("player_id", "size"),
        latest_rating=("latest", "max"),
    )
    package.loc[package.lag_missing == 1, "lag_cost"] = 0.0
    arrivals = x[x.direction == 1].merge(
        table("new_targets"), on=SIDE, validate="many_to_one"
    )
    arrivals["start_rate"] = arrivals.starts / arrivals.appearances.clip(lower=1)
    arrivals["play_rate"] = arrivals.appearances / arrivals.origin_n
    arrivals["claim"] = arrivals.kind.eq("claim")
    arrivals["trade"] = arrivals.kind.eq("trade")
    arrivals["actual_start"] = arrivals.started_n / arrivals.played_n.clip(lower=1)
    cols = [
        "workload",
        "start_rate",
        "play_rate",
        "net_rapm",
        "incoming",
        "offseason",
        "claim",
        "trade",
        "rolling_net",
    ]
    result = []
    for (arm, year), test in arrivals.groupby(["arm", "season"]):
        test = test.copy()
        train = arrivals[
            (arrivals.season < year)
            & (arrivals.arm == arm)
            & (arrivals.label_at < test.cutoff.min())
            & ~arrivals.released
        ]
        test["player_trained_at"] = train.label_at.max()
        for label, output, prior, cap in [
            ("actual_min", "expected_min", "workload", 42),
            ("actual_start", "p_start", "start_rate", 1),
        ]:
            t = train if label == "actual_min" else train[train.played_n > 0]
            test[output] = test[prior]
            if len(t):
                fit = make_pipeline(StandardScaler(), Ridge(alpha=len(t) / 4))
                fit.fit(t[cols], t[label] - t[prior])
                test[output] = (test[prior] + fit.predict(test[cols])).clip(0, cap)
        test.loc[test.released, ["expected_min", "p_start"]] = 0
        result.append(test)
    x = x.merge(
        pd.concat(result)[SIDE + ["arm", "expected_min"]],
        how="left",
        on=SIDE + ["arm"],
        validate="one_to_one",
    )
    x["workload"] = x.expected_min.fillna(x.workload)
    return x, package, pd.concat(result, ignore_index=True)


def context(pk):
    cal = table("calendar")
    rows = []
    for (stamp, arm), group in pk.groupby(["move_date", "arm"]):
        cutoff = group.cutoff.iloc[0]
        past = cal[(cal.game_date < stamp) & (cal.available_at < cutoff)]
        if arm == "strict":
            past = past[past.trusted]
        if past.empty:
            continue
        season = past[past.season == past.season.max()]
        if len(season) < 100:
            season = past[past.season >= past.season.max() - 1]
        strength, ctx = fit_strength(season)
        for t in group.itertuples():
            recent = (
                past[(past.team_id == t.team_id) | (past.opponent_id == t.team_id)]
                .sort_values("game_date")
                .tail(int(t.team_n))
            )
            if recent.empty:
                continue
            rows.append(
                dict(
                    move_date=stamp,
                    arm=arm,
                    team_id=t.team_id,
                    strength_gap=strength.get(t.team_id, 0.0) - t.rolling_net,
                    past_edge=schedule_effect(recent, t.team_id, strength, ctx).mean(),
                    strength_at=past.available_at.max(),
                )
            )
    return pd.DataFrame(rows)


@threadpool_limits.wrap(limits=1)
def build():
    pk, players = new_data()
    rating = table("snapshots")
    x, package, arrivals = demand(players, rating)
    pk = pk.merge(package, on=KEYS, validate="one_to_one").merge(
        context(pk), on=KEY + ["arm"], how="left"
    )
    pk[["strength_gap", "past_edge"]] = pk[["strength_gap", "past_edge"]].fillna(0)
    games = read("matchups")
    incumbent = table("incumbents_new")
    roster = {
        key: g.set_index("player_id") for key, g in incumbent.groupby(KEY + ["arm"])
    }
    moves = {key: g.set_index("player_id") for key, g in x.groupby(KEY + ["arm"])}
    projections = []
    allocations = []
    for (year, date, arm), batch in pk.groupby(["season", "snapshot", "arm"]):
        p = rating[
            (rating.snapshot == date) & (rating.season == year) & (rating.arm == arm)
        ].set_index("player_id")
        if p.empty:
            if year != 2015:
                raise ValueError((year, date, arm))
            continue
        g = history(games, year, date, pd.Timestamp(date, tz="UTC"), arm)
        p = p.reindex(
            p.index.union(
                x.loc[(x.snapshot == date) & (x.arm == arm), "player_id"]
            ).union(
                incumbent.loc[
                    (incumbent.move_date >= date)
                    & (
                        incumbent.move_date
                        < pd.Timestamp(date).to_period("M").end_time.date()
                        + pd.Timedelta(days=1)
                    )
                    & (incumbent.arm == arm),
                    "player_id",
                ]
            )
        )
        p = p.loc[~p.index.duplicated()]
        p[ROLES] = p[ROLES].fillna(0.1)
        p[["off", "defense"]] = p[["off", "defense"]].fillna(0)
        matrices = pairs(g, p)
        for row in batch.itertuples():
            key = (row.move_date, row.team_id, arm)
            m = moves[key].copy()
            m["from_team_id"] = m.origin
            m["to_team_id"] = np.where(m.direction == 1, row.team_id, -1)
            base = roster[key]
            # Keep the highest-minute active players in the combinatorial enumeration.
            inc = m[m.direction == 1].sort_values("workload", ascending=False)
            base = base.drop(inc.index, errors="ignore").nlargest(13, "total_min")
            m.loc[inc.index[7:], "workload"] = 0
            if (
                len(base.drop(m[m.direction == -1].index, errors="ignore"))
                + (inc.head(7).workload > 0).sum()
                < 6
            ):
                base = roster[key].drop(inc.index, errors="ignore")
            if (
                len(base.drop(m[m.direction == -1].index, errors="ignore"))
                + (inc.head(7).workload > 0).sum()
                < 6
            ):
                continue
            stats, mins, _ = simulate(row.team_id, row, base, m, p, matrices)
            projections.append(
                dict(move_date=row.move_date, team_id=row.team_id, arm=arm, **stats)
            )
            allocations.append(
                mins[mins.status == "arrival"].assign(
                    move_date=row.move_date, team_id=row.team_id, arm=arm
                )
            )
        print(year, date, arm, len(projections), flush=True)
    sim = pd.DataFrame(projections)
    pk = pk.merge(sim, on=KEY + ["arm"], how="left")
    pk["simulated"] = pk.rotation_off.notna()
    for c in ["rotation_off", "rotation_def", "syn_off", "syn_def"]:
        pk["new_" + c] = pk[c].fillna(0)
    a = arrivals.merge(
        pd.concat(allocations)[SIDE + ["arm", "after"]], on=SIDE + ["arm"], how="left"
    )
    a["allocated_min"] = a.after.fillna(a.expected_min)
    a["prior_fg"] = (a.old_fgm + 46) / (a.old_fga + 100)
    a["three_share"] = (a.old_three + 16) / (a.old_fga + 50)
    a["load_change"] = a.allocated_min - a.workload
    a["spacing_role"] = a.spacing_change * (a.three_share - 0.32)
    a["destination_pace"] = a.pace
    a["role_volume"] = a.allocated_min * (a.old_fga + 12) / (a.old_minutes + 36)
    a = transfer(a)
    a.loc[a.released, ["shooting_shift", "usage_shift"]] = 0
    pk = pk.merge(
        a.groupby(KEYS, as_index=False)[["shooting_shift", "usage_shift"]].sum(),
        on=KEYS,
        validate="one_to_one",
    )
    pk.to_parquet(CACHE / "additional.parquet", index=False)
    a.to_parquet(CACHE / "arrivals.parquet", index=False)


if __name__ == "__main__":
    build()
