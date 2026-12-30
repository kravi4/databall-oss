from .base import cases
from .base import B, OUT, PLAN, TEAM, ROOT, require
from .bench import score, refs
from .base import L as LINE
from veteran.validation.score import Scores
import pandas as pd


def post_move(f, panel, target):
    # Active arrivals in their first 25-game package window. Count each case once.
    players = panel[~panel.released][TEAM + ["player_id", "label_at", "kind"]].copy()
    rows = f.copy()
    if target == "unseen":
        rows = rows.rename(columns={"team": "team_id"}).melt(
            id_vars=["season", "game_id", "case_id", "team_id", "arm", "cutoff"],
            value_vars=LINE[:5],
            value_name="player_id",
        )
    if target == "opponent":
        rows = rows.rename(columns={"team": "team_id"})
    keys = ["season", "arm", "team_id"]
    if target != "opponent":
        keys += ["player_id"]
    joined = rows[["case_id", "cutoff", *keys]].merge(players, on=keys)
    hit = joined[(joined.cutoff > joined.move_date) & (joined.cutoff < joined.label_at)]
    return {"arrival_window": f.index.isin(hit.case_id)}


def run():
    loc = OUT / "subgroups_final"
    loc.mkdir(exist_ok=True)
    a = Scores(loc, PLAN)
    p = pd.read_csv(ROOT / "veteran/results/projection_players.csv")
    for k in ["move_date", "label_at"]:
        p[k] = pd.to_datetime(p[k], utc=True, format="mixed")
    packages = p.groupby(TEAM).mechanism.first().reset_index()
    arrival = p[~p.released][TEAM + ["player_id"]].drop_duplicates()
    comp = pd.read_csv(B / "comparisons.csv")
    for path in sorted((B / "cases").glob("*.parquet")):
        target, panel = path.stem.split("__")
        if target not in [
            "net_rating",
            "actual_min",
            "actual_pra",
            "actual_stocks",
            "actual_stop",
            "rotation",
            "unseen",
            "opponent",
            "removal",
            "expansion",
            "surplus_m",
            "wins",
        ]:
            continue
        g = cases(path.stem)
        v = comp.query("target==@target and panel==@panel")
        r = refs(v)
        w = None if v.weight.iloc[0] == "case" else v.weight.iloc[0]
        if target in ["unseen", "opponent", "removal", "expansion"]:
            masks = post_move(g, p, target)
        elif target in ["wins", "surplus_m"]:
            from veteran.skills_v6.legs import attach_legs

            q = attach_legs(g)
            masks = {k: q.phase.eq(k) for k in q.phase.unique()}
            masks["limited_history"] = q.exposure.fillna(0).lt(1500)
        elif target in ["net_rating", "rotation"]:
            q = g[TEAM].merge(packages, on=TEAM, how="left", validate="m:1")
            masks = {k: q.mechanism.eq(k) for k in q.mechanism.dropna().unique()}
            if target == "rotation":
                hit = (
                    g[TEAM + ["player_id"]]
                    .merge(arrival, how="left", indicator=True, validate="m:1")
                    ._merge.eq("both")
                )
                masks.update(arrivals=hit, returning=~hit & g.before.gt(0))
        else:
            q = g[TEAM + ["player_id", "rid"]].merge(
                p, on=TEAM + ["player_id", "rid"], how="left", validate="1:1"
            )
            active = q.released.eq(False)
            if target == "actual_pra":
                require(active.sum() == 1675, "incoming")
            masks = {
                "arrivals": active,
                "offseason": active & q.offseason.eq(1),
                "injury": active & q.injury_games.gt(0),
                "low_minutes": active & q.prior_min.lt(10),
                "coach_unknown": active & q.coach_unknown.eq(1),
                "large_projected_role_gain": active & (q.role_min - q.prior_min >= 5),
                "large_projected_role_loss": active & (q.role_min - q.prior_min <= -5),
                "limited_history": active & g.exposure.fillna(0).lt(1500),
            }
            masks.update(
                high_salary=active & q.prior_price.ge(0.1),
                low_salary=active & q.prior_price.lt(0.1),
                large_change=active & g.distance8.ge(3),
                small_change=active & g.distance8.lt(3),
                high_minutes=active & q.prior_min.ge(25),
                released=q.released.eq(True),
            )
            for age in [30, 32, 35]:
                masks["age" + str(age)] = active & q.age_years.ge(age)
            for k in ["trade", "signing", "claim"]:
                masks[k] = active & q.kind.eq(k)
                masks["inseason_" + k] = active & q.mechanism.eq(k)
        for k, mask in masks.items():
            z = g[mask]
            if z.season.nunique() >= 2:
                score(
                    a, z, target + "__" + str(k), panel, r, w, "rmse", False, ["joint"]
                )
        print(path.stem, flush=True)
    z = a.finish()
    z.to_csv(B / "cohorts.csv", index=False)


if __name__ == "__main__":
    run()
