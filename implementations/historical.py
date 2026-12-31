# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "pandas==2.2.3", "scipy==1.17.0", "threadpoolctl==3.6.0", "pyarrow==20.0.0", "duckdb==1.4.3", "scikit-learn==1.8.0"]
# ///
"""Replay the historical teammate pipeline from constant-lineup controls and actions."""

from pathlib import Path
import argparse, json
import relationships as rel
from courts import require, sha, ROOT, L
import duckdb
import pandas as pd
import numpy as np


def fixture(d):
    d.mkdir()
    rng = np.random.default_rng(617)
    games = []
    events = []
    controls = []
    roles = []
    for y in range(2015, 2027):
        for t in [1, 2]:
            for i in range(6):
                roles.append(
                    [y, t, t * 10 + i, "GGFFCG"[i], f"staff{t}", y * 10000 + 100]
                )
        for g in range(14):
            gid = y * 100 + g
            score = [0, 0]
            for c in range(120):
                side = c % 2

                def five(t):
                    return [t * 10 + i for i in (1, 2, 3, 4, 5 * ((c // 6 + t) % 2))]

                a = five(side + 1)
                b = five(2 - side)
                who = int(rng.choice(a))
                label = str(
                    rng.choice(
                        [
                            "Jump Shot",
                            "Cutting Dunk",
                            "Layup",
                            "Alley-Oop Dunk",
                            "Turnover",
                        ]
                    )
                )
                value = 0 if label == "Turnover" else (3 if label == "Jump Shot" else 2)
                pts = int(value * (rng.random() < 0.5))
                score[side] += pts
                clock = 720 - 24 * (c % 30)
                controls.append(
                    [
                        gid,
                        c,
                        c // 30 + 1,
                        side + 1,
                        clock,
                        clock - 24,
                        pts,
                        int(value > 0),
                        1,
                        *a,
                        *b,
                    ]
                )
                events.append(
                    [
                        gid,
                        c,
                        c,
                        who,
                        ("Made Shot" if pts else "Missed Shot") if value else label,
                        pts,
                        value,
                        25 if value == 3 else 2,
                        0,
                        250 if value == 3 else 20,
                        clock - 23,
                        label,
                        "Basket (Guard 1 AST)" if pts else label,
                    ]
                )
            games.append(
                [y, gid, y * 10000 + 101 + g, 1, 2, *score, "regular_season", "strict"]
            )
    for n, r, h in [
        (
            "games",
            games,
            "season game_id day home_team_id away_team_id home_pts away_pts competition tier_a",
        ),
        ("roles", roles, "season team pid rolecode coach known_day"),
        (
            "controls",
            controls,
            "game_id control period_no team_id b e control_points attempts verified "
            + " ".join(L),
        ),
        (
            "actions",
            events,
            "game_id control action_id person_id action_type pts shot_value shot_distance x y sec sub_type description",
        ),
    ]:
        pd.DataFrame(r, columns=h.split()).to_csv(d / (n + ".csv"), index=False)


def archive(key):
    path = "source/basketball_intelligence/" + key
    sums = {
        r.split("  ", 1)[1]: r[:64]
        for r in (ROOT / "SHA256SUMS").read_text().splitlines()
    }
    require(sha(ROOT / path) == sums[path], key)
    return (ROOT / path).read_text()


def build(parent, out):
    db = duckdb.connect(config={"threads": 1})
    q = db.execute
    hashes = {}
    for n, key in [
        ("games", "game_id"),
        ("roles", "season team pid"),
        ("controls", "game_id control"),
        ("actions", "game_id action_id"),
    ]:
        p = parent / (n + ".csv")
        hashes[n] = sha(p)
        df = pd.read_csv(
            p,
            keep_default_na=False,
            na_values={k: [""] for k in ("x", "y", "shot_distance")},
        )
        require(
            len(df) > 0 and not df.duplicated(key.split()).any(),
            n + " duplicate or empty",
        )
        for col in df:
            if col in (
                "competition",
                "tier_a",
                "rolecode",
                "coach",
                "description",
                "sub_type",
                "action_type",
            ):
                require(df[col].astype(str).str.strip().ne("").all(), col)
                df[col] = df[col].astype(str)
            elif col in ("x", "y", "shot_distance"):
                require(np.isfinite(df[col].dropna()).all(), col)
            else:
                require(
                    np.isfinite(df[col]).all()
                    and (
                        col in ("sec", "b", "e")
                        or pd.api.types.is_integer_dtype(df[col])
                    ),
                    col,
                )
        db.register("frame", df)
        q(f"create table raw_{n} as from frame")
        db.unregister("frame")

    def reject(sql, msg):
        require(q(sql + " limit 1").fetchone() is None, msg)

    require(
        q("select list(distinct season order by season) from raw_games").fetchone()[0]
        == list(range(2015, 2027)),
        "seasons",
    )
    reject(
        "from raw_games where home_team_id=away_team_id or tier_a not in ('strict','sensitivity','hold')",
        "games",
    )
    reject(
        "select season,team from raw_roles group by season,team having count(distinct coach)>1",
        "coach conflict",
    )
    reject("from raw_controls anti join raw_games using(game_id)", "orphan control")
    reject(
        "from raw_actions anti join raw_controls using(game_id,control)",
        "orphan action",
    )
    q("""create table pos as from raw_roles;
 create table controls as select *,[slot0,slot1,slot2,slot3,slot4] canonical_offense,[slot5,slot6,slot7,slot8,slot9] canonical_defense,
 if(team_id=home_team_id,away_team_id,home_team_id) defense_team_id
 from raw_controls join raw_games using(game_id);
 create view ledger as select *,true legal,1-verified after_gap,0 linked_admin,0 side_only,0 suspect from controls;
 create table links as select a.*,c.* exclude(game_id,control),false special from raw_actions a join controls c using(game_id,control);
 create view revised as select *,period_no period from links;
 create view events as from revised;
 create view lineups as select *,true ten_ok,true actor_ok,true order_ok,false tied_sub,
 if(team_id=home_team_id,canonical_offense,canonical_defense) home5,
 if(team_id=home_team_id,canonical_defense,canonical_offense) away5 from links""")
    reject(
        """from controls where team_id not in (home_team_id,away_team_id) or verified not in (0,1)
 or list_unique(list_concat(canonical_offense,canonical_defense))<>10 or period_no<1 or b>if(period_no<=4,720,300) or e<0 or e>b""",
        "lineup or clock",
    )
    reject(
        """from controls qualify b>lag(e) over(partition by game_id,period_no order by control)""",
        "overlapping controls",
    )
    reject(
        """from (select season,day,team_id team,unnest(canonical_offense) pid from controls union all
 select season,day,defense_team_id,unnest(canonical_defense) from controls) left join pos using(season,team,pid)
 where known_day is null or known_day>=day""",
        "missing or future role",
    )
    reject(
        """from links where not list_contains(canonical_offense,person_id) or sec not between e and b or
 case action_type when 'Made Shot' then shot_value not in (2,3) or pts<>shot_value when 'Missed Shot' then pts<>0 or shot_value not in (2,3)
 when 'Free Throw' then pts not in (0,1) when 'Turnover' then pts<>0 else true end""",
        "actor, event or value",
    )
    reject(
        """from controls left join (select game_id,control,sum(pts) p,countif(action_type like '% Shot') s from links group by all) using(game_id,control)
 where coalesce(p,0)<>control_points or coalesce(s,0)<>attempts""",
        "action totals",
    )
    reject(
        """select game_id from raw_games left join raw_controls using(game_id) group by game_id
 having count(distinct team_id)<>2 or sum(if(team_id=home_team_id,control_points,0))<>min(home_pts) or sum(if(team_id=away_team_id,control_points,0))<>min(away_pts)""",
        "final score",
    )
    sample = archive("bi17/sample.sql") + archive("bi17/contrast.sql")
    for year in range(2015, 2027):
        q(sample.replace("YEARVAL", str(year)))
        for name, target in [("paired", "pairs"), ("sample", "coverage")]:
            q(
                (
                    f"create table {target} as "
                    if year == 2015
                    else f"insert into {target} "
                )
                + f"from {name}"
            )
    require(
        q("select count(*) from coverage where keep").fetchone()
        == q(
            "select count(*) from controls where tier_a!='hold' and verified=1"
        ).fetchone(),
        "lost controls",
    )
    q("create table keys0 as select game_id,control from coverage where keep")
    shots = archive("bi18/shots.py").replace("end family,", "end as family,")
    q("create table ev as" + shots.split("create table ev as")[1].split('"""')[0])
    flags = (
        archive("bi20/extract.py")
        .split("a.period,a.b,a.e,")[1]
        .split(" from '{parentdir}")[0]
    )
    q(
        """create table attempts as select s.*,l.team_id,"""
        + flags
        + """ from ev s join links l using(game_id,action_id) where shot;
 create table matches as select c.season,c.game_id,c.control,c.team,c.comp,c.tier,p.pid i,r.j, list_contains(c.five,p.pid) exposed,
 len(list_filter(c.codes,lambda x:x=p.rolecode)) k from coverage c,unnest(c.five) r(j),pos p
 where c.keep and p.team=c.team and p.season=c.season and p.pid<>r.j;
 """
    )
    for m in rel.METRICS:
        q(
            ("create table contrasts as " if m == "cut" else "insert into contrasts ")
            + f"""
  with bygame as (select season,team,comp,tier,i,j,k,game_id,countif(exposed) n1,countif(not exposed) n0,
  sum(if(exposed,coalesce(v,0),0)) a,sum(if(not exposed,coalesce(v,0),0)) b,least(n1,n0) w
  from matches left join (select game_id,control,j,sum({m}) v from attempts group by all) using(game_id,control,j)
  where k>=1 group by all having w>0),
  g as (select season,team,comp,tier,i,j,game_id,sum(w) w,sum(w*(a/n1-b/n0)) d,sum(n1) t1,sum(n0) t0 from bygame group by all)
  select season,team,comp,tier,i,j,'{m}' metric,100*sum(d)/sum(w) deltaf,sum(w) mf from g group by all
  having count(*)>=10 and least(sum(t1),sum(t0))>=200 and sum(w)^2>=8*sum(w*w)"""
        )
    q("""create table investigations as select row_number() over(order by c.season,c.team,comp,tier,i,j,metric) id,c.*,a.coach,a.rolecode ir,b.rolecode jr
 from contrasts c join pos a on (a.season,a.team,a.pid)=(c.season,c.team,i) join pos b on (b.season,b.team,b.pid)=(c.season,c.team,j)""")
    for n in ["pairs", "attempts", "investigations"]:
        fields = (
            "season,game_id,action_id,j,team_id,v,z,cell,late,family,hit,comp,tier"
            if n == "attempts"
            else "*"
        )
        q(f"select {fields} from {n} order by all").df().to_csv(
            out / (n + ".csv"), index=False
        )
    q(
        "select season,tier_a,count(*) controls,countif(verified=1 and tier_a!='hold') retained from controls group by all order by all"
    ).df().to_csv(out / "flow.csv", index=False)
    require(
        q("select count(*) from attempts").fetchone()
        == q(
            "select sum(attempts) from controls where verified=1 and tier_a!='hold'"
        ).fetchone(),
        "lost shots",
    )
    db.close()
    return hashes


def run(out, inputs):
    require(
        __debug__ and not out.exists() and ROOT.parent not in out.parents,
        "fresh external directory",
    )
    out.mkdir(mode=0o700)
    if not inputs:
        fixture(out / "inputs")
    hashes = build(inputs or out / "inputs", out)
    rel.run(out / "results", out)
    keys = ["season", "team", "comp", "tier", "i", "j"]
    rates = pd.read_csv(out / "results/rates.csv").query("matched_ok")
    contrasts = pd.read_csv(out / "investigations.csv")
    joined = contrasts.merge(rates, on=keys, how="left", validate="m:1")
    require(
        len(joined) == len(rates) * len(rel.METRICS)
        and (joined.mass == joined.mf).all(),
        "exposure mismatch",
    )
    (out / "history.json").write_text(
        json.dumps(
            dict(inputs=hashes, synthetic=inputs is None, runner=sha(Path(__file__))),
            indent=2,
        )
    )


def self_test():
    from tempfile import TemporaryDirectory

    with TemporaryDirectory() as d:
        d = Path(d)
        parent = d / "inputs"
        fixture(parent)
        for table, col, value, reason in [
            ("roles", "known_day", 20150101, "future role"),
            ("actions", "person_id", 999, "actor"),
            ("controls", "slot1", 11, "lineup"),
            ("games", "home_pts", 999, "final score"),
            ("actions", "action_id", 1, "duplicate"),
            ("controls", "control_points", 9, "action totals"),
        ]:
            file = parent / (table + ".csv")
            data = pd.read_csv(file)
            original = file.read_bytes()
            data.loc[0, col] = value
            data.to_csv(file, index=False)
            try:
                build(parent, d)
            except ValueError as e:
                require(reason in str(e), str(e))
            else:
                raise AssertionError(reason)
            file.write_bytes(original)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--inputs", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--self-test", action="store_true")
    args = p.parse_args()
    if args.self_test:
        self_test()
    elif args.out:
        run(args.out.resolve(), args.inputs)
    else:
        p.error("supply --out or --self-test")
