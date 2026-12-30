"""Additional archived tasks, kept separate by unit, target, clock and horizon."""

from .panels import PLAYER, TEAM, norm
from .score import align
from .snapshot import require
import pandas as pd
import numpy as np


def transfer(a, file):
    old = a.csv("statrapm/results/transfer_forecasts")
    new = norm(pd.read_csv(file))
    ids = ["arm", "season", "rid", "effect", "metric"]
    require(not new.duplicated(ids).any(), "transfer duplicates")
    pd.testing.assert_frame_equal(
        old.sort_values(ids).reset_index(drop=True),
        new.sort_values(ids).reset_index(drop=True),
        check_exact=False,
        atol=1e-7,
        rtol=0,
    )
    roster = a.csv("roster_players")
    require(roster.rid.is_unique, "arrival id")
    joined = new.merge(
        roster[
            [
                "rid",
                "arm",
                "season",
                "cutoff",
                "label_at",
                "move_date",
                "team_id",
                "player_id",
                "mechanism",
            ]
        ],
        on=["rid", "arm", "season", "cutoff"],
        how="left",
        validate="m:1",
    )
    require(joined.label_at.notna().all(), "unmatched arrivals")
    a.clock(joined, "transfer.refit")
    peers = a.csv("shotvalue/results/peer_forecasts")
    refs = a.csv("statrapm/results/transfer")
    for (arm, effect, metric), z in joined.groupby(["arm", "effect", "metric"]):
        models = "prior adjusted roster with_effect with_effect_tracking".split()
        for row in refs.query(
            "arm==@arm and effect==@effect and metric==@metric"
        ).itertuples():
            for k, v in [(row.reference, row.base_rmse), (row.candidate, row.new_rmse)]:
                np.testing.assert_allclose(
                    np.sqrt(np.average((z[k] - z.actual) ** 2, weights=z.attempts)),
                    v,
                    atol=1e-7,
                )
        if effect == "amp":
            p = peers[
                (peers.arm == arm)
                & (peers.metric == ("three" if metric == "three_rate" else metric))
            ]
            cols = list(p.columns[p.columns.get_loc("baseline") :])
            z = a.add(z, p, PLAYER + ["attempts"], cols, "peer")
            models += ["peer." + x for x in cols]
        for weight, mode in [(None, "arrival"), ("attempts", "attempt")]:
            a.panel(
                z,
                f"{effect}_{metric}_{mode}",
                arm,
                "roster",
                models,
                PLAYER,
                weight,
                scope="refit_and_saved_peers",
            )
    eligible = roster[roster.season >= 2018].copy()
    for e in ["amp", "suppress"]:
        eligible[e] = eligible.rid.isin(joined[joined.effect == e].rid)
    eligible.groupby(["arm", "season", "mechanism"]).agg(
        arrivals=("rid", "size"), amp=("amp", "sum"), suppress=("suppress", "sum")
    ).to_csv(a.out / "exposure.csv")


def auxiliary(a):
    def test(g, name, arm, k, label, ref, models, loss="rmse"):
        x = g.copy()
        x["actual"] = x[label]
        cols = [ref] + models.split()
        ok = x.actual.notna()
        a.support.append([arm, name, "label_observed", len(x), int(ok.sum())])
        x = x.loc[ok]
        if x.season.nunique() < 2:
            a.blocked.append([name, arm, ref, "fewer than two evaluated seasons"])
            return
        a.panel(x, name, arm, ref, cols, k, loss=loss, scope="historical_secondary")

    tables = {
        k: a.csv(k).query("season>=2018")
        for k in [
            "decision_players",
            "integrated_players",
            "contract_pricing",
            "cba_player_links",
            "league_players",
            "league_odds",
            "projection_players",
            "returns_draft",
            "returns_traded_picks",
            "returns_horizons",
            "dynamics_league",
            "decision_offseason",
            "intel_replay",
        ]
    }
    for arm in ["full", "strict"]:
        d = {k: v[v.arm == arm].copy() for k, v in tables.items()}
        team = ["season", "team_id"]
        k = team + ["player_id"]
        g = a.csv("dynamics_conversion").query("season>=2018 and arm==@arm")
        test(
            g,
            "trade_wins",
            arm,
            team + ["trade_id"],
            "actual",
            "neutral",
            "learned hold trade",
        )
        g = d["decision_players"]
        require((g.trained_through < g.season).all(), "movement chronology")
        test(g, "movement", arm, k, "moved", "move_rate", "prior basic", "brier")
        g = d["integrated_players"]
        test(
            g,
            "availability",
            arm,
            TEAM + ["player_id"],
            "appeared",
            "p_any",
            "base_any",
            "brier",
        )
        test(
            g,
            "rotation_min",
            arm,
            TEAM + ["player_id"],
            "actual_min",
            "allocated_min",
            "workload rotation_prior expected_min",
        )
        g = d["contract_pricing"].query("not released")
        t = d["cba_player_links"]
        g = align(
            g.rename(columns={"actual_price": "actual"}),
            t[t.rid.isin(g.rid)].rename(columns={"actual_price": "actual"}),
            PLAYER,
            ["with_terms"],
        )
        test(
            g,
            "price_cap_share",
            arm,
            PLAYER,
            "actual",
            "with_terms",
            "price projected_price prior_price blend_price",
        )
        test(g, "net_contract", arm, PLAYER, "actual_net", "new_net", "old_net")
        g = d["league_players"].query("season<=2025").copy()
        require((g.last_label < g.season).all(), "development clock")
        test(g, "development", arm, k, "actual", "forecast", "production")
        for label, prob in [
            ("breakout", "up"),
            ("decline", "down"),
            ("absent", "exit_risk"),
        ]:
            g["no_change"] = 0.0
            test(g, "development_" + label, arm, k, label, prob, "no_change", "brier")
        g = d["league_odds"]
        g["uniform"] = 1 / 30
        test(
            g,
            "champion_team",
            arm,
            team,
            "champion",
            "title",
            "record_odds uniform",
            "brier",
        )
        for stat in ["pts", "reb", "ast"]:
            g = d["projection_players"]
            test(
                g,
                "actual_" + stat,
                arm,
                PLAYER,
                "actual_" + stat,
                "blend_" + stat,
                " ".join(
                    x + "_" + stat
                    for x in "fit carry role aging nonlinear adjusted workload".split()
                ),
            )
        for table in ["returns_draft", "returns_traded_picks"]:
            g = d[table].query("years==3")
            ix = ["season", "slot"]
            require(
                g.groupby(ix)[["volume", "round_mean", "value"]].nunique().max().max()
                <= 1,
                "multiple draft labels",
            )
            test(
                g.drop_duplicates(ix),
                table + "_minutes",
                arm,
                ix,
                "volume",
                "value",
                "round_mean",
            )
        for h, g in d["returns_horizons"].groupby("years"):
            for label, ref, model in [
                ("actual", "hold", "trade"),
                ("qualified", "hold_odds", "trade_odds"),
            ]:
                test(
                    g,
                    f"return_{label}_{h}",
                    arm,
                    team + ["trade_id"],
                    label,
                    ref,
                    model,
                )
        for h, g in d["decision_offseason"].groupby("horizon"):
            test(
                g,
                f"offseason_{h}",
                arm,
                team,
                "actual",
                "baseline",
                "hold_wins plan_wins",
            )
        for h, g in d["dynamics_league"].groupby("horizon"):
            test(
                g,
                f"franchise_wins_{h}",
                arm,
                team,
                "actual",
                "baseline" if h else "wins",
                "wins cal_wins hold_wins" if h else "cal_wins",
            )
            for label, cat in [("champion", "title"), ("qualified", "playoff")]:
                test(
                    g,
                    f"franchise_{cat}_{h}",
                    arm,
                    team,
                    label,
                    "anchor_" + cat,
                    "raw_" + cat + " cal_" + cat,
                    "brier",
                )
        g = d["intel_replay"]
        test(
            g,
            "trade_side",
            arm,
            team + ["trade_id"],
            "actual",
            "expanded",
            "carry deadline",
        )
        if arm == "strict":
            test(
                g,
                "trade_side_strict_outcomes",
                arm,
                team + ["trade_id"],
                "strict_actual",
                "expanded",
                "carry deadline",
            )
    sim = a.csv("statrapm/results/simulation")
    for arm, g in sim.groupby("arm"):
        for side in ["own", "opp"]:
            for variable in "efg three_rate assisted turnover ft_share ft_pct opportunities rating".split():
                test(
                    g,
                    side + "_" + variable,
                    arm,
                    TEAM,
                    side + "_actual_" + variable,
                    side + "_prior_" + variable,
                    side + "_unchanged_" + variable + " " + side + "_sim_" + variable,
                )
    for file, unit, label, ref, models in [
        ("route_predictions", "route", "hit", "destination", "uniform activity"),
        ("exchange_demand", "demand", "hit", "destination", "taste demand"),
        ("intel_choices", "deal_destination", "chosen", "expanded", "deadline news"),
    ]:
        g = a.read("veteran/results/" + file + ".parquet").query("season>=2018")
        for arm, x in g.groupby("arm"):
            if unit != "deal_destination":
                x = x[x.moved == 1]
                keys = ["season", "src", "player_id"]
                dst = "dst"
            else:
                keys = ["season", "leg"]
                dst = "team_id"
            require(not x.duplicated(keys + [dst]).any(), unit + " duplicates")
            sums = x.groupby(keys)[[label, ref] + models.split()].sum()
            np.testing.assert_allclose(sums, 1, atol=1e-6)
            test(x[x[label] == 1], unit, arm, keys, label, ref, models, "log")
