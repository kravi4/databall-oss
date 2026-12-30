"""Input-specific adapters. Reject unmatched rows instead of silently changing the cohort."""

import pandas as pd
import numpy as np
from veteran.nbafeeds import benchmark as b
from .snapshot import require
from .score import align, Scores

TEAM = ["season", "move_date", "team_id"]
PLAYER = ["season", "rid"]
TRACK = "incumbent prior_prediction tracking defense actions spatial rapm joint local_only without_tracking without_defense without_actions without_spatial without_rapm".split()


def norm(d):
    for k in ["cutoff", "move_date", "label_at"]:
        if k in d:
            d[k] = pd.to_datetime(d[k], utc=True, format="mixed")
    return d


class League(Scores):
    def __init__(self, base, out, plan):
        super().__init__(out, plan)
        self.base = base
        self.read_files = set()
        self.by_source = {}

    def read(self, path, clock=True):
        file = self.base / path
        self.read_files.add(path)
        g = norm(
            pd.read_parquet(file)
            if path.endswith(".parquet")
            else pd.read_csv(file, low_memory=False)
        )
        if clock:
            self.clock(g, path)
        return g

    def csv(self, name):
        return self.read(
            ("veteran/" + name if "/" in name else "veteran/results/" + name) + ".csv"
        )

    def add(self, g, z, keys, cols, prefix):
        names = {k: prefix + "." + k for k in cols}
        return align(g, z.rename(columns=names), keys, list(names.values()))

    def attach(self):
        profiles = [self.read("var/reconcile/balldontlie.parquet", False)]
        profiles.append(self.read("var/opponent/profiles.parquet", False))
        root = self.base / "veteran/nbafeeds/baseline"
        from veteran.nbafeeds.baseline import verify

        verify(root)
        p, t, r = [
            pd.read_parquet(root / (k + ".parquet"))
            for k in ("player", "team", "rotation")
        ]
        past, old, fields = b.attach(p, t, r, profiles[0])
        person, team, fields2 = b.attach(p, t, r, profiles[1])
        split = [
            x
            for x in fields
            if x.startswith("balldontlie_defense_") and "overall" not in x
        ]
        require(len(split) == 10, "split fields")
        new = [f for f in fields2 if f.startswith("new_") and "conceded" not in f]
        adj = "adj_stop difficulty rim_stop three_stop rim_share three_share".split()
        designs = [
            (
                past,
                old,
                {"split_only": split, "pre_split": sorted(set(fields) - set(split))},
            ),
            (
                person,
                team,
                {
                    "court_raw": ["raw_stop", "rim_share", "three_share"],
                    "shooter_only": ["adj_stop", "rim_share", "three_share"],
                    "court_adjusted": adj,
                    "original_splits": [x.replace("new_", "old_") for x in new],
                    "resolved_raw": [x.replace("prevented", "conceded") for x in new],
                    "resolved_adjusted": new,
                    "combined": adj + new,
                },
            ),
        ]
        self.refitted = {}
        for players, teams, tests in designs:
            for data in [players, teams]:
                for key, g in data.groupby(["panel", "metric"]):
                    for col, features in tests.items():
                        fit = norm(b.adjust(g, features))
                        self.clock(fit, "refit." + col)
                        self.refitted.setdefault(key, {})[col] = fit

    def anchors(self):
        ref = self.read(self.plan["reference"])
        track = self.read("var/tracking/predictions.parquet")
        late = self.read("var/opponent/predictions.parquet")
        feeds = {
            p + "." + m: self.read(f"var/{p}/{m}/predictions.parquet")
            for p in ["nbafeeds", "reconcile"]
            for m in ["replay", "observed"]
        }
        providers = {
            name: self.csv("provider/results/" + name)
            for name in ("teams", "players", "values")
        }
        self.reference = {}
        self.cohorts = {}
        for row in ref.itertuples():
            key = (row.panel, row.metric)
            g = track[(track.panel == row.panel) & (track.metric == row.metric)].copy()
            keys = TEAM if row.metric == "net_rating" else TEAM + ["rid", "player_id"]
            g = g[
                keys
                + ["actual", "cutoff", "label_at", "arm", "snapshot", "trained_until"]
                + TRACK
            ]
            require(len(g) == row.cases and g.season.nunique() == row.seasons, str(key))
            for name, feed in feeds.items():
                subset = feed[(feed.panel == row.panel) & (feed.metric == row.metric)]
                for src, z in subset.groupby("source"):
                    col = (
                        "feed_" + src
                        if name == "reconcile.replay"
                        else name + "." + src
                    )
                    g = align(g, z.rename(columns={"forecast": col}), keys, [col])
                    self.support.append([*key, col, len(z), int(z.used.sum())])
            q = late[(late.panel == row.panel) & (late.metric == row.metric)]
            for name, z in self.refitted[key].items():
                col = (
                    name if name in ("pre_split", "split_only") else "opponent." + name
                )
                g = align(g, z.rename(columns={"forecast": col}), keys, [col])
                self.support.append([*key, col, len(z), int(z.used.sum())])
                if col != name:
                    joined = align(
                        g, q[q.variant == name], keys, ["forecast", "previous_best"]
                    )
                    np.testing.assert_allclose(joined[col], joined.forecast, atol=1e-7)
                    np.testing.assert_allclose(
                        joined[row.best_model], joined.previous_best, atol=1e-7
                    )
            np.testing.assert_allclose(
                np.sqrt(np.mean((g.actual - g[row.best_model]) ** 2)),
                row.base_rmse,
                atol=1e-7,
            )
            provider = (
                "teams"
                if row.metric == "net_rating"
                else "values"
                if row.metric in ("wins", "surplus_m")
                else "players"
            )
            z = providers[provider]
            z = z[(z.panel == row.panel) & (z.metric == row.metric)].copy()
            if provider == "values":
                z["rid"] = -z.leg - 1
                z["cutoff"] = pd.to_datetime(z.day, utc=True)
            require(
                (pd.to_datetime(z.trained_through, utc=True) < z.cutoff).all(),
                "provider training clock",
            )
            g = self.add(
                g,
                z,
                TEAM if provider == "teams" else PLAYER + ["player_id"],
                "incumbent injury market shots props combined".split()
                + (["trade_augmented"] if provider == "teams" else []),
                "sdhq",
            )
            self.reference[key] = row.best_model
            self.cohorts[key] = g
        require(len(self.cohorts) == 15, "reference count")

    def teams(self):
        paths = ["expanded_forecasts", "hierarchy_forecasts"] + [
            f.stem
            for f in sorted(
                (self.base / "veteran/results").glob("*_team_forecasts.csv")
            )
        ]
        frames = {k: self.csv(k) for k in paths}
        extra = {
            "statrapm": (
                "statrapm/results/team_forecasts",
                "surplus stat_rapm amplification suppression joint tracking joint_tracking",
            ),
            "court": (
                "court/results/predictions",
                "terms repriced surplus joint sim tracking hold single partners reference pairs history_only possessions locations estimated combined combined_without_tracking",
            ),
            "shot": (
                "shotvalue/results/team_forecasts",
                "draft franchise history previous_surplus quality chance_only finishing_only mix_only gravity direct proxy added_value context together",
            ),
            "shotleague": ("shotvalue/results/league_forecasts", ""),
            "dynamics": ("dynamics_team", "incumbent interaction ensemble"),
        }
        for k, (file, cols) in extra.items():
            frames[k] = self.csv(file)
        sim = self.csv("statrapm/results/simulation").rename(
            columns={"target": "actual"}
        )
        original = {
            k: self.csv(k)
            for k in [
                "predictions",
                "impact_predictions",
                "rotation_predictions",
                "integrated_predictions",
                "value_packages",
            ]
        }
        packs = self.csv("expanded_packages")
        packs.to_parquet(self.out / "expanded_packages.parquet", index=False)
        frames["expanded_forecasts"].to_parquet(
            self.out / "packages.parquet", index=False
        )
        original["value_packages"].to_parquet(
            self.out / "trade_packages.parquet", index=False
        )
        self.csv("expanded_legs").to_parquet(self.out / "legs.parquet", index=False)
        for panel in ["full", "strict_history", "strict_subset"]:
            key = (panel, "net_rating")
            g = self.cohorts[key]
            for k, z in frames.items():
                cols = (
                    extra[k][1].split()
                    if k in extra
                    else list(z.columns[z.columns.get_loc("rolling") :])
                )
                if k == "shotleague":
                    cols = [x for x in z if x.startswith(("lottery_model_", "league_"))]
                g = self.add(
                    g, z[z.panel == panel], TEAM, cols, k.replace("_team_forecasts", "")
                )
            q = frames["expanded_forecasts"].query("panel==@panel")
            label = "strict_target" if panel == "strict_subset" else "target"
            pack = packs[packs.decision == "included"].merge(
                g[TEAM], on=TEAM, validate="1:1"
            )
            align(
                g.merge(q.loc[q.mechanism != "trade", TEAM], on=TEAM, validate="1:1"),
                pack.rename(columns={label: "actual"}),
                TEAM,
                [],
            )
            g = g.merge(q[TEAM + ["mechanism"]], on=TEAM, validate="1:1")
            if panel != "strict_subset":
                g = self.add(
                    g,
                    sim[sim.arm == ("full" if panel == "full" else "strict")],
                    TEAM,
                    ["prior", "sim", "unchanged"],
                    "rotation",
                )
            self.cohorts[key] = g.drop(columns="mechanism")
            t = g[g.mechanism == "trade"].drop(columns="mechanism")
            for k, z in original.items():
                cols = (
                    list(z.columns[z.columns.get_loc("rolling") :])
                    if k != "value_packages"
                    else "rolling rapm schedule_rapm fixed_pairs schedule strength_only simulation transfer basketball coverage_control value".split()
                )
                cols = [c for c in cols if c != "fixture_diagnostic"]
                t = self.add(t, z[z.panel == panel], TEAM, cols, k)
            self.primary(
                t, "original_trade", panel, "expanded_forecasts.trade_trained", TEAM
            )
            for mech, z in g.groupby("mechanism"):
                if mech == "trade" or z.season.nunique() < 2:
                    continue
                self.primary(
                    z.drop(columns="mechanism"),
                    "segment_" + mech,
                    panel,
                    self.reference[key],
                    TEAM,
                )

    def primary(self, g, target, panel, ref, keys):
        models = list(g.columns[g.columns.get_loc("incumbent") :])
        self.panel(g, target, panel, ref, models, keys, scope="frozen_archive")

    def players(self):
        frames = {
            k: self.csv(f)
            for k, f in [
                ("stat", "statrapm/results/player_forecasts"),
                ("court", "court/results/individual_forecasts"),
                ("shot", "shotvalue/results/player_forecasts"),
                ("projection", "projection_players"),
                ("roster", "roster_players"),
            ]
        }
        ret = self.csv("returns_players")
        for key, g in self.cohorts.items():
            panel, metric = key
            if metric == "net_rating":
                continue
            if metric.startswith("actual_"):
                for name, z in frames.items():
                    cols = [k for k in z if k.endswith("_" + metric)]
                    if name == "projection" and metric in ("actual_min", "actual_pra"):
                        cols = [
                            k
                            for k in z
                            if k.endswith("_" + metric[7:])
                            and k.split("_")[0]
                            in "carry role fit aging workload nonlinear adjusted blend".split()
                        ]
                    if name == "roster":
                        cols = {
                            "actual_min": ["new_min"],
                            "actual_pra": ["new_pra"],
                            "actual_stop": ["rapm_proxy", "stop"],
                            "actual_stocks": ["stock_proxy", "stocks"],
                        }[metric]
                    if not cols:
                        continue
                    x = z[(z.arm == panel) & (z.season >= 2018)].rename(
                        columns={metric: "actual"}
                    )
                    g = self.add(g, x, PLAYER, cols, name)
            else:
                x = ret[(ret.arm == panel) & (ret.season >= 2018)].copy()
                x["rid"] = -x.leg - 1
                x = x[x.rid.isin(g.rid)]
                if metric == "wins":
                    x["actual"] = x.added
                    cols = ["carry_wins", "projected"]
                else:
                    x["actual"] = x.surplus / 1e6
                    cols = ["carry_surplus", "model_surplus"]
                    x[cols] = x[cols] / 1e6
                g = self.add(g, x, PLAYER, cols, "returns")
            self.cohorts[key] = g

    def run_main(self):
        self.attach()
        self.anchors()
        self.teams()
        self.players()
        for (panel, target), g in self.cohorts.items():
            keys = TEAM + ([] if target == "net_rating" else ["rid"])
            self.primary(g, target, panel, self.reference[(panel, target)], keys)
