"""Run after veteran.simulate. Reuse the frozen 12-season reference forecasts."""

import numpy as np
import pandas as pd
from .benchmark import ROOT, KEY, predict, metrics
from .compare import load_sample
from .simulate import VARIANTS, KEYS, ROTATION, SYNERGY
from .opportunity import inputs, forecast, player_scores, PLAYER
from .rotation import run
from .strength import schedule

RESULTS = ROOT / "results"
BASE = VARIANTS["fixed_pairs"]
AVAIL = ["availability_delta", "lost_minutes"]
OPP = ["projected_starts", "predicted_minutes", "opportunity_impact"]
STRENGTH = ["past_edge", "strength_gap"]
UPDATE = ["new_" + c for c in ROTATION + SYNERGY]
MODELS = {
    **VARIANTS,
    "availability": BASE + AVAIL,
    "opportunity": BASE + AVAIL + OPP,
    "schedule": BASE + STRENGTH,
    "season_control": BASE + ["raw_gap"],
    "strength_only": STRENGTH,
    "schedule_rapm": VARIANTS["rapm"] + STRENGTH,
    "updated_rotation": BASE + AVAIL + OPP + UPDATE,
    "integrated": BASE + AVAIL + OPP + UPDATE + STRENGTH,
    "fixture_diagnostic": BASE + AVAIL + OPP + UPDATE + STRENGTH + ["fixture_edge"],
}


def assemble(sample, players, sched):
    updated, minutes, _ = run(sample, players)
    allocations = minutes[minutes.status == "arrival"][PLAYER + ["after"]].rename(
        columns={"after": "allocated_min"}
    )
    players = players.merge(allocations, on=PLAYER, validate="one_to_one", how="left")
    players["availability_delta"] = (
        (players.availability_min - players.workload) * players.net_rapm / 48
    )
    players["opportunity_impact"] = (
        (players.expected_min - players.availability_min) * players.net_rapm / 48
    )
    players["lost_minutes"] = players.workload * (1 - players.p_any)
    grouped = players.groupby(KEYS, as_index=False).agg(
        availability_delta=("availability_delta", "sum"),
        lost_minutes=("lost_minutes", "sum"),
        opportunity_impact=("opportunity_impact", "sum"),
        predicted_minutes=("expected_min", "sum"),
        projected_starts=("expected_starts", "sum"),
    )
    old = pd.read_csv(RESULTS / "rotation_features.csv", parse_dates=["move_date"])
    data = sample
    for frame in (
        old,
        grouped,
        sched,
        updated.rename(
            columns={c: "new_" + c for c in updated.columns if c not in KEYS}
        ),
    ):
        data = data.merge(frame, on=KEYS, how="left", validate="one_to_one")
    if (
        len(data) != 460
        or not (data.schedule_at < data.cutoff).all()
        or not np.isfinite(data[MODELS["fixture_diagnostic"]]).all().all()
        or players.allocated_min.isna().any()
    ):
        raise ValueError("Invalid feature merge")
    return data, players, minutes


def paired_changes(pred):
    panels = {
        key: frame.set_index(KEY).sort_index() for key, frame in pred.groupby("panel")
    }
    full = panels["full"]
    strict = panels["strict_history"]
    pd.testing.assert_series_equal(full.actual, strict.actual)
    sizes = full.groupby("season").size().to_numpy()
    n = len(sizes)
    draws = np.random.default_rng(42).multinomial(n, np.ones(n) / n, size=10000)

    def error(x):
        s = ((x - full.actual) ** 2).groupby(full.season).sum().to_numpy()
        return np.sqrt(s.sum() / sizes.sum()), np.sqrt((draws @ s) / (draws @ sizes))

    rows = []

    def add(label, x, y):
        a, aa = error(x)
        b, bb = error(y)
        rows.append([label, a - b, *np.quantile(aa - bb, [0.025, 0.975])])

    for name, p in [("full", full), ("strict_history", strict)]:
        for model in [
            "availability",
            "opportunity",
            "schedule",
            "schedule_rapm",
            "updated_rotation",
            "integrated",
        ]:
            for base in ["rapm", "fixed_pairs"]:
                add(f"{name}_{model}_minus_{base}", p[model], p[base])
        for base in ("season_control", "strength_only", "schedule_rapm", "integrated"):
            add(f"{name}_schedule_minus_{base}", p.schedule, p[base])
        add(f"{name}_integrated_minus_joint", p.integrated, p.joint)
        add(
            f"{name}_fixture_diagnostic_minus_integrated",
            p.fixture_diagnostic,
            p.integrated,
        )
    add(
        "schedule_rapm_full_minus_strict_history",
        full.schedule_rapm,
        strict.schedule_rapm,
    )
    add("schedule_full_minus_strict_history", full.schedule, strict.schedule)
    add("integrated_full_minus_strict_history", full.integrated, strict.integrated)
    return pd.DataFrame(rows, columns=["comparison", "delta_rmse", "p025", "p975"])


def main():
    sample = load_sample()
    x, cal = inputs(sample)
    sched = schedule(sample, cal)
    data, players, minutes = assemble(sample, forecast(x), sched)
    pred = predict(data, MODELS)
    report = metrics(pred, MODELS)
    deltas = paired_changes(pred)
    scores = player_scores(players)
    prior = pd.read_csv(RESULTS / "rotation_predictions.csv", parse_dates=["move_date"])
    check = KEY + ["panel", "season", "actual", "rapm", "fixed_pairs", "joint"]
    pd.testing.assert_frame_equal(
        prior[check], pred[check], atol=1e-7, check_dtype=False
    )
    for name, frame in [
        (
            "features",
            data[
                KEYS
                + [
                    "cutoff",
                    "schedule_at",
                    "history_games",
                    "raw_gap",
                    *MODELS["integrated"],
                ]
            ],
        ),
        ("calendar_diagnostic", sched),
        ("players", players),
        ("minutes", minutes),
        ("player_metrics", scores),
        ("predictions", pred),
        ("metrics", report),
        ("differences", deltas),
    ]:
        frame.to_csv(
            RESULTS / f"integrated_{name}.csv", index=False, float_format="%.8f"
        )
    print(scores.to_string(index=False))
    print(
        report.loc[report.season == "overall"].pivot(
            index="model", columns="panel", values="rmse"
        )
    )
    print(deltas.to_string(index=False))


if __name__ == "__main__":
    main()
