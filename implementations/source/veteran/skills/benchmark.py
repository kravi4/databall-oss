"""Use the same cases, chronology checks, paired losses and multiplicity control as validation."""

import numpy as np
import pandas as pd
from veteran.validation.score import Scores, holm
from veteran.validation.snapshot import require
from .profiles import NAMES

KEY = ["arm", "season", "snapshot", "player_id"]
TEAM = ["season", "arm", "move_date", "team_id"]


def team_signals(root, z):
    r = pd.read_parquet(root / "veteran/nbafeeds/baseline/rotation.parquet")
    r["move_date"] = pd.to_datetime(r.move_date, utc=True)
    r = r.merge(z[KEY + NAMES + ["latest"]], on=KEY, how="left", validate="m:1")
    require(not (r.latest >= r.snapshot).any(), "rotation leakage")
    weight = (r.after - r.before) / 48
    # At least half of absolute minute changes must have usable prior profiles.
    w = weight.abs()
    amt = w.groupby([r[k] for k in TEAM]).sum()
    x = r[TEAM].copy()
    for name in NAMES:
        x[name] = r[name] * weight
        x[name + "_volume"] = w.where(r[name].notna(), 0.0)
    out = x.groupby(TEAM).sum(min_count=1)
    for n in NAMES:
        out[n] = out[n].where((amt > 1e-8) & (out[n + "_volume"] >= 0.5 * amt))
    timing = r.groupby(TEAM).agg(snapshot=("snapshot", "max"), latest=("latest", "max"))
    return out[NAMES].join(timing).reset_index()


def fit(g, cols, ref, plan, weight=None, shuffle=False):
    out = g[ref].to_numpy(float).copy()
    used = np.zeros(len(g), bool)
    newest = pd.Series(pd.NaT, index=g.index, dtype="datetime64[ns, UTC]")
    valid = g[cols].notna().any(axis=1) & ~g["released"]
    for year, q in g.groupby("season"):
        train = g[(g.season < year) & (g.label_at < q.cutoff.min()) & valid]
        cut = q.index[valid.loc[q.index]]
        if len(train) < plan["min_train"] or not len(cut):
            continue
        sd = train[cols].std()
        active = sd.index[(sd > 1e-10) & (train[cols].count() >= plan["min_train"])]
        if not len(active):
            continue
        cut = cut[g.loc[cut, active].notna().any(axis=1)]
        if not len(cut):
            continue
        center = train[active].mean()

        def matrix(rows):
            return (
                ((rows[active] - center) / sd[active]).clip(-4, 4).fillna(0).to_numpy()
            )

        x = matrix(train)
        if shuffle:
            # Only development-season signals are shuffled, preserving year and label availability.
            rng = np.random.default_rng(plan["seed"] + int(year))
            for idx in train.groupby("season").indices.values():
                x[idx] = x[rng.permutation(idx)]
        w = (
            np.ones(len(train))
            if weight is None
            else train[weight].to_numpy(float) / train[weight].mean()
        )
        t = x.T * w
        beta = np.linalg.solve(
            t @ x + np.eye(len(active)) * plan["regularization"] * len(train),
            t @ (train.actual - train[ref]).to_numpy(),
        )
        out[cut] += matrix(g.loc[cut]) @ beta
        used[cut] = True
        newest.loc[cut] = train.label_at.max()
    require(not (newest >= g.cutoff).any(), "future label")
    return out, used, newest


def compare(a, g, target, panel, ref, keys, loss, weight):
    variants = {x: [x] for x in NAMES}
    variants["joint"] = NAMES
    variants.update({"without_" + x: [k for k in NAMES if k != x] for x in NAMES})
    variants["permuted"] = NAMES
    g = g.copy().reset_index(drop=True)
    # Keep the raw signals intact for joint, drop-one and permutation fits.
    features = g.copy()
    for name, cols in variants.items():
        pred, used, end = fit(features, cols, ref, a.plan, weight, name == "permuted")
        if loss == "binomial":
            pred[used] = pred[used].clip(0.001, 0.999)
        if target in ("actual_min", "actual_stocks", "actual_pra", "role_volume"):
            pred[used] = np.maximum(0, pred[used])
        require(
            np.array_equal(pred[~used], g.loc[~used, ref].to_numpy()),
            "fallback changed",
        )
        g[name] = pred
        g[name + "_used"] = used
        g[name + "_through"] = end
        a.support.append([panel, target, name, len(g), int(used.sum())])
        for year, h in g.groupby("season"):
            a.support_year.append(
                [
                    target,
                    panel,
                    name,
                    year,
                    len(h),
                    int(used[h.index].sum()),
                    end.loc[h.index].max(),
                    h.cutoff.min(),
                ]
            )
    a.panel(
        g, target, panel, ref, list(variants), keys, weight, loss, "historical_skills"
    )


def run(root, archive, out, plan, profiles):
    a = Scores(out, plan)
    a.support_year = []
    z = profiles[profiles.half == -1]
    require((z.latest < z.snapshot).all(), "profile date")
    team = team_signals(root, z)
    releases = (
        pd.read_csv(
            root / "veteran/results/roster_players.csv", usecols=["rid", "released"]
        )
        .set_index("rid")
        .released
    )
    old = pd.read_csv(archive / "leaders.csv")
    named = pd.read_csv(root / "veteran/value_research/spec/reference.csv")
    selected = set(named.metric) | {"original_trade", "role_shooting", "role_volume"}
    targets = old[
        old.target.isin(selected)
        | old.target.str.match("^(amp|suppress)_.*_(arrival|attempt)$")
    ]
    require(len(targets) == 46, "unexpected anchor count")
    for row in targets.itertuples():
        panel, target = row.panel, row.target
        frame = pd.read_parquet(archive / f"cases/{target}__{panel}.parquet")
        require(len(frame) == row.n and frame.actual.notna().all(), "label coverage")
        keys = (
            TEAM
            if target in ("net_rating", "original_trade")
            else ["season", "rid"]
            if "rid" in frame
            else TEAM + ["player_id"]
        )
        keep = list(
            dict.fromkeys(
                keys
                + [
                    "arm",
                    "move_date",
                    "team_id",
                    "season",
                    "actual",
                    "cutoff",
                    "label_at",
                    row.reference,
                    row.best_challenger,
                ]
                + [
                    k
                    for k in [
                        "snapshot",
                        "player_id",
                        "attempts",
                        "last_training_label",
                        "trained_until",
                        "latest_label",
                    ]
                    if k in frame
                ]
            )
        )
        g = frame[keep].copy()
        if target in ("net_rating", "original_trade"):
            g = g.drop(columns="snapshot", errors="ignore").merge(
                team, how="left", on=TEAM, validate="1:1"
            )
            g["released"] = False
        else:
            if "snapshot" not in g:
                g["snapshot"] = pd.to_datetime(
                    g.move_date.dt.strftime("%Y-%m-01"), utc=True
                )
            g = g.merge(z[KEY + NAMES + ["latest"]], on=KEY, how="left", validate="m:1")
            g["released"] = False
            if "rid" in g and g.rid.min() > 0:
                g["released"] = g.rid.map(releases)
                require(g.released.notna().all(), "missing release status")
        require(
            g.label_at.notna().all()
            and g.snapshot.notna().all()
            and (g.snapshot <= g.cutoff).all()
            and not (g.latest >= g.snapshot).any(),
            "eligibility " + target,
        )
        a.clock(g, target + "." + panel)
        weight = "attempts" if target.endswith("_attempt") else None
        loss = {"role_shooting": "binomial", "role_volume": "mae"}.get(target, "rmse")
        if loss == "rmse":
            for col, expected in [
                (row.reference, row.base),
                (row.best_challenger, row.score),
            ]:
                np.testing.assert_allclose(
                    np.sqrt(
                        np.average(
                            (g.actual - g[col]) ** 2,
                            weights=g[weight] if weight else None,
                        )
                    ),
                    expected,
                    atol=1e-7,
                )
        better = row.score < row.base - 1e-8
        compare(
            a,
            g,
            target,
            panel,
            row.best_challenger if better else row.reference,
            keys,
            loss,
            weight,
        )
        if better:
            compare(a, g, "prior_" + target, panel, row.reference, keys, loss, weight)
    pd.DataFrame(
        a.support_year,
        columns="target panel model season eligible used last_training_label earliest_cutoff".split(),
    ).to_csv(out / "accrual.csv", index=False)
    z = a.finish()
    main = z[
        z.apply(
            lambda r: r.panel == "strict" and plan["primary"].get(r.model) == r.target,
            axis=1,
        )
    ].copy()
    require(len(main) == 5, "missing primary")
    main["holm_five"] = holm(main.p_flip)
    main.to_csv(out / "primary.csv", index=False)
    group = ["target", "panel"]
    top = z.loc[z.groupby(group).score.idxmin()].rename(
        columns={"model": "best_challenger"}
    )
    top.to_csv(out / "leaders.csv", index=False)
    strict = z[z.panel != "full"].merge(
        z[z.panel == "full"], on=["target", "model"], suffixes=("_strict", "_full")
    )
    strict.to_csv(out / "strict.csv", index=False)
    joint = z[z.model == "joint"][group + ["score"]].rename(
        columns={"score": "joint_score"}
    )
    ablation = z[z.model.str.startswith("without_")].merge(joint, on=group)
    ablation["gain_from_inclusion"] = ablation.score - ablation.joint_score
    ablation.to_csv(out / "ablation.csv", index=False)
    return z
