"""Eligibility-constrained stochastic shift paths. Conditional on modeled rosters."""

import numpy as np
import pandas as pd
from .base import KEY, parent, TEAM, read, save, csv
from veteran.skills_v8.rotation import lineups


def allocate(m, ok, curv):
    assert ok.sum(1).min() >= 5
    lo = np.full((len(m), 1), -100.0)
    hi = -lo
    for _ in range(64):
        mid = (lo + hi) / 2
        x = np.where(ok, (m - mid / curv).clip(0, 48), 0)
        over = x.sum(1, keepdims=True) > 240
        lo = np.where(over, mid, lo)
        hi = np.where(over, hi, mid)
    assert np.max(abs(x.sum(1) - 240)) < 1e-5
    return x


def run():
    rng = np.random.default_rng(11409)
    g = parent("rotations").merge(
        read("profiles")[KEY + ["depth12", "fatigue12", "role12"]],
        on=KEY,
        how="left",
        validate="m:1",
    )
    g["raw11"] = g.model
    g["model"] = np.where(g.new == 1, g.direct, g.partial)
    g["adapted"] = (
        g.model + (0.25 * g.depth12 + 0.5 * g.fatigue12).fillna(0).clip(-2, 2)
    ).clip(0, 48)
    paths = []
    summ = []
    cases = []
    for key, h in g.groupby(TEAM):
        arm, y, team, day = key
        N = 512
        t = g[(g.arm == arm) & (g.season < y) & (g.label_at < h.cutoff.min())]
        pools = (240 - t.groupby(TEAM).actual.sum()).clip(0, 96)
        reserve = rng.choice(pools if len(pools) else [0], N)
        n = len(h)
        noise = rng.normal(size=(N, n))
        u = rng.random((N, n))
        p = h.active11.fillna(0.78).clip(0.35, 0.995).values
        eligible = h.after.gt(0).values
        arr = h.new.eq(1).values

        def world(mask, base):
            active = (u < p) & mask
            missing = active.sum(1) < 3
            if missing.any():
                assert mask.sum() >= 3
                active[missing] = mask
            target = np.c_[
                (base / np.maximum(p, 0.4) + noise * 4).clip(0, 48),
                reserve / 2,
                reserve / 2,
            ]
            return allocate(
                target,
                np.c_[active, np.ones((N, 2), bool)],
                np.r_[1 / (h.stable11.fillna(6).values.clip(3, 12) ** 2), 0.01, 0.01],
            ), missing.sum()

        a, miss = world(eligible, h.adapted.values)
        b, _ = world(h.before.gt(0).values, h.before.values)
        delta = (a - b).mean(0)
        assert abs(delta.sum()) < 1e-5
        players = np.r_[h.player_id.values, -1, -2]
        for j in range(2):
            # two representative paired shift paths, randomized ordering
            perm = rng.permutation(n + 2)
            for name, minutes in [("arrival", a[j]), ("prior", b[j])]:
                clock = 0
                recovered = np.zeros(n + 2)
                for idx, d in lineups(minutes[perm]):
                    paths.append([*key, j, name, clock, d, *players[perm[idx]]])
                    recovered[perm[idx]] += d
                    clock += d
                assert np.max(abs(recovered - minutes)) < 1e-5
        summ.append(
            [
                *key,
                miss,
                a[:, -2:].sum(1).mean(),
                delta[:-2][arr].sum(),
                delta[:-2][~arr].sum(),
                delta[-2:].sum(),
                a.sum(1).mean(),
            ]
        )
        cases.append(
            h[
                [
                    "arm",
                    "season",
                    "team_id",
                    "player_id",
                    "new",
                    "actual",
                    "model",
                    "raw11",
                    "adapted",
                    "route",
                    "balanced",
                    "move_date",
                ]
            ].assign(
                sim=a[:, :-2].mean(0),
                displacement=delta[:-2],
                mcse=a[:, :-2].std(0) / np.sqrt(N),
            )
        )
    save(
        pd.DataFrame(
            paths, columns=TEAM + "draw scenario start duration a b c d e".split()
        ),
        "paths",
    )
    save(
        pd.DataFrame(
            summ,
            columns=TEAM + "fallback reserve incoming others unknown total".split(),
        ),
        "displacement",
    )
    f = pd.concat(cases)
    save(f, "simulated")
    rows = []
    for (arm, y, new), z in f.groupby(["arm", "season", "new"]):
        for k in ["model", "raw11", "adapted", "route", "balanced", "sim"]:
            e = z[k] - z.actual
            rows.append(
                [
                    arm,
                    y,
                    new,
                    k,
                    len(z),
                    e.mean(),
                    e.abs().mean(),
                    np.sqrt((e**2).mean()),
                    z.mcse.mean(),
                ]
            )
    csv(
        pd.DataFrame(rows, columns="arm season new model n bias mae rmse mcse".split()),
        "rotation_scores",
    )


if __name__ == "__main__":
    run()
