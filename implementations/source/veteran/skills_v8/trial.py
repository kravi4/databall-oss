import numpy as np
import pandas as pd
from veteran.skills_v6.trials import nuisance, pseudo, X
from .base import ARMS, V6, read, KEY, B, save, M


def run():
    d = pd.read_parquet(V6.parent / "eligibility.parquet")
    features = read("player")[KEY + M + ["latest8", "absence", "load"]]
    d = d.merge(features, on=KEY, how="left", validate="m:1")
    extra = M + ["absence", "load"]
    d.loc[~(d.latest8 < d.cutoff), extra] = np.nan
    d["missing"] = d.quality.isna() * 1.0
    d[extra] = d[extra].fillna(0)
    d["change"] = d.post25 - d.pra
    d["prechange"] = d.pra - d.lead
    outcomes = [
        "lead",
        "post5",
        "post10",
        "post15",
        "post25",
        "postmin",
        "appearance",
        "change",
        "prechange",
    ]
    summaries = []
    rows = []
    balance = []
    for arm in ARMS:
        f = d[d.arm == arm]
        for model, cols in [("original", X), ("ability", X + extra + ["missing"])]:
            blocks = []
            for y in range(2018, 2027):
                h = f[f.season == y].copy()
                t = f[(f.season < y) & (f.label_at < h.cutoff.min())]
                if t.move.sum() < 20:
                    continue
                prop, u, v = nuisance(t, h, cols, outcomes)
                h["trained"] = t.label_at.max()
                h["prop"] = prop
                h["model"] = model
                for j, k in enumerate(outcomes):
                    h["dr_" + k] = pseudo(
                        h[k], h.move, prop.clip(0.02, 0.98), u[:, j], v[:, j]
                    )
                blocks.append(h)
            a = pd.concat(blocks)
            assert (a.trained < a.cutoff).all()
            rows.append(a)
            for threshold in [0, 0.05, 0.1]:
                s = a[a.prop.between(threshold, 1 - threshold)]
                e = s.prop.clip(0.02, 0.98)
                w = np.where(s.move == 1, 1 / e, 1 / (1 - e))
                for col in cols:
                    r = s.move == 1
                    gap = np.average(s.loc[r, col], weights=w[r]) - np.average(
                        s.loc[~r, col], weights=w[~r]
                    )
                    balance.append(
                        [arm, model, threshold, col, gap / max(0.0001, s[col].std())]
                    )
                for k in outcomes:
                    annual = (
                        s.groupby("season")["dr_" + k].agg(["sum", "size"]).to_numpy()
                    )
                    draws = np.random.default_rng(619).integers(
                        0, len(annual), (5000, len(annual))
                    )
                    totals = annual[draws].sum(1)
                    val = s["dr_" + k].mean()
                    summaries.append(
                        [
                            arm,
                            model,
                            threshold,
                            k,
                            len(s),
                            s.move.sum(),
                            s.player_id.nunique(),
                            w.sum() ** 2 / (w @ w),
                            w.max() / w.sum(),
                            val,
                            *np.quantile(totals[:, 0] / totals[:, 1], [0.025, 0.975]),
                        ]
                    )
                    if (
                        model == "original"
                        and threshold == 0
                        and k in ["lead", "post25"]
                    ):
                        old = pd.read_csv(V6 / f"trials_{arm}.csv").query(
                            "sample=='all' and outcome==@k"
                        )
                        np.testing.assert_allclose(val, old.aipw.iloc[0])
    save(pd.concat(rows), "trial_cases")
    pd.DataFrame(
        summaries,
        columns="arm model trim outcome n moves players ess maxshare effect low high".split(),
    ).to_csv(B / "trials.csv", index=False)
    pd.DataFrame(balance, columns="arm model trim input smd".split()).to_csv(
        B / "balance.csv", index=False
    )


if __name__ == "__main__":
    run()
