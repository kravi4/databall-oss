import subprocess
from .base import B, read, csv, pd, digest, HERE, ARMS
from .focus import compare, fit
from .ledger import issue, settle, verify, connect
from scipy.stats import norm
from sklearn.isotonic import IsotonicRegression
import numpy as np


def run():
    h = read("games")
    rev = (
        subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        + "+"
        + digest(HERE / "focus.py")
    )
    source = digest(B / "sides.parquet")
    output = []
    controls = []
    drift = []
    with connect(B / "registry.sqlite") as db:
        for arm in ARMS:
            allg = h[h.arm == arm].sort_values(["day", "game_id"]).copy()
            allg["res"] = allg.pts - allg.candidate
            cols = [
                "home",
                "net10",
                "net82",
                "rate10",
                "rate82",
                "rep10",
                "rep82",
                "three10",
                "three82",
                "after10",
                "after82",
            ]
            for y in range(2018, 2027):
                z = allg[allg.season == y].copy()
                t = allg[(allg.season < y) & (allg.closed < z.day.min())]
                s = t.res.std() if len(t) else 15.0
                z["sd"] = s
                z["pit"] = norm.cdf(z.res / s)
                q = z.res / s
                z["crps"] = s * (
                    q * (2 * z.pit - 1) + 2 * norm.pdf(q) - 1 / np.sqrt(np.pi)
                )
                z["chance"] = norm.cdf(z.candidate / s)
                z["iso"] = (
                    IsotonicRegression(out_of_bounds="clip")
                    .fit(norm.cdf(t.candidate / s), t.pts.gt(0).astype(float))
                    .predict(z.chance)
                    if len(t)
                    else z.chance
                )
                for level in [50, 80, 90, 95]:
                    r = s * norm.ppf(0.5 + level / 200)
                    z[f"cover{level}"] = z.res.abs() <= r
                    z[f"width{level}"] = 2 * r
                z["conformal"] = (
                    t.res.abs().quantile(0.9, interpolation="higher")
                    if len(t)
                    else 1.645 * s
                )
                z["coverC"] = z.res.abs() <= z.conformal
                for name, k in [
                    ("rates", cols[:5]),
                    ("noRepeat", cols[:5] + cols[7:9]),
                    ("smallPenalty", cols),
                ]:
                    if name == "smallPenalty" and len(t):
                        from sklearn.linear_model import Ridge
                        from sklearn.preprocessing import StandardScaler

                        sc = StandardScaler().fit(t[k])
                        z[name] = (
                            Ridge(alpha=0.05 * len(t))
                            .fit(sc.transform(t[k]), t.pts)
                            .predict(sc.transform(z[k]))
                        )
                    else:
                        z[name] = (
                            z.baseline
                            + fit(t, z, k, t.pts - t.baseline, name + arm + str(y))
                            if len(t)
                            else z.baseline
                        )
                if len(t):
                    for k in cols:
                        a = t[k].values
                        b = z[k].values
                        w = np.arange(1, 9) / max(a.std(), 1e-6)
                        mmd = (
                            abs(
                                np.exp(1j * np.outer(a, w)).mean(0)
                                - np.exp(1j * np.outer(b, w)).mean(0)
                            )
                            ** 2
                        ).mean()
                        drift.append(
                            [
                                arm,
                                y,
                                k,
                                len(z),
                                mmd,
                                (b.mean() - a.mean()) / max(a.std(), 1e-6),
                                np.mean(z.res**2) ** 0.5,
                            ]
                        )
                output.append(z)
                for r in z.itertuples():
                    # Synthetic replay marker, not actual tipoff.
                    x = dict(
                        event_id=arm + "-" + str(r.game_id),
                        entity=str(r.team),
                        model_version="V12.0",
                        feature_version="lag12",
                        target="second minus first team points",
                        horizon="game",
                        configuration=r.winner,
                        cutoff=r.day.isoformat(),
                        start=(r.day + pd.Timedelta(seconds=1)).isoformat(),
                        training_snapshot=max(r.latest, r.through).isoformat(),
                        latest=r.latest.isoformat(),
                        source_hash=source,
                        lineage=[getattr(r, k) for k in cols],
                        distribution=dict(family="Gaussian", sd=s),
                        intervals=[r.candidate - 1.645 * s, r.candidate + 1.645 * s],
                        incumbent=r.baseline,
                        challenger=r.candidate,
                        revision=rev,
                        eligibility="historical",
                        abstention=None,
                    )
                    uid = issue(db, x, "replay")
                    assert issue(db, x, "replay") == uid
                    settle(db, uid, r.pts, r.closed.isoformat())
        verify(db)
        assert db.execute(
            "select count(*) from forecasts join outcomes using(forecast_id) where mode='replay'"
        ).fetchone()[0] == len(h)
    db.close()
    f = pd.concat(output)
    for a, g in f.groupby("arm"):
        for k in [
            "baseline",
            "pre",
            "form",
            "simple",
            "rates",
            "noRepeat",
            "smallPenalty",
        ]:
            controls.append([a, k, *compare(g, "season", "pts", k, "candidate", 0.5)])
    f["win"] = f.pts.gt(0).astype(int)
    for k in ["chance", "iso"]:
        f["loss" + k] = (f.win - f[k]) ** 2
    f["d"] = f.res**2 - (f.pts - f.baseline) ** 2
    f["running"] = (
        f.groupby("arm").d.expanding().mean().values
        if f.arm.is_monotonic_increasing
        else f.groupby("arm").d.transform(lambda x: x.expanding().mean())
    )
    f["rolling"] = f.groupby("arm").d.transform(
        lambda x: x.rolling(500, min_periods=50).mean()
    )
    f.to_parquet(B / "monitor.parquet", index=False)
    csv(
        f.groupby(["arm", "season"])[
            [
                "crps",
                "pit",
                "cover50",
                "cover80",
                "cover90",
                "cover95",
                "width90",
                "coverC",
                "losschance",
                "lossiso",
                "d",
            ]
        ]
        .mean()
        .reset_index(),
        "calibration",
    )
    csv(
        pd.DataFrame(
            controls, columns="arm model n years base score low high p mde".split()
        ),
        "controls",
    )
    csv(
        pd.DataFrame(drift, columns="arm season feature n mmd shift rmse".split()),
        "drift",
    )
    rng = np.random.default_rng(12478)
    rows = []
    for chance in [0.5, 0.45, 0.40]:
        d = (rng.random((5000, 500)) < chance) * 2 - 1
        loge = np.cumsum(-0.15 * d - 0.15**2 / 2, axis=1)
        rows.append([chance, len(d), (loge.max(1) >= np.log(20)).mean()])
    csv(pd.DataFrame(rows, columns=["prob", "paths", "alarm"]), "sequential")


if __name__ == "__main__":
    run()
