"""Paired validation on a fixed universe. Inference is exploratory and conditional on archived fits."""

from functools import lru_cache
from itertools import product
import numpy as np
import pandas as pd
from .snapshot import require


@lru_cache(maxsize=64)
def designs(n, draws, seed):
    require(2 <= n <= 12, "unsupported season count")
    weights = np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n), size=draws)
    return weights, np.array(list(product([-1.0, 1.0], repeat=n)))


def holm(prob):
    x = np.asarray(prob)
    order = np.argsort(x)
    out = np.empty_like(x, dtype=float)
    out[order] = np.minimum(
        1, np.maximum.accumulate(x[order] * np.arange(len(x), 0, -1))
    )
    return out


def align(base, extra, keys, models):
    require(
        base[keys].notna().all().all() and extra[keys].notna().all().all(),
        "missing key",
    )
    check = ["actual"] + (["cutoff"] if "cutoff" in extra and "cutoff" in base else [])
    require(not set(models).intersection(base.columns), "duplicate prediction name")
    m = base.merge(
        extra[keys + check + models],
        on=keys,
        how="outer",
        validate="1:1",
        indicator=True,
        suffixes=("", "_other"),
    )
    require(
        m._merge.eq("both").all(), f"unmatched {models[:1]} {m._merge.value_counts()}"
    )
    require(
        np.allclose(m.actual, m.actual_other, rtol=0, atol=1.1e-6, equal_nan=True),
        f"label mismatch {models[:1]}",
    )
    if "cutoff" in check:
        require(m.cutoff.eq(m.cutoff_other).all(), f"cutoff mismatch {models[:1]}")
    return m.drop(columns=["_merge"] + [k + "_other" for k in check])


class Scores:
    def __init__(self, out, plan):
        self.out, self.plan = out, plan
        self.calibration = []
        self.blocked = []
        self.results = []
        self.folds = []
        self.aliases = []
        self.clocks = []
        self.support = []
        (out / "cases").mkdir()

    def clock(self, g, source):
        if "cutoff" not in g:
            return
        require(g.cutoff.notna().all(), source + " null cutoff")
        for k in [
            "latest_label",
            "trained_until",
            "last_training_label",
            "training_until",
            "correction_through",
            "last_label",
            "latest_fit",
            "last_train",
            "trained_to",
            "last_seen",
            "trained",
            "label_at",
        ]:
            if k not in g:
                continue
            x = pd.to_datetime(g[k], utc=True, format="mixed", errors="raise")
            bad = (x <= g.cutoff) if k == "label_at" else (x >= g.cutoff)
            self.clocks.append(
                dict(
                    source=source,
                    field=k,
                    n=len(g),
                    missing=x.isna().sum(),
                    invalid=bad.sum(),
                )
            )
            require(not bad.any(), f"{source} {k} chronology {bad.sum()}")

    def panel(
        self,
        g,
        target,
        panel,
        ref,
        models,
        keys,
        weight=None,
        loss="rmse",
        scope="historical",
        save=True,
    ):
        name = f"{target}__{panel}"
        models = list(dict.fromkeys([ref] + list(models)))
        g = g.sort_values(keys).reset_index(drop=True)
        require(
            panel in self.plan["quality"]
            and not g.duplicated(keys).any()
            and g[keys].notna().all().all(),
            name + " keys",
        )
        require(
            g.season.between(self.plan["first_test"], self.plan["years"][1]).all(),
            name + " fold",
        )
        aggregate = scope == "aggregate_fold_rmse"
        y = np.zeros(len(g)) if aggregate else g.actual.to_numpy(float)
        require(loss in ("rmse", "mae", "brier", "log", "binomial"), "unknown loss")
        w = np.ones(len(g)) if weight is None else g[weight].to_numpy(float)
        require(
            np.isfinite(y).all() and np.isfinite(w).all() and min(w) > 0,
            name + " target or weights",
        )
        seasons, idx = np.unique(g.season, return_inverse=True)
        n = len(seasons)
        m, signs = designs(n, self.plan["bootstrap"], self.plan["seed"])

        def yearly(a):
            return np.bincount(idx, weights=a)

        counts = yearly(w)
        den = m @ counts
        transform = np.sqrt if loss == "rmse" else lambda x: x
        known = {}
        if save:
            path = self.out / "cases" / (name + ".parquet")
            require(not path.exists(), "duplicate panel " + name)
            g.to_parquet(path, index=False)
        for col in models:
            a = g[col].to_numpy(float)
            if col != ref and np.isnan(a).all():
                self.blocked.append([target, panel, col, "no predictions for arm"])
                continue
            require(np.isfinite(a).all(), name + " nonfinite " + col)
            if loss in ("brier", "log"):
                require(
                    np.isin(y, [0, 1]).all()
                    and (a >= 0).all()
                    and (a <= 1 + 1e-8).all(),
                    name + " probability",
                )
            signature = np.round(a, 7).tobytes()
            if signature in known:
                self.aliases.append([target, panel, col, known[signature]])
                continue
            known[signature] = col
            if loss != "log" and not aggregate:
                mean = np.average(a, weights=w)
                spread = np.average((a - mean) ** 2, weights=w)
                slope = (
                    np.average((a - mean) * y, weights=w) / spread
                    if spread > 1e-15
                    else np.nan
                )
                self.calibration.append(
                    [
                        target,
                        panel,
                        col,
                        np.average(a - y, weights=w),
                        np.average(abs(a - y), weights=w),
                        slope,
                        spread,
                    ]
                )
            if loss == "binomial":
                require(
                    ((a > 0) & (a < 1) & (y >= 0) & (y <= 1)).all(),
                    "invalid shot probability",
                )
                cost = -y * np.log(a) - (1 - y) * np.log1p(-a)
            elif loss == "mae":
                cost = abs(a - y)
            elif loss == "log":
                require((y == 1).all(), "expected selected destination only")
                cost = -np.log(np.maximum(a, 1e-15))
            else:
                cost = (a - y) ** 2
            sums = yearly(cost * w)
            est = transform(sums.sum() / w.sum())
            boot = transform((m @ sums) / den)
            rate = transform(sums / counts)
            if col == ref:
                base, baseboot, annual = est, boot, rate
                continue
            delta = rate - annual
            low, high = np.quantile(boot - baseboot, [0.025, 0.975])
            prob = np.mean(np.abs(signs @ delta) >= abs(delta.sum()) - 1e-12)
            self.results.append(
                dict(
                    target=target,
                    panel=panel,
                    reference=ref,
                    model=col,
                    scope=scope,
                    loss=loss,
                    n=len(g),
                    seasons=n,
                    weight=weight or "case",
                    kish=w.sum() ** 2 / (w @ w),
                    base=base,
                    score=est,
                    delta=est - base,
                    low=low,
                    high=high,
                    annual_delta=delta.mean(),
                    years_better=int((delta < 0).sum()),
                    p_flip=prob,
                )
            )
            self.folds.extend(
                zip(
                    [target] * n,
                    [panel] * n,
                    [col] * n,
                    seasons,
                    yearly(np.ones(len(y))).astype(int),
                    counts,
                    annual,
                    rate,
                    delta,
                )
            )

    def finish(self):
        z = pd.DataFrame(self.results)
        require(
            not z.duplicated(["target", "panel", "model"]).any(), "duplicated result"
        )
        z["holm"] = holm(z.p_flip)
        z["decision"] = "hold"
        z["signal"] = np.select(
            [(z.high < 0), (z.low > 0)],
            ["exploratory_gain", "exploratory_harm"],
            "unresolved",
        )
        for name, frame in [
            (
                "blocked",
                pd.DataFrame(self.blocked, columns="target panel model reason".split()),
            ),
            (
                "calibration",
                pd.DataFrame(
                    self.calibration,
                    columns="target panel model bias mae slope forecast_variance".split(),
                ),
            ),
            ("comparisons", z),
            (
                "folds",
                pd.DataFrame(
                    self.folds,
                    columns="target panel model season cases exposure reference candidate delta".split(),
                ),
            ),
            (
                "aliases",
                pd.DataFrame(
                    self.aliases, columns="target panel model same_as".split()
                ),
            ),
            ("clocks", pd.DataFrame(self.clocks)),
            (
                "support",
                pd.DataFrame(
                    self.support, columns="panel metric model eligible used".split()
                ),
            ),
        ]:
            frame.to_csv(self.out / (name + ".csv"), index=False, float_format="%.10g")
        return z
