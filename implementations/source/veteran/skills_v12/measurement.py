from .base import ROOT, csv, pd, parent
import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.special import softmax
from veteran.skills_v11.spatial import track


def calibrate(x, y, w):
    w = w / w.sum()
    a = w @ x
    b = w @ y
    u, _, vt = np.linalg.svd(((x - a) * w[:, None]).T @ (y - b))
    r = u @ vt
    return r, b - a @ r


def kalman(z, q=36, h=0.5, robust=False):
    F = np.array([[1, h, h * h / 2], [0, 1, h], [0, 0, 1]])
    Q = q * np.array(
        [
            [h**5 / 20, h**4 / 8, h**3 / 6],
            [h**4 / 8, h**3 / 3, h * h / 2],
            [h**3 / 6, h * h / 2, h],
        ]
    )
    p = np.tile(np.diag([1.0, 25.0, 16.0]), (z.shape[1], 1, 1))
    u = np.c_[z[0], np.zeros((len(p), 2))]
    hist = [u]
    cov = [p]
    for obs in z[1:]:
        u = u @ F.T
        p = F @ p @ F.T + Q
        err = obs - u[:, 0]
        s = p[:, 0, 0] + 1
        if robust:
            s += np.maximum(0, np.nan_to_num(err) ** 2 / s - 1) / 4
        gain = p[:, :, 0] / s[:, None]
        gain[np.isnan(err)] = 0
        u = u + gain * np.nan_to_num(err)[:, None]
        p = p - gain[:, :, None] * p[:, None, 0]
        hist.append(u)
        cov.append(p)
    smooth = np.array(hist)
    for t in reversed(range(len(z) - 1)):
        gain = cov[t] @ F.T @ np.linalg.inv(F @ cov[t] @ F.T + Q)
        smooth[t] += np.einsum("ijk,ik->ij", gain, smooth[t + 1] - hist[t] @ F.T)
    return np.array(hist)[:, :, 0], smooth[:, :, 0], np.sqrt(np.array(cov)[:, :, 0, 0])


def run():
    rng = np.random.default_rng(12452)
    errors = []
    pairs = []
    clips = []
    mapping = []
    for path in sorted((ROOT / "var/court/frames").glob("*.npz"))[::10]:
        with np.load(path) as f:
            x = f["xy"]
            ids = f["ids"]
            t = f["clock"]
        ok = (
            (np.diff(t[:, 1]) < 0)
            & (np.diff(t[:, 1]) >= -0.7)
            & (t[1:, 0] == t[:-1, 0])
            & (ids[1:] == ids[:-1]).all((1, 2))
        )
        ix = np.where(np.convolve(ok.astype(int), np.ones(11), "valid") == 11)[0][::15]
        if not len(ix):
            continue
        a = x[ix[:, None] + np.arange(12)].transpose(1, 0, 2, 3)
        ref = a.reshape(12, -1)
        z = ref + rng.normal(size=ref.shape)
        z[4:6, ::3] = np.nan
        z[8, ::5] += 15
        k, s, sd = kalman(z)
        old, rt = track(z, False)
        for name, f in [
            ("v11", old),
            ("offline11", rt),
            ("jerk", k),
            ("smooth", s),
            ("robust", kalman(z, robust=True)[0]),
            ("slow", kalman(z, 4)[0]),
            ("fast", kalman(z, 144)[0]),
            ("hold", pd.DataFrame(z).ffill().values),
            ("linear", pd.DataFrame(z).interpolate().values),
        ]:
            d = np.linalg.norm((f - ref).reshape(12, -1, 2), axis=2)
            errors.append(
                [
                    path.stem,
                    name,
                    d.size,
                    d.mean(),
                    np.mean(d * d) ** 0.5,
                    np.quantile(d, 0.95),
                    np.mean(d[4:6] ** 2) ** 0.5,
                    np.mean(abs(k - ref) < 1.645 * sd) if name == "jerk" else None,
                ]
            )
        for start, w in zip(ix[:30], a.transpose(1, 0, 2, 3)[:30]):
            for step in (1, 2, 4):
                order = rng.permutation(10)
                obs = w[2 + step, order] + rng.normal(0, 0.5, (10, 2))
                for name, pred in [
                    ("hold", w[2]),
                    ("velocity", w[2] + step * (w[2] - w[1])),
                ]:
                    cost = cdist(pred, obs)
                    j = linear_sum_assignment(cost)[1]
                    prob = softmax(-cost / 2, axis=1)
                    hit = order[j] == np.arange(10)
                    keep = prob[np.arange(10), j] > 0.5
                    pairs.append(
                        [
                            path.stem,
                            name,
                            step,
                            hit.mean(),
                            hit.all(),
                            keep.sum(),
                            hit[keep].sum(),
                            -np.log(prob[np.arange(10), np.argsort(order)]).mean(),
                        ]
                    )
    sh = parent("coords")
    for season, g in sh.groupby("season"):
        for key in rng.choice(g.game_id.unique(), 40, replace=False):
            row = g[g.game_id == key].sample(1, random_state=12401).iloc[0]
            blind = rng.bytes(12).hex()
            mapping.append([blind, season, key, row.action_id])
            for reviewer in ["A", "B"]:
                clips.append([blind, reviewer] + [""] * 11)
    csv(
        pd.DataFrame(mapping, columns="blind season game action".split()),
        "private_keys",
    )
    csv(
        pd.DataFrame(
            clips,
            columns="blind reviewer frame start end defender attacker responsibility scheme visibility confidence uncertainty notes".split(),
        ),
        "blind_review",
    )
    csv(
        pd.DataFrame(
            pairs,
            columns="game model step accuracy perfect kept correct logloss".split(),
        ),
        "matching",
    )
    csv(
        pd.DataFrame(errors, columns="game model n mae rmse p95 gap axis90".split()),
        "tracking",
    )
    # controlled errors-in-variables stress
    records = []
    for sigma in [0.25, 0.5, 1, 2]:
        for rep in range(100):
            x = rng.normal(size=2000)
            y = 0.3 * x + rng.normal(size=len(x))
            u = x + rng.normal(0, sigma, len(x))

            def slope(a):
                return np.cov(a, y)[0, 1] / a.var(ddof=1)

            ll = [0, 0.5, 1, 1.5, 2]
            est = [
                np.mean(
                    [
                        slope(u + np.sqrt(level) * sigma * rng.normal(size=len(x)))
                        for _ in range(4)
                    ]
                )
                for level in ll
            ]
            records.append(
                [
                    sigma,
                    rep,
                    est[0],
                    est[0] * (1 + sigma**2),
                    np.polyval(np.polyfit(ll, est, 2), -1),
                ]
            )
    csv(
        pd.DataFrame(records, columns="noise rep naive calibrated simex".split()),
        "simex",
    )


if __name__ == "__main__":
    run()
