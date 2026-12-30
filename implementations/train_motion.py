"""Observed-position experiments. Mask truth before constructing predictors."""

from functools import lru_cache
import numpy as np
import pandas as pd
import torch as t
from torch import nn
from torch.nn import functional as F
from kernels import (
    gap,
    shape,
    jepa,
    relation,
    temporal,
    world,
    recovery,
    blend,
    generate,
    camera,
)
from portable import simulator
from replay_stats import check, require
from train_tables import split


@lru_cache(maxsize=1)
def plays():
    rows = []
    for j in range(22):
        x, *_ = simulator.play(230 + j, (0, 1, j % 2, 0))
        rows.extend(
            [
                [
                    "train" if j < 16 else "test",
                    j,
                    "switch" if j % 2 else "stay",
                    a,
                    k,
                    *pt,
                ]
                for a, row in enumerate(x)
                for k, pt in enumerate(row)
            ]
        )
    return pd.DataFrame(rows, columns="split play scenario frame slot x y".split())


def optimize(net, loss, path, steps=12, lr=0.003):
    opt = t.optim.AdamW(net.parameters(), lr=lr)
    trace = []
    for _ in range(steps):
        opt.zero_grad()
        v = loss()
        require(t.isfinite(v).item(), "nonfinite objective")
        v.backward()
        norm = nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
        opt.step()
        trace.append([v.item(), norm.item()])
    require(max(x[1] for x in trace) > 0, "no training signal")
    np.save(path / "objective.npy", trace)
    t.save(net.state_dict(), path / "weights.pt")
    net.load_state_dict(t.load(path / "weights.pt", weights_only=True))
    net.eval()


def single(x, n, i, path):
    # Roster slot zero is absent at every frame. Other players and ball are observed.
    j = t.zeros(len(x), dtype=t.long)
    y = x.clone()
    y[:, :, 0] = 0
    target = x[:n, :, 0]
    base = y[:, :, 5]
    if i == 40:
        m = t.zeros_like(y[..., 0], dtype=t.bool)
        m[:, :, 0] = True
        b = y.clone()
        b[:, :, 0] = base
        a, q, _ = relation.features(y, m, b, j)
        net = relation.Rel("ABD")

        def train():
            u, s, f, w, _ = net(a[:n], q[:n])
            lp, _ = relation.logdensity(u, s, f, w, target, m[:n, :, 0])
            return -(lp + w.log_softmax(1)).logsumexp(1).mean()

        optimize(net, train, path)
        u, _, _, w, _ = net(a, q)
        z = (u * w.softmax(1)[:, None, :, None]).sum(2)
    elif i == 42:
        f = t.cat([y.flatten(2) / 50, t.ones(len(y), 40, 1)], 2)
        b = temporal.ridge(f[:n], target - base[:n])
        np.save(path / "ridge.npy", b.numpy())
        z = base + f @ b
    else:
        if i in (41, 44, 45):
            d = temporal.design(y, j)
            if i == 41:
                net = temporal.Temporal()

                def pred():
                    return net(*d)
            elif i == 44:
                net = temporal.Net(0)

                def pred():
                    return net(*d)[0]
            else:
                net = temporal.Intent(0)

                def pred():
                    p, _, _, dest = net(d)
                    return (
                        p
                        + t.linspace(0, 1, 40)[None, :, None]
                        * (dest - p[:, -1])[:, None]
                    )
        elif i == 43:
            net = temporal.Expert()
            d = temporal.encode(y, j)

            def pred():
                return net(*d)
        elif i == 46:
            net = world.World()
            f = temporal.design(y, j)[0]
            feat = t.cat(
                [f.mean(2), f.amax(2), f.amin(2), y[:, :, 10] / 50, base / 50], 2
            )

            def pred():
                return base + world.decode(net(feat)[-1]) * 10
        elif i == 47:
            net = world.React()
            f, q = world.features(y, j)

            def pred():
                return net(f, q)[0]
        elif i == 48:
            net = world.Graph("all")
            f, q, sign, *_ = world.geometry(y, j)

            def pred():
                return net(f, q)[0] * sign[:, None] + t.tensor([47.0, 25.0])
        else:
            net = world.Memory()
            f = world.inputs(y, j)

            def pred():
                mix = net(f, 0)[0][:, :, :, 0]
                return (mix.softmax(-1)[..., None] * y[:, :, 5:10]).sum(2)

        optimize(net, lambda: F.smooth_l1_loss(pred()[:n], target), path)
        z = pred()
    return base[:, :, None], z[:, :, None]


def gap_model(x, n, i, path):
    # Missing interior segment. Endpoint and neighbor information is available offline.
    left, right = 9, 30
    j = t.arange(10, 30)
    u = (j - left) / (right - left)
    a, b = x[:, left, 0], x[:, right, 0]
    v, w = (a - x[:, left - 1, 0]) * 5, (x[:, right + 1, 0] - b) * 5
    line = a[:, None] + (b - a)[:, None] * u[None, :, None]
    residual = (x[:n, j, 0] - line[:n]).flatten(0, 1)
    dt = (right - left) / 5
    obs = x.clone()
    obs[:, j, 0] = line
    if i in [9, 14, 19]:
        z = t.cat([a / t.tensor([94.0, 50.0]), (b - a) / dt / 10, v / 10, w / 10], 1)[
            :, None
        ].expand(-1, len(j), -1)
        other = (x[:, left, 1:10] - x[:, left - 1, 1:10]) / 2
        c = t.cat([other[:, :4].mean(1), other[:, 4:].mean(1)], 1)
        features = t.cat(
            [
                z,
                t.full_like(z[:, :, :1], dt / 10),
                u[None, :, None].expand(len(x), -1, -1),
                c[:, None].expand(-1, len(j), -1),
            ],
            2,
        ).flatten(0, 1)
        net = nn.Sequential(
            nn.Linear(14, 48), nn.SiLU(), nn.Linear(48, 48), nn.SiLU(), nn.Linear(48, 3)
        )

        def loss():
            mu, s = gap.predict(net, features[: len(residual)])
            return (
                (mu - residual).square().sum(1) / s.square() / 2 + 2 * s.log()
            ).mean()

        optimize(net, loss, path, 15)
        correction = gap.predict(net, features)[0]
    elif i in (36, 37):
        net = shape.Graph()
        f = obs[:, j, :10]
        h = (f - line[:, :, None]) / 20
        feats = t.cat(
            [h, f / 50, h.square(), h.diff(dim=1, prepend=h[:, :1]), h.sin(), h.cos()],
            3,
        ).reshape(-1, 10, 12)
        mask = t.zeros(feats.shape[:2], dtype=t.bool)
        mask[:, 0] = True

        def pred():
            return net(feats, mask)[:, 0, :2]

        optimize(net, lambda: F.smooth_l1_loss(pred()[: len(residual)], residual), path)
        correction = pred()
    else:
        net = gap.Graph() if i == 20 else gap.Robust()
        feats = t.tensor(
            np.stack(
                [
                    gap.inputs(
                        a[l].numpy(),
                        b[l].numpy(),
                        v[l].numpy(),
                        w[l].numpy(),
                        dt,
                        float(h),
                        x[l, left, 1:10].numpy(),
                        x[l, right, 1:10].numpy(),
                        np.arange(9) < 4,
                    )[0]
                    for l in range(len(x))
                    for h in u
                ]
            )
        )
        optimize(
            net,
            lambda: gap.loss(residual, *net(feats[: len(residual)])).mean(),
            path,
            18,
            0.004,
        )
        mu, _, logp = net(feats)
        correction = (mu * logp.exp()[..., None]).sum(1)
    return line, line + correction.reshape_as(line)


def pair_model(x, n, i, path):
    # Every fifth frame and the last one reveal both identities and locations.
    truth = x[:n, :, :2]
    ticks = np.unique(np.r_[np.arange(0, 40, 5), 39])
    if i == 56:
        ticks = ticks[1:]
    times = np.arange(40)
    l = ticks[np.maximum(0, np.searchsorted(ticks, times, side="right") - 1)]
    h = ticks[np.searchsorted(ticks, times)]
    alpha = t.tensor((times - l) / (h - l).clip(1), dtype=t.float32)[
        None, :, None, None
    ].clamp(0, 1)
    left = x[:, l, :2]
    right = x[:, h, :2]
    line = left + alpha * (right - left)
    mask = t.tensor(~np.isin(times, ticks))[None, :, None, None]
    obs = x.clone()
    obs[:, :, :2] = line
    lag = np.zeros((*x.shape[:-1], 2))
    lag[:, :, :2, 0] = np.maximum(0, times - l)[None, :, None]
    lag[:, :, :2, 1] = (h - times)[None, :, None]
    if i == 56:
        lag[:, :5, :2, 0] = 1
    f = t.tensor(recovery.features(obs.numpy(), lag), dtype=t.float32)
    alternatives = t.stack([line, left, right], 1)
    if i in (51, 53, 57, 70):
        weights = blend.fit(alternatives[:n].numpy(), truth.numpy())
        np.save(path / "blend.npy", np.array(weights["full"]))
        z = t.tensor(
            blend.blend(alternatives.numpy(), weights["full"]), dtype=t.float32
        )
    elif i == 52:
        net = generate.Gen(22)
        c = f[:, :, :2].mean(1).flatten(1)
        a = (truth - line[:n])[:, 2::5].flatten(1)
        optimize(net, lambda: net.loss(c[:n], a), path, 24)
        pred = net.dec(t.cat([c, t.zeros(len(x), 12)], 1)).reshape(-1, 8, 4)
        z = line + F.interpolate(
            pred.transpose(1, 2), size=40, mode="linear"
        ).transpose(1, 2).reshape_as(line)
    elif i in (50, 62, 66):
        # Decide between fixed-name and exchanged tracks using observed support only.
        variants = t.stack([line, line.flip(2)], 1)
        a = variants.permute(0, 2, 3, 1, 4)
        feat = t.cat(
            [
                a / 50,
                (a - left[:, :, :, None]) / 5,
                (a - right[:, :, :, None]) / 5,
                (a - obs[:, :, 5:7, None]) / 10,
                (a - obs[:, :, 10:11, None]) / 20,
            ],
            -1,
        )
        if i == 50:
            net = world.Rank()

            def pred():
                weights = (
                    net(feat.flatten(0, 1).reshape(-1, 1, 2, 2, 10).flatten(1, 2))
                    .reshape(*a.shape[:-1])
                    .softmax(-1)
                )
                return (weights[..., None] * a).sum(3)

            optimize(net, lambda: F.smooth_l1_loss(pred()[:n], truth), path)
            z = pred()
        else:
            features = feat.permute(0, 3, 1, 2, 4).flatten(2).numpy()
            hit = (
                (variants[:n] - truth[:, None]).norm(dim=-1).amax((2, 3)) <= 5
            ).numpy()
            weights = recovery.fit(
                features[:n].reshape(2 * n, -1), hit.reshape(-1), 12, i
            )
            np.savez(path / "selector.npz", *weights)
            selection = recovery.prob(features, weights).argmax(1)
            z = variants[np.arange(len(x)), selection]
    elif i in (58, 60, 67):
        # Predict two players’ current and cyclic next-frame interpolation residuals.
        a = f[:, :, :2].flatten(2).numpy()
        target = (truth - line[:n]).reshape(n, 40, 4)
        target = t.cat([target, target.roll(-1, 1)], 2).numpy()
        camera.OUT = path
        camera.fit(a[:n].reshape(-1, a.shape[-1]), target.reshape(-1, 8), "lens", 12)
        with np.load(path / "lens.npz") as data:
            mean, sd, center, scale, *weights = [data[k] for k in data.files]
        z0 = ((a - mean) / sd).clip(-5, 5)
        for j in range(0, len(weights), 2):
            z0 = z0 @ weights[j].T + weights[j + 1]
            if j < 4:
                z0 = np.maximum(z0, 0)
        z = line + t.tensor((z0 * scale + center)[..., :4]).reshape_as(line)
    else:
        net = recovery.Net()

        def pred():
            return line + net(f)[0][:, :, :2]

        optimize(net, lambda: F.smooth_l1_loss(pred()[:n], truth), path, 16)
        z = pred()
    return line, t.where(mask, z, line)


def unpack(g):
    check(g, "play frame slot", "frame slot x y")
    require(
        not g.duplicated(["play", "frame", "slot"]).any(), "duplicate normalized slot"
    )
    require(
        g.frame.isin(range(40)).all() and g.slot.isin(range(11)).all(),
        "40 frames, 11 slots",
    )
    grouped = g.groupby("play")
    require(
        (grouped.size() == 440).all()
        and grouped.split.nunique().eq(1).all()
        and grouped.scenario.nunique().eq(1).all(),
        "incomplete or split play",
    )
    a, b = split(g.sort_values(["play", "frame", "slot"]))

    def coords(v):
        return t.tensor(v[["x", "y"]].to_numpy("f").reshape(-1, 40, 11, 2))

    x, y = coords(a), coords(b)
    require(
        not set(u.numpy().tobytes() for u in x) & set(u.numpy().tobytes() for u in y),
        "duplicate trajectory across splits",
    )
    return t.cat([x, y]), len(x), b.iloc[::440].reset_index(drop=True)


def jepa_fit(x, n, path):
    m = np.stack([simulator.mask(u, j, False) for j, u in enumerate(x.numpy())])
    obs = x.numpy().copy()
    obs[m] = np.nan
    anchors = t.tensor(np.stack([jepa.anchor(y) for y in obs]))
    data = (x, t.tensor(np.nan_to_num(obs)), t.tensor(m), anchors)
    jepa.O = path
    jepa.train(17, "JEPA", tuple(v[:n] for v in data))
    model = jepa.Net().eval()
    model.load_state_dict(t.load(path / "JEPA17.pt", weights_only=True)["model"])
    with t.no_grad():
        return anchors, model(*data[1:])[0], m


def motion_fit(g, i, k, path):
    x, n, meta = unpack(g)
    if k == "span":
        a, b = gap_model(x, n, i, path)
        return pd.DataFrame(
            [
                [
                    meta.play[j - n],
                    f,
                    *x[j, 10 + f, 0].tolist(),
                    *a[j, f].tolist(),
                    *b[j, f].tolist(),
                    1,
                    1,
                    0,
                    0,
                ]
                for j in range(n, len(x))
                for f in range(20)
            ],
            columns="span frame x y rx ry ax ay ref_valid alt_valid ref_token alt_token".split(),
        )
    if k == "masked":
        a, b, hidden = jepa_fit(x, n, path)
    else:
        if k == "single":
            a, b = single(x, n, i, path)
        elif k == "ten":
            ticks = np.arange(0, 40, 5).tolist() + [39]
            obs = np.full_like(x.numpy(), np.nan)
            obs[:, ticks] = x[:, ticks].numpy()
            a = t.tensor(np.stack([jepa.anchor(o) for o in obs]))[:, :, :10]
            variants = t.stack(
                [
                    a,
                    x[:, np.arange(40) // 5 * 5, :10],
                    x[:, np.minimum((np.arange(40) + 4) // 5 * 5, 39), :10],
                ],
                1,
            )
            weights = blend.fit(variants[:n].numpy(), x[:n, :, :10].numpy())["full"]
            np.save(path / "blend.npy", weights)
            b = t.tensor(blend.blend(variants.numpy(), weights))
        else:
            a, b = pair_model(x, n, i, path)
        hidden = np.ones(a.shape[:3], int)
    return pd.DataFrame(
        [
            [
                meta.play[j - n],
                meta.scenario[j - n],
                f,
                l,
                int(hidden[j, f, l]),
                *x[j, f, l].tolist(),
                *a[j, f, l].tolist(),
                *b[j, f, l].tolist(),
            ]
            for j in range(n, len(x))
            for f in range(40)
            for l in range(a.shape[2])
        ],
        columns="play scenario frame slot hidden x y rx ry ax ay".split(),
    )
