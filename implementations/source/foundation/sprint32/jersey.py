from scene import *

R31 = Path(os.environ["D31"])


def real(i):
    sys.path.insert(0, "../sprint27")
    from percept import crops, segment

    lut = np.load(D / "weights.npz")["lut"]
    labels = np.load(R31 / f"t{i}.npz")
    pts = labels["uv"]
    vis = labels["visible"]
    x = []
    y = []
    with open(R31 / f"f{i}", "rb") as fp:
        for t in range(201):
            data = fp.read(int.from_bytes(fp.read(4), "little"))
            if t % 5:
                continue
            im = cv.imdecode(np.frombuffer(data, np.uint8), 1)
            box, crop = crops(im, segment(im, lut))
            if not len(box):
                continue
            d = np.linalg.norm(box[:, None, 1:] - pts[t], axis=-1)
            d[box[:, 0, None] != np.arange(10) // 5] = 100
            m = d.argmin(1)
            x.extend(crop)
            y.extend(np.where((d.min(1) < 5) & vis[t, m], m % 5, 5))
    return np.array(x), np.array(y)


def synthetic(seed, n):
    r = np.random.default_rng(seed)
    labels = r.integers(0, 6, n)
    x = []
    for k in labels:
        p = np.full((20, 20), r.integers(92, 191), np.uint8)
        c = int(r.integers(39, 102))
        dx, dy = r.integers(-1, 2, 2)
        cv.rectangle(p, (3 + dx, 2 + dy), (17 + dx, 18 + dy), c, -1)
        cv.line(p, (3, 17), (17, 17), 180)
        if k < 5:
            cv.putText(
                p,
                str(k + 1),
                (5 + dx, 15 + dy),
                int(r.choice([0, 2, 4, 16])),
                r.uniform(0.39, 0.54),
                245,
                1,
                cv.LINE_AA,
            )
        if r.random() < 0.38:
            cv.line(p, (4, 9 + dy), (16, 13 + dy), c, 4)
        p = cv.warpAffine(
            p, cv.getRotationMatrix2D((10, 10), r.uniform(-9, 9), 1), (20, 20)
        )
        if r.random() < 0.32:
            p = cv.blur(p, (3, 2))
        x.append(p)
    return (
        np.clip(np.stack(x).astype("f") + r.normal(0, 7, (n, 20, 20)), 0, 255).astype(
            "uint8"
        ),
        labels,
    )


def fit():
    import torch
    from torch import nn

    torch.set_num_threads(2)
    torch.manual_seed(415)
    xx, yy = zip(*[real(i) for i in range(150)])
    a, b = synthetic(167, 24000)
    x = (
        torch.tensor(
            np.concatenate([a, *xx[:130]]).reshape(-1, 400), dtype=torch.float32
        )
        / 255.0
    )
    y = torch.tensor(np.concatenate([b, *yy[:130]]), dtype=torch.long)
    net = nn.Sequential(
        nn.Linear(400, 112), nn.ReLU(), nn.Linear(112, 56), nn.ReLU(), nn.Linear(56, 6)
    )
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    for epoch in range(20):
        for i in torch.randperm(len(y)).split(512):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(net(x[i]), y[i])
            loss.backward()
            opt.step()
    test = (
        torch.tensor(np.concatenate(xx[130:]).reshape(-1, 400), dtype=torch.float32)
        / 255.0
    )
    target = torch.tensor(np.concatenate(yy[130:]), dtype=torch.long)
    with torch.no_grad():
        score = net(test)
        values = [
            float(nn.functional.cross_entropy(score / t, target))
            for t in [0.7, 0.85, 1, 1.2, 1.5]
        ]
        temp = [0.7, 0.85, 1, 1.2, 1.5][np.argmin(values)]
        accuracy = float((score.argmax(1) == target).float().mean())
        print(len(y), len(target), accuracy, temp, flush=True)
        assert accuracy > 0.75
        np.savez(
            "evidence/digits",
            *[p.detach().numpy() for p in net.parameters()],
            temp=temp,
        )
        Path("evidence/fit.json").write_text(
            json.dumps(
                dict(
                    train=len(y),
                    validation=len(target),
                    acc=accuracy,
                    T=temp,
                    nll=values,
                )
            )
        )


def classify(x, weights):
    z = x.reshape(-1, 400).astype("f") / 255
    for j in range(3):
        z = (
            cv.gemm(z, weights[2 * j], 1, None, 0, flags=cv.GEMM_2_T)
            + weights[2 * j + 1]
        )
        if j < 2:
            z = np.maximum(z, 0)
    z = np.exp((z - z.max(1, keepdims=True)) / float(weights[6]))
    return (z / z.sum(1, keepdims=True)).reshape(*x.shape[:-2], 6)


def load():
    f = np.load("evidence/digits.npz")
    return [f[f"arr_{j}"] for j in range(6)] + [f["temp"]]


if __name__ == "__main__":
    fit()
