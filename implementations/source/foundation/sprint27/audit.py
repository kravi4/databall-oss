from recover import *
from sim import render, camera, cv
from percept import labels
import ast

source = Path("../../tracking/v27/features21.py")
tree = ast.parse(source.read_text())
tree.body = [
    a for a in tree.body if isinstance(a, ast.FunctionDef) and a.name == "tracks"
]
exec(compile(tree, str(source), "exec"))


def count(a, uv, m):
    ok = np.isfinite(a[:, 0])
    boxes = a[ok]
    xy = boxes[:, 1:3]
    dist = norm(xy[:, None] - uv[None, :10])
    visible = np.bincount(m.ravel(), minlength=12)[1:11] >= 60
    good = (dist < 6) & visible[None] & (boxes[:, 0, None] == np.arange(10) // 5)
    hits = 0
    err = 0
    ident = 0
    ids = set()
    for i, j in sorted(zip(*np.where(good)), key=lambda k: dist[k]):
        if i in ids or not visible[j]:
            continue
        hits += 1
        err += dist[i, j]
        ids.add(i)
        visible[j] = False
        ident += int(boxes[i, 3:8].argmax() == j % 5)
    return [len(boxes), hits + int(visible.sum()), hits, err, ident]


def check():
    T = np.load(D / "O.npy", mmap_mode="r")
    records = []
    ts = np.arange(201) * 2
    h = np.load(D / "camera.npy")
    nframes = 0
    court = []
    cuts = []
    bridge = 0
    collisions = 0
    for i in range(1200):
        f = np.load(D / f"p{i}.npz")
        o = f["a"][5]
        old = f["old"][0]
        _, mask, uv = render(T[i, 50], i, 0, True)
        truth = labels(mask)
        pred = cv.imread(str(D / f"seg{i}.png"), 0)
        fore = (truth > 0) & (truth < 3)
        seg = (pred > 0) & (pred < 3)
        records.append(
            [
                *count(o, uv, mask),
                *count(old, uv, mask),
                (fore & seg).sum(),
                (fore | seg).sum(),
                ((pred == 3) & (truth == 3)).sum(),
                ((pred == 3) | (truth == 3)).sum(),
            ]
        )
        row, state, seq = convert_v27(o, h[i, 0])
        # Competition before export to a one-row-per-name consumer
        best = {}
        for p, box in zip(seq["p"], row["boxes"]):
            if p[0] in best:
                collisions += 1
            if p[0] not in best or best[p[0]][1] < box[-1]:
                best[p[0]] = (p, box[-1])
        seq["p"] = [b[0] for b in best.values()]
        converted = tracks([seq])[0]
        assert all(np.allclose(converted[n], [x, y]) for n, k, x, y in seq["p"])
        bridge += len(converted)
        for j in [0, 50, 100, 150, 200, int(np.ceil((6 + i % 6) * 12.5))]:
            v = h[i, j]
            if not np.isfinite(v).all():
                continue
            xy = T[i, ts[j] + 50]
            mat = camera(i, ts[j] / 25, xy[10])
            error = norm(warp(H(v), warp(mat, xy[:10])) - xy[:10])
            court.append(error.mean())
        j = int(np.ceil((6 + i % 6) * 12.5))
        if np.isfinite(h[i, j]).all():
            xy = T[i, ts[j] + 50]
            cuts.append(
                norm(
                    warp(H(h[i, j]), warp(camera(i, ts[j] / 25, xy[10]), xy[:10]))
                    - xy[:10]
                ).mean()
            )

    def reduce(a):
        v = a.sum(0)
        res = {}
        for name, k in [("new", 0), ("old", 5)]:
            n, vis, hit, err, ident = v[k : k + 5]
            res[name] = [hit / n, hit / vis, err / hit, ident / hit]
        return dict(method=res, torso=v[10] / v[11], ball=v[12] / v[13])

    data = np.array(records)
    out = dict(
        all=reduce(data),
        stress=reduce(data[::7]),
        cameraSuccess=np.isfinite(h[:, :, 0]).mean(),
        calibration=np.percentile(court, [50, 95]),
        cut=np.percentile(cuts, [50, 95]),
        cutN=len(cuts),
        n=len(court),
        v27=bridge,
        duplicates=collisions,
    )
    print(out)
    Path("evidence/diagnostics.json").write_text(
        json.dumps(out, default=lambda v: v.tolist())
    )


def verify():
    m = np.load(D / "groups.npz")
    rot = m["call"] == 3
    y = pair(np.load(D / "O.npy", mmap_mode="r")[:, grid + 50], m["ids"])
    a = json.load(open("evidence/results.json"))
    r = np.load(D / "rows.npz")
    assert len(a["arms"]) == 19
    for k, q in a["arms"].items():
        p = np.load(D / (k + ".npy"))
        e = norm(p - y)
        ok = e <= 5
        full = ok.all((1, 2))
        assert np.array_equal(full, r[k][:, 2])
        assert np.allclose(
            q["metrics"][:4],
            [full.mean(), ok.mean(), np.sqrt(np.mean(e**2)), full[rot].mean()],
        )
    print("All 19 reconstructed numerical panels match")


if __name__ == "__main__":
    verify()
    check()
