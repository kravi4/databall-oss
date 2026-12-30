import sys, os, time, json, copy
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "sprint10"))
from pilot import Net, t, nn, np, diagnostics, seeds

W = Path(os.environ["W"])
old = W.parent / "foundation10"


def read(i):
    z = np.load(W / f"d{i}.npz")
    return (
        t.tensor(z["x"]),
        t.randperm(len(z["seeds"]), generator=t.Generator().manual_seed(910 + i)) % 10,
    )


def view(x, j, mode):
    n = len(x)
    r = t.arange(n)
    i = t.arange(40)[None, :, None]
    who = t.arange(11)[None, None, :] == j[:, None, None]
    if mode == "future":
        m = (i >= 30).expand(n, 40, 11)
    elif mode == "mixed":
        m = who.expand(n, 40, 11).clone()
        m[r, 12:22, (j + 1) % 10] = True
        m[:, 15:18, 5:9] = True
    elif mode == "train":
        level = (r // 10) % 5
        m = who & (i >= t.tensor([30, 20, 10, 5, 0])[level, None, None])
        m[r[level == 2], 13:17, :3] = True
        m[r[level == 3], 16:20, 6:9] = True
        m[r % 11 == 0, 30:] = True
    elif mode == "trainEasy":
        m = who & (i >= 30)
    else:
        m = who & (i >= int(mode))
    y = x.masked_fill(m[..., None], 0)
    if mode in ("train", "mixed"):
        ix = (level == 3) if mode == "train" else (r >= 0)
        flip = y[ix, 22:25, 1:3].flip(2)
        ma = m[ix, 22:25, 1:3]
        y[ix, 22:25, 1:3] = flip.masked_fill((ma | ma.flip(2))[..., None], 0)
        m[ix, 22:25, 1:3] = ma | ma.flip(2)
    return y, m


def anchor(y, m, train=False):
    i = t.arange(40)[None, :, None]
    l = t.where(m, -1, i).cummax(1).values
    h = t.where(m, 40, i).flip(1).cummin(1).values.flip(1)

    def get(k):
        return y.gather(1, k.clamp(0, 39)[..., None].expand_as(y))

    a = get(l)
    b = get(h)
    avg = y.sum(2, keepdim=True) / (~m).sum(2, keepdim=True).clamp_min(1)[..., None]
    if not train:
        avg = t.where(m.all(2, keepdim=True)[..., None], t.tensor([47.0, 25.0]), avg)
    u = t.where(
        (l < 0)[..., None],
        b,
        t.where(
            (h >= 40)[..., None],
            a,
            a + (b - a) * ((i - l) / (h - l).clamp_min(1))[..., None],
        ),
    )
    return t.where(((l < 0) & (h >= 40))[..., None], avg, u)


def dump(k, data):
    Path("evidence/" + k + ".json").write_text(json.dumps(data, indent=1))
