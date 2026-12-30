from model13 import *


def predict(i, s):
    cp = t.load(R / f"plushead{s}.pt")
    d = source(i, s)
    f, o, p, std, g, l, b, y, state = d
    out = {"temporal": b * g[:, None] + center, "nearest": p * g[:, None] + center}
    for v in (False, True):
        ds, h, _ = design13(d, cp[v])
        for arm in arms:
            if ("F" in arm) == v:
                pred = head(d, ds, arm, cp[arm])[0]
                out[arm] = pred * g[:, None] + center
    return out, h


if __name__ == "__main__":
    x, j, _ = panel(2)
    for s in seeds:
        q, h = predict(2, s)
        print(
            s,
            {
                k: np.round(np.array(agg(score(v, x, j)[None]))[[0, 4]], 3).tolist()
                for k, v in q.items()
            },
            flush=True,
        )
