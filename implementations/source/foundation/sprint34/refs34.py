"""Privileged measurement after each batch. Never imported by estimator."""

from privileged import *
import zipfile


def inspect(i):
    raw = np.stack([np.load(R / f"p{j}.npz")["a"] for j in range(i, i + 30)])
    z = np.load(R / f"out{i}.npz")
    m = np.load(R / f"u{i}.npz")
    h, v, u = diagnostic(R, i)
    who = assignment(raw, u)
    match = who.clip(0)
    foot = np.take_along_axis(u, match[..., None], 2)
    crowded = (norm(u[:, :, :, None] - u[:, :, None, :]) < 18).sum(3) > 1
    rows = []
    for name, bits in [("visible", v), ("crowded", v & crowded)]:
        use = (who >= 0) & np.take_along_axis(bits, match, 2)
        for pt, dig in [(raw[..., 1:3], z["digit"]), (m["points"], m["digits"])]:
            dist = norm(pt - foot)[use]
            ok = (dig.argmax(-1) == who % 5)[use]
            rows.append(
                [
                    bits.sum(),
                    use.sum(),
                    dist.sum(),
                    (dist <= 2).sum(),
                    ok.sum(),
                    ((dist <= 2) & ok).sum(),
                ]
            )
    return np.array(rows)


if __name__ == "__main__":
    rows = []
    for i in range(0, 1200, 30):
        while not zipfile.is_zipfile(R / f"u{i}.npz"):
            time.sleep(5)
        audit(i)
        rows.append(inspect(i))
    z = np.sum(rows, axis=0)
    write("detection", dict(counts=z, summary=z[:, 2:] / z[:, [1, 0, 1, 0]]))
