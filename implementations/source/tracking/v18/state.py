"""Streaming state filter on supplied court detections and optional fixed-interval smoother."""

from sensors import *


class Stream:
    def __init__(self):
        self.states = {}
        self.count = 0

    def step(self, points, names, dt=0.2, delay=6):
        self.count += 1
        F = np.eye(4)
        F[0, 2] = F[1, 3] = dt
        F[2, 2] = F[3, 3] = 0.94
        Q = np.diag([0.15, 0.15, 7, 7]) * (dt / 0.2)
        H = np.eye(2, 4)
        out = {}
        for n in sorted(set(names)):
            old = self.states.get(n)
            z = points.get(n)
            if old is None and z is None:
                continue
            if old is not None:
                x, P, k, a, age = old
                xp = F @ x
                pp = F @ P @ F.T + Q
                if z is not None and math.dist(z, xp[:2]) > 7:
                    old = None
            if old is None:
                xp = np.r_[z, 0.0, 0.0]
                pp = np.diag([2.0, 2.0, 120.0, 120.0])
                k = f"{n}/{self.count}"
                a = 0
                age = 0
            if z is not None:
                r = np.eye(2) * 1.5
                K = pp @ H.T @ np.linalg.inv(H @ pp @ H.T + r)
                x = xp + K @ (z - xp[:2])
                T = np.eye(4) - K @ H
                P = T @ pp @ T.T + K @ r @ K.T
                a = 0
                age += 1
            else:
                x, P = xp, pp
                a += 1
                if (
                    a > delay
                    or age < 3
                    or not valid(x[:2])
                    or any(math.dist(x[:2], q) < 1.4 for q in points.values())
                ):
                    continue
            out[n] = (x, P, k, a, age)
        self.states = out
        return out


def reconstruct(seq, ctx, mode):
    frames = []
    st = Stream()
    for i, r in enumerate(seq):
        pts = {n: [x, y] for n, k, x, y in r["p"]}
        a = st.step(pts, ctx[i]["line"])
        frames.append(
            dict(
                segment=r["segment"],
                p=[[n, k, *x[:2]] for n, (x, P, k, g, l) in a.items()],
                var={n: P[0, 0] for n, (x, P, k, g, l) in a.items()},
                missing=[n for n, (_, _, _, g, _) in a.items() if g],
            )
        )
    return frames


def main():
    ctx = read("context")
    Path("forecast").mkdir(exist_ok=True)
    for p in sorted(Path("runs").glob("*.gz")):
        dest = Path("forecast", p.name)
        if dest.exists():
            continue
        a = json.load(gzip.open(p))[0]
        r = reconstruct(a["v18"], ctx[p.stem], None)
        dest.write_bytes(
            gzip.compress(json.dumps(r, separators=(",", ":")).encode(), mtime=0)
        )


if __name__ == "__main__":
    main()
