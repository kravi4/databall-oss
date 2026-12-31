"""Validate new Study 042 panels before passing them to the original jobs."""

import hashlib
import numpy as np

SIZES = (7200, 1800, 1200, 1200, 600)
EXTRA = {"rotation.npy": 3600, "adapt.npy": 3600, "repeat.npy": 1200}
FILES = [f"p{i}.npz" for i in range(5)] + list(EXTRA)


def tracks(x, n, seen):
    if x.shape != (n, 40, 11, 2) or x.dtype != np.float32 or not np.isfinite(x).all():
        raise ValueError("invalid arena coordinates")
    for play in x:
        for t in play.transpose(1, 0, 2):
            h = hashlib.sha256(t.tobytes()).digest()
            if h in seen:
                raise ValueError("repeated arena trajectory")
            seen.add(h)


def supply(src, dest, seen):
    for i, n in enumerate(SIZES):
        f = f"p{i}.npz"
        with np.load(src / f, allow_pickle=False) as a:
            x, state, marks = a["x"], a["state"], a["marks"]
            tracks(x, n, seen)
            if state.shape != (n, 40, 6) or not np.isin(state, [0, 1]).all():
                raise ValueError("six binary tactical states required")
            if (
                marks.shape != (n, 40, 5)
                or marks.dtype.kind not in "iu"
                or not np.isin(marks, range(6)).all()
            ):
                raise ValueError("invalid arena assignment")
            np.savez(dest / f, x=x, state=state, marks=marks, seed=np.arange(n))
    for file, n in EXTRA.items():
        x = np.load(src / file, allow_pickle=False)
        tracks(x, n, seen)
        np.save(dest / file, x)
