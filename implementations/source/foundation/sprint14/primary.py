import sys, os, multiprocessing as mp

sys.path.insert(0, "../sprint13")
import arena, adaptarena, numpy as np
from pathlib import Path

T = Path(os.environ["T"])
if __name__ == "__main__":
    with mp.get_context("spawn").Pool(4) as pool:
        for name, mod, base, n, style, hard in [
            ("fit", adaptarena, 11000000, 4200, 4, 0),
            ("val", arena, 12000000, 600, 5, 0),
            ("original", arena, 13000000, 1200, 6, 0),
            ("hard", arena, 14000000, 400, 6, 1),
        ]:
            cfg = [
                c + (hard,) for family in mod.families for c in family if c[-1] == style
            ]
            cases = pool.map(
                mod.worker, [(base + i, cfg[i % 8]) for i in range(n)], chunksize=12
            )
            x = np.stack([c[0] for c in cases])
            assert np.array_equal(x[0], mod.worker((base, cfg[0]))[0])
            print(name, len(x), sum(c[3] for c in cases), flush=True)
            np.save(T / name, x)
