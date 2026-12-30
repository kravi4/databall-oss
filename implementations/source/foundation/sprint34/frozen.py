"""Cache the sealed Sprint 32 predictions before learning. No U diagnostic reads."""

from compare32 import *

if __name__ == "__main__":
    for k, h in json.load(open("evidence/seal.json")).items():
        assert sha(R / k if k.endswith(("npy", "npz")) else Path(k)) == h
    (R / "frozen-start").touch(exist_ok=False)
    with Pool(2) as pool:
        logs = pool.map(run, range(0, 1200, 30), chunksize=1)
    write("runtime", {k: sum(d[k] for d in logs) for k in logs[0]})
    write("predictions", {f.name: sha(f) for f in sorted(R.glob("out*.npz"))})
