import arena, adaptarena
from arena import *
import multiprocessing as mp

R = Path(os.environ["R"])
if __name__ == "__main__":
    tracks = set()
    for p in [*[R / f"p{i}.npz" for i in range(5)], R / "rotation.npy"]:
        z = np.load(p)
        x = z if p.suffix == ".npy" else z["x"]
        tracks.update(
            hashlib.sha256(a.tobytes()).digest()
            for a in x.transpose(0, 2, 1, 3).reshape(-1, 40, 2)
        )
    with mp.get_context("spawn").Pool(4) as pool:
        for name, mod, seed, n in [
            ("adapt", adaptarena, 7700000, 3600),
            ("repeat", arena, 8100000, 1200),
        ]:
            cfg = [
                c + (0,)
                for c in mod.families[0 if name == "adapt" else 2]
                if c[-1] == (4 if name == "adapt" else 6)
            ]
            cases = pool.map(
                mod.worker, [(seed + i, cfg[i % 8]) for i in range(n)], chunksize=10
            )
            x = np.stack([a[0] for a in cases])
            for a in x.transpose(0, 2, 1, 3).reshape(-1, 40, 2):
                key = hashlib.sha256(a.tobytes()).digest()
                assert key not in tracks
                tracks.add(key)
            np.save(R / name, x)
            print(name, len(x), sum(a[3] for a in cases), len(tracks), flush=True)
