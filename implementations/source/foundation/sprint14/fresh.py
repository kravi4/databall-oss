from primary import *

if __name__ == "__main__":
    with mp.get_context("spawn").Pool(4) as pool:
        cases = pool.map(
            arena.worker,
            [(17000000 + i, arena.families[2][i % 8] + (0,)) for i in range(1200)],
            chunksize=12,
        )
        np.save(T / "follow", np.stack([c[0] for c in cases]))
        print(len(cases), sum(c[3] for c in cases))
