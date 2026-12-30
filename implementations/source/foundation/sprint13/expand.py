from paths import *


def library():
    return bank(t.cat([panel(0)[0], t.tensor(np.load(R / "rotation.npy"))]))


if __name__ == "__main__":
    lib = library()
    for i in range(5):
        x, j, _ = panel(i)
        pool = t.cat([lib, bank(x)]) if i == 1 else lib
        vals = [
            features(
                x[h], j[h], pool, h + (len(lib) if i == 1 else 0) if i < 2 else None
            )
            for h in t.arange(len(x)).split(125)
        ]
        t.save(list(map(t.cat, zip(*vals))), R / f"plus{i}.pt")
        print(i, flush=True)
