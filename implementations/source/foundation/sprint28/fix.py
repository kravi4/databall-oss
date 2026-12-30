from prepare import *
import original

if __name__ == "__main__":
    T = np.load(O / "O.npy", mmap_mode="r")
    bad = []
    for i in range(1200):
        x = T[i, query + 50]
        h, u = geometry(x, i)
        a, b = original.geometry(x, i)
        assert np.max(abs(h - a)) < 0.0001
        if not np.array_equal(u, b):
            bad.append(i)
    print(bad, flush=True)
    Path("evidence/corrections.json").write_text(json.dumps(bad))
    with Pool(5) as pool:
        pool.map(batch, list(range(112, 150)) + [i for i in bad if not 112 <= i < 150])
