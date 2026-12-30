from route import *
import longfit

out = {}
for n, l in tests + [("follow", 0)]:
    x, j, _ = read14(n)
    y, m = observed(x, j, l)
    z = clean(y, m) if l else y
    orig = t.load(T / f"case{n}{l}.pt")
    a = 0.5 * (longfit.expert(z, j) + orig["local"])
    b = 0.5 * a + 0.25 * shift(a, -1) + 0.25 * shift(a, 1)
    cand = clip(snap(b, z, j))
    raw = score(cand, x, j)
    key = n + str(l) if n != "follow" else n
    ref = np.load(T / f"stats{key}.npz")
    if n == "follow":
        assert np.allclose(raw, ref["candidate"])
    np.save(T / f"port{key}", cand.numpy())
    out[key] = [agg(raw[None]), paired(raw, ref["final"])]
    print(key, out[key][0][:5], flush=True)
dump("portable", out)
