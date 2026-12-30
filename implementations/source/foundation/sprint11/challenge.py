from report import *

with t.no_grad():
    x, j = read(2)
    y, m = view(x, j, "0")
    b = anchor(y, m)
    r = t.arange(len(x))
    out = {}
    for offset in [0, 1]:
        peer = ((j + 5) % 10) // 5 * 5 + (j + offset) % 5
        p = y.clone()
        p[r, :, j] = at(y, peer)
        out["copy" + str(offset)] = summarize(metrics(p, x, m)[None])
        a, q, w = features(y, m, b, j)
        a[:, :, 40:42] = (at(b, peer) - q) / 30
        for k in ["D", "ABCDEF"]:
            values = []
            for s in seeds:
                net = load(k, s)
                mu, _, _, lg, _ = net(a, q)
                p[r, :, j] = (mu * lg.softmax(1)[:, None, :, None]).sum(2)
                values.append(metrics(p, x, m))
            out[k + str(offset)] = summarize(np.stack(values))
    raw = np.load(W / "scores2_0.npz")["ABCDEF"]
    out["unique_any"] = int(raw[:, :, 4].any(0).sum())
    out["unique_all"] = int(raw[:, :, 4].all(0).sum())
    out["slices"] = {str(k): summarize(raw[:, k::4]) for k in range(4)}
    print(out)
    dump("challenge", out)
