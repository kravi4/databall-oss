from run import *
from percept import detect, render, frozen, flow

bank = np.load(os.environ["D26"] + "/N.npy", mmap_mode="r")


def fixture(i):
    W = dict(np.load(D / "weights.npz"))
    a = []
    v = []
    old = []
    prev = None
    for tick in times:
        data = render(bank[i, max(tick, 0)], i + 7000, tick / 25)
        obs, g, h, _ = detect(data, W)
        v.append(h if h is not None else [np.nan] * 3)
        if tick >= 0 and tick % 2 == 0:
            raw, _ = frozen(data)
            flow(raw, g, prev)
            flow(obs, g, prev)
            prev = g
            old.append(raw)
        a.append(obs)
    return a, v, old


o, v, old = map(np.stack, zip(*(fixture(i) for i in [1177, 1178])))
nets = loadnets(False)
pred = process(o, v, old, np.zeros((2, len(times), 2)), nets, bank[-2:, 0])
for k, p in pred[0].items():
    assert np.isfinite(p).all(), k
print(len(pred[0]), "arms finite")
