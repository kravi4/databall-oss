from oracle import *

if __name__ == "__main__":
    nets = loadnets(False)
    for i in range(0, 1200, 40):
        pred, hist, winner = compare(i, nets)
        assert all(np.isfinite(q).all() for q in pred.values())
        np.savez(R / f"bound{i}", **pred, hist=hist, winner=winner)
        print("saved", i, flush=True)
