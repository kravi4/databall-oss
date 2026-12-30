from controls import *
import follow, assignment

assert W == R
x, j, _ = panel(0)
z = np.load(R / "p0.npz")
np.savez(R / "d0", x=x, seeds=z["seed"], marks=z["marks"])
assignment.fit()
d = prep(True, "repair")
dump("refit", [fit(full, s, d, full) for s in seeds])
follow.train()
