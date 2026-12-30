from bench15 import *
import train15, infer15

# Lightweight evaluator test with first seed and fresh controls
infer15.seeds = [17]
t.set_grad_enabled(False)
x, j, h = read14("valB")
x, j, h = x[:50], j[:50], h[:50]
q, X, rows = ingredients(x, j, None)
pol = fitroute(q, x, j, X, list(range(40)), list(range(40, 50)))
for arm in arms14:
    assert t.isfinite(route15(q, X, arm, pol[0])).all()
print("finite branches", len(arms14))
b = batch(observed(x, j, 0)[0], j, h)
for k in ["prior", "extended", "adapted", "geo"]:
    v = t.load(U / "valBctrl.pt")[k][: len(x)]
    print(k, float((q[k] - v).abs().max()))
