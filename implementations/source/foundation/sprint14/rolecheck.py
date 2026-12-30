from expert import *

for name in ["val", "valB"]:
    x, j, h = read14(name)
    for level in (0, 1):
        y, m = observed(x, j, level)
        y = clean(y, m) if level else y
        vals = t.load(T / f"case{name}{level}.pt")
        a = expert(y, j)
        for k, q in [
            ("role", a),
            ("mix", 0.5 * (a + vals["local"])),
            ("base", vals["final"]),
            ("snap", clip(snap(0.5 * (a + vals["local"]), y, j))),
        ]:
            print(
                name, level, k, np.round(np.array(agg(score(q, x, j)[None]))[[0, 4]], 3)
            )
