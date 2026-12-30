from results import *

z = np.load(W / "supplement.npz")
res = {k: agg(z[k]) for k in z.files}
res["paired"] = {
    k: paired(z["temporal"].mean(0), z[k].mean(0))
    for k in ["full", "ten", "eleven", "D"]
}
res["byseed"] = [agg(v[None]) for v in z["temporal"]]
res["unique"] = [
    int(z["temporal"][:, :, 4].any(0).sum()),
    int(z["temporal"][:, :, 4].all(0).sum()),
]
print(res)
dump("follow", res)
