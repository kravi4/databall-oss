from run import *

T = np.load(R / "P.npy", mmap_mode="r")
e = []
for i in range(0, 1200, 40):
    z = np.load(R / f"pred{i}.npz")
    raw = np.stack([np.load(R / f"p{j}.npz")["a"] for j in batch(i)])
    ids = np.load(R / f"bound{i}.npz")["winner"]
    y = np.take_along_axis(T[i : i + 40, ts + 50, :10], ids.clip(0)[..., None], 2)
    points = [map_pixels(raw, z["cam" + k]) for k in ["integrated", "AB"]]
    sel = (ids >= 0) & np.isfinite(points[0][..., 0]) & np.isfinite(points[1][..., 0])
    e.append(np.stack([norm((x[..., 11:13] - y)[sel]) for x in points], 1))
e = np.concatenate(e, 0)
print(len(e), np.sqrt((e**2).mean(0)))
Path("evidence/matched.json").write_text(
    json.dumps(dict(n=len(e), feet=np.sqrt((e**2).mean(0)).tolist()))
)
