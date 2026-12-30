from score import *

z = np.load(O / "2.npz")
x = z["x"]
y = z["observed"][0]
m = np.isnan(y[..., 0])
absent = m.all(1)[:, None, :]
p = np.load(O / "pred20.npz")["JEPA"]
a = np.stack(list(map(anchor, y)))
out = {}
for k, arr in [("JEPA", p), ("anchor", a[None])]:
    e = ((arr - x) ** 2).sum(-1)
    out[k] = {}
    for label, mask in [
        ("absent", m & absent),
        ("partial", m & ~absent),
        ("all", m),
        ("partialPlayer", m & ~absent & (np.arange(11) < 10)),
    ]:
        out[k][label] = dict(
            n=int(mask.sum()),
            rmse=float(
                np.sqrt(
                    np.mean(
                        [u[v].mean() for s in e for u, v in zip(s, mask) if v.any()]
                    )
                )
            ),
            share=float(e[:, mask].sum() / e[:, m].sum()),
        )
for f in (0, 1):
    a0 = z["observed"][f, 0]
    h = np.isnan(a0[..., 0])
    altered = x[0].copy()
    altered[h] = -777
    assert np.array_equal(observe(altered, h, f), a0, equal_nan=True)
    assert np.array_equal(anchor(observe(altered, h, f)), anchor(a0))
    if f:
        assert h[30:].all() and not h[:30].any()
line = np.zeros((40, 11, 2))
line[:, :, 0] = np.arange(40)[:, None]
line[10:15] = np.nan
c = controls(line, False)
for k in ("linear", "velocity"):
    assert np.allclose(c[k][10:15, 0, 0], np.arange(10, 15))
assert all(np.isfinite(v).all() for v in c.values())
assert (
    len({tuple(row) for i in range(3) for row in np.load(O / f"{i}.npz")["config"]})
    == 8
)
runs = json.loads(Path("evidence/training.json").read_text())
assert len(runs) == 9 and all(len(w["log"]) == 96 and not w["collapse"] for w in runs)
for w in runs:
    state = t.load(O / f"{w['kind']}{w['seed']}.pt")
    model = Net()
    model.load_state_dict(state["model"])
    opt = t.optim.AdamW(model.parameters())
    opt.load_state_dict(state["optimizer"])
    assert state["epoch"] == 4
    assert all(s["step"] == 96 for s in opt.state.values())
print(json.dumps(out, indent=2))
