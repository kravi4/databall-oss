"""U inference after lock. Wait for fixed control batches. No labels."""

from joint34 import *
import zipfile


def batch(i):
    while not zipfile.is_zipfile(R / f"new{i}.npz"):
        time.sleep(3)
    t = time.process_time()
    a, d, h, p, r, b, c, bc, cuts, x, q = segment(R, i)
    control = np.load(R / f"new{i}.npz")
    oldz = dict(np.load(R / f"test{i}.npz"))
    local = mixture(oldz, oldz["bank"][1], [0.85, 0.35])[0]
    data = dict(
        Local=local, camB=b, camC=c, camBC=bc, cuts=cuts, points=x[..., 1:3], digits=q
    )
    main = paths(x, q, bc)
    full, sd, changed = joint34(main, p)
    groupid = group(main[2])
    factor = np.array(json.load(open("evidence/calibrated.json"))["scale"])
    data.update(
        Full=full,
        BCD=main[0],
        radius=factor[groupid] * sd,
        changed=changed,
        group=groupid,
        uncalibrated=1.4704573521778217 * sd,
    )
    first = time.process_time()
    for name, position, digit, cam in [
        ("B", a, d, b),
        ("C", a, d, c),
        ("BC", a, d, bc),
        ("D", x, q, h),
        ("BD", x, q, b),
        ("CD", x, q, c),
    ]:
        pack = paths(position, digit, cam)
        data[name] = pack[0]
        if len(name) == 2:
            data[name + "E"] = joint34(pack, p)[0]
    base = (
        local,
        oldz["near"] * 0.12 + 0.4,
        oldz,
        oldz["bank"][1],
        oldz["anchors"],
        oldz["mass"],
    )
    data["E"] = joint34(base, p)[0]
    data["options"] = np.stack([p, main[0], *main[2]["modes"], main[3]])
    assert all(np.isfinite(v).all() for k, v in data.items() if k != "points")
    np.savez(R / f"u{i}", **data)
    print(i, flush=True)
    return [first - t, time.process_time() - first]


if __name__ == "__main__":
    subprocess.run(["shasum", "-a", "256", "-c", "evidence/lock.sha256"], check=True)
    (R / "locked").touch(exist_ok=False)
    m = [batch(i) for i in range(0, 1200, 30)]
    write("runtime34", dict(zip(["candidate", "ablations"], np.sum(m, axis=0))))
    write("u_forecasts", {p.name: sha(p) for p in R.glob("u[0-9]*.npz")})
