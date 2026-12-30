"""Build the Sprint 35 paired forecast contract without historical infrastructure."""

import hashlib
import json
import numpy as np

N = 1200
GRID = np.arange(3, 401, 10)
SHAPES = dict(
    truth=(40, 11, 2),
    ids=(2,),
    visible=(201, 10),
    ball=(201, 2),
    camF=(201, 9),
    camBC=(201, 9),
    driftF=(201,),
    driftBC=(201,),
    Sprint33=(40, 10, 2),
    BCD=(40, 10, 2),
    Full=(40, 10, 2),
    radius33=(40, 10),
    radius=(40, 10),
)


def fixture():
    rng = np.random.default_rng(7035)
    data = {}
    t = np.linspace(0, 2 * np.pi, 40)[None, :, None, None]
    center = rng.uniform([54, 10], [86, 40], (N, 1, 11, 2))
    truth = (center + 5 * np.sin(t + rng.uniform(0, 6, (N, 1, 11, 2)))).astype("f")
    data["truth"] = truth
    data["ids"] = np.argsort(rng.random((N, 10)), axis=1)[:, :2]
    visible = rng.random((N, 201, 10)) > 0.2
    visible[::3, 20:60, 0] = False
    data["visible"] = visible
    data["ball"] = (
        (truth[:, np.rint(np.linspace(0, 39, 201)).astype(int), 10] - [70.5, 25])
        / [23.5, 25]
        * 240
        + [240, 144]
    ).astype("f")
    for k in ["F", "BC"]:
        camera = np.zeros((N, 201, 9), "f")
        camera[:, :, 0] = camera[:, :, 4] = 1
        camera[:, :, 2] = rng.normal(0, 0.07, (N, 201))
        data["cam" + k] = camera
        data["drift" + k] = abs(camera[:, :, 2]) * 23.5
    for k, scale in [("Full", 1.35), ("BCD", 1.55), ("Sprint33", 1.6)]:
        data[k] = truth[:, :, :10] + rng.normal(0, scale, (N, 40, 10, 2)).astype("f")
    data["radius"] = np.full((N, 40, 10), 3.3, "f")
    data["radius33"] = np.full((N, 40, 10), 4.0, "f")
    return data


def validate(data):
    if set(data) != set(SHAPES):
        raise ValueError("unexpected 070 keys")
    for k, s in SHAPES.items():
        v = data[k]
        if v.shape != (N, *s) or v.dtype.kind not in "biuf" or not np.isfinite(v).all():
            raise ValueError(k)
    p = data["ids"]
    if (
        p.dtype.kind not in "iu"
        or p.min() < 0
        or p.max() > 9
        or (p[:, 0] == p[:, 1]).any()
    ):
        raise ValueError("invalid pair")
    if not np.isin(data["visible"], [0, 1]).all():
        raise ValueError("visibility")
    if any(data[k].min() < 0 for k in ("radius", "radius33", "driftF", "driftBC")):
        raise ValueError("negative uncertainty")
    seen = np.where(data["visible"], np.arange(201)[None, :, None], -1)
    if (np.arange(201)[None, :, None] - np.maximum.accumulate(seen, axis=1)).max() < 25:
        raise ValueError("missing long-gap stratum")
    if len({row.tobytes() for row in data["truth"]}) != N:
        raise ValueError("duplicate reference")


def write(work, file):
    if file:
        with np.load(file, allow_pickle=False) as z:
            data = {k: z[k] for k in z.files}
    else:
        data = fixture()
        np.savez(work / "070.npz", **data)
    validate(data)
    root = work / "var/foundation34"
    root.mkdir(parents=True)
    e = work / "foundation/sprint34/evidence"
    e.mkdir(parents=True)
    # Unused frames are explicitly missing. stress.py reads only GRID + 50.
    a = np.lib.format.open_memmap(
        root / "U.npy", mode="w+", dtype=data["truth"].dtype, shape=(N, 451, 11, 2)
    )
    a[:] = np.nan
    a[:, GRID + 50] = data["truth"]
    del a
    np.savez(root / "groups.npz", grid=GRID, ids=data["ids"])
    np.savez(root / "drift.npz", F=data["driftF"], BC=data["driftBC"])
    for i in range(N):
        np.savez(root / f"t{i}.npz", visible=data["visible"][i])
        a = np.zeros((201, 1, 16), data["ball"].dtype)
        a[:, 0, 14:16] = data["ball"][i]
        np.savez(root / f"p{i}.npz", a=a)
    for i in range(0, N, 30):
        s = slice(i, i + 30)
        np.savez(
            root / f"new{i}.npz", Full=data["Sprint33"][s], radius=data["radius33"][s]
        )
        np.savez(root / f"out{i}.npz", camF=data["camF"][s])
        np.savez(
            root / f"u{i}.npz",
            **{k: data[k][s] for k in ("BCD", "Full", "radius", "camBC")},
        )
    hashes = {}
    for p in sorted(root.iterdir()):
        with p.open("rb") as stream:
            hashes[p.name] = hashlib.file_digest(stream, "sha256").hexdigest()
    (root / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in hashes.items()))
    for key, prefix in [
        ("predictions", "new"),
        ("u_forecasts", "u"),
        ("outputs", "out"),
    ]:
        (e / (key + ".json")).write_text(
            json.dumps({k: v for k, v in hashes.items() if k.startswith(prefix)})
        )
    expected = {}
    for key in ["Full", "BCD", "Sprint33"]:
        d = np.linalg.norm(data[key] - data["truth"][:, :, :10], axis=-1)
        ok = (d <= 5).all(1)
        expected[key] = {
            "success": int(np.take_along_axis(ok, data["ids"], 1).all(1).sum())
        }
    (e / "results.json").write_text(json.dumps(expected))
