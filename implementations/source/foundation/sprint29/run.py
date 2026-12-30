from model import *
from panel import sha
import multiprocessing as mp, subprocess

letters = "ABCDEF"
arms = list(
    dict.fromkeys(
        ["live", "integrated", "hybrid", *letters]
        + [letters[:j] for j in range(2, 7)]
        + [letters.replace(x, "") for x in letters]
    )
)


def batch(i):
    return range(i, i + 40)


def boot():
    global nets
    nets = loadnets(False)


def execute(i):
    # no roster selection, truth or hidden state in visual model call
    while not all((R / f"v{j}.npy").exists() for j in batch(i)):
        time.sleep(2)
    p = [dict(np.load(R / f"p{j}.npz")) for j in batch(i)]
    a, v = [np.stack([q[k] for q in p]) for k in ("a", "v")]
    f = np.stack([np.load(R / f"v{j}.npy") for j in batch(i)])
    out, m, h = infer(a, v, f, nets, arms)
    if i == 0:
        b = a[:2].copy()
        b[:, 100:] = np.nan
        w = v[:2].copy()
        w[:, 100:] = np.nan
        alt = infer(b, w, f[:2], nets, ["live"])[0]["live"]
        assert np.allclose(alt[:, :20], out["live"][:2, :20])
    np.savez(R / f"pred{i}", **out, **{"cam" + k: x for k, x in h.items()})
    print("predicted", i, flush=True)
    return m


if __name__ == "__main__":
    for k in ["vision", "lock"]:
        subprocess.run(
            ["shasum", "-a", "256", "-c", "evidence/" + k + ".sha256"], check=True
        )
    for k, v in json.load(open("evidence/seal.json")).items():
        assert sha(R / k if k.endswith(("npy", "npz")) else Path(k)) == v
    (R / "opened").touch(exist_ok=False)
    with mp.get_context("spawn").Pool(2, initializer=boot) as pool:
        rs = pool.map(execute, range(0, 1200, 40), chunksize=1)
    Path("evidence/runtime.json").write_text(
        json.dumps({k: np.sum([a[k] for a in rs], 0).tolist() for k in rs[0]})
    )
    Path("evidence/predictions.json").write_text(
        json.dumps({f.name: sha(f) for f in sorted(R.glob("pred*.npz"))})
    )
