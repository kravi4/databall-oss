"""Sealed T predictions. No reads of provider or T labels."""

from recover33 import *


def run33(i):
    # Read only completed frozen predictions.
    path = R / f"out{i}.npz"
    while True:
        if path.exists():
            import zipfile

            if zipfile.is_zipfile(path):
                break
        time.sleep(3)
    start = time.process_time()
    prep(i, R)
    z = dict(np.load(R / f"test{i}.npz"))
    t = time.process_time()
    res = predict33(z)
    after = time.process_time()
    a = np.stack([np.load(R / f"p{j}.npz")["a"] for j in range(i, i + 30)])
    h = np.stack([np.load(R / f"geo{j}.npz")["h"] for j in range(i, i + 30)])
    res["Causal"] = causal(a, np.load(path)["digit"], h)
    np.savez(R / f"new{i}", **res)
    return [t - start, after - t, time.process_time() - after]


if __name__ == "__main__":
    subprocess.run(["shasum", "-a", "256", "-c", "evidence/base.sha256"], check=True)
    (R / "baseline").touch(exist_ok=False)
    logs = [run33(i) for i in range(0, 1200, 30)]
    write("runtime33", dict(zip(["link", "route", "causal"], np.sum(logs, 0))))
    write("outputs", {p.name: sha(p) for p in sorted(R.glob("new*.npz"))})
