from arena import *
import time

sys.path.insert(0, "../sprint30")
from bounds import inverse, pair
import reconstruct as old
import geometry as geo

Q = Path(os.environ["D30"])


def read(folder, i):
    return np.stack([np.load(folder / f"p{j}.npz")["a"] for j in range(i, i + 30)])


def diagnostic(folder, i):
    g = [dict(np.load(folder / f"t{j}.npz")) for j in range(i, i + 30)]
    return [np.stack([q[k] for q in g]) for k in ("h", "visible", "uv")]


def decode(a):
    prop = old.proposals(a, old.cues(a))
    x, w = old.gather(prop, old.viterbi(*prop), 201)
    return old.bridge(x, w, 201, True, True)[0].astype("f")


def write(k, obj):
    Path("evidence/" + k + ".json").write_text(
        json.dumps(obj, default=lambda x: x.tolist(), allow_nan=False, indent=1)
    )
