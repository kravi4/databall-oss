from sensors import *
import sys


def render():
    q = {
        c["id"]: (np.load("obs/" + c["id"] + ".npz")["times"] + 1000 * c["offset"])
        .round(3)
        .tolist()
        for c in json.load(open("inputs/manifest.json"))
    }
    Path("annotate.html").write_text(
        Path("blind.html").read_text().replace("QUEUE", json.dumps(q)).replace("TASKS",json.dumps(list(csv.DictReader(open("results/annotation_queue.csv")))))
    )


def compare(a, b):
    def load(p):
        docs = json.load(open(p))
        assert len({r["reviewer"] for r in docs}) == 1 and all(
            r["stage"] == "independent" and r["version"] == 21 for r in docs
        )
        return docs[0]["reviewer"], {(r["clip"], r["frame"], r["slot"], r["kind"]): r for r in docs}

    x, A = load(a)
    y, B = load(b)
    assert x != y
    v = []
    t = []
    d = []
    j = []
    world = []
    h = read("priors")
    for k in sorted(A.keys() & B.keys()):
        l, r = A[k], B[k]
        v.append((l["visibility"], r["visibility"]))
        t.append(abs(l["ms"] - r["ms"]))
        if l["player"] and r["player"]:
            j.append(l["player"] != r["player"])
        if (
            l["points"]
            and r["points"]
            and k[3] in ["landmark", "foot", "ball"]
            and l["frame"] == r["frame"]
        ):
            p, q = [np.array(z["points"][0]) * [640, 360] for z in [l, r]]
            d.append(math.dist(p, q))
            M = h[k[0]][min(99, int((l["ms"] - int(k[0].split("_")[1]) * 1000) / 200))][
                "H"
            ]
            if M is not None and k[3] != "ball":
                world.append(math.dist(transform(M, p), transform(M, q)))
    if not v:
        raise ValueError("no shared slots")
    c, e = map(Counter, zip(*v))
    chance = sum(c[k] * e[k] for k in c) / len(v) ** 2
    print(
        "matched",
        len(v),
        "kappa",
        (
            (np.mean([i == j for i, j in v]) - chance) / (1 - chance)
            if chance < 1
            else None
        ),
        "ms,px,ft,identity disagreement",
        [np.mean(a) if a else None for a in [t, d, world, j]],
    )


if __name__ == "__main__":
    if len(sys.argv) > 1:
        compare(*sys.argv[1:])
    else:
        render()
