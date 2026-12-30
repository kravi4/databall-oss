from links import *


def main():
    d = read("fixture")
    old = json.load(gzip.open("baseline/predictions.json.gz"))
    output = []
    clocks = {
        (r["clip"], int(r["i"])): r["clock"]
        for r in csv.DictReader(open("results/clocks.csv"))
    }
    for u in sorted(d["data"]):
        if not Path("runs/" + u + ".gz").exists():
            continue
        a = json.load(gzip.open("runs/" + u + ".gz"))[0]["v19"]
        b = json.load(gzip.open("runs/" + u + ".gz"))[0]["v18"]
        frames = []

        def ps(seq, i):
            return {n: [round(x, 2), round(y, 2), k] for n, k, x, y in seq[i]["p"]}

        for i, r in enumerate(a):
            l = d["data"][u]["labels"][i + 2] if i < 98 else None
            frames.append(
                dict(
                    ref=l["true"] if l else {},
                    ball=l["ball"] if l else None,
                    estimate=r["b"],
                    src=r["source"],
                    vis=r["visibility"],
                    clock=clocks.get((u, i)),
                    v19=ps(a, i),
                    v18=ps(b, i),
                    **{k: ps(old[k][u], i) for k in ["v14", "v15", "v16", "v17"]},
                )
            )
        output.append(
            dict(
                clip=u,
                frames=frames,
                spans=[s for s in d["spans"] if s["clip"] == u and s["hz"] == 5],
            )
        )
    Path("review.html").write_text(
        Path("viewer.html")
        .read_text()
        .replace("PAYLOAD", json.dumps(output, separators=(",", ":")))
    )


if __name__ == "__main__":
    main()
