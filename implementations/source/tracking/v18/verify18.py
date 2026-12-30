"""Independent checks of saved numeric artifacts and utility functions."""

from sensors import *
from state import Stream
from track18 import smooth
import pyarrow.parquet as pq


def rows(s):
    return list(csv.DictReader(open("results/" + s + ".csv")))


def check():
    assert len(list(Path("cache").glob("*.ocr"))) == 84
    assert len(list(Path("runs").glob("*.gz"))) == 84
    assert len(list(Path("parquet").rglob("*.parquet"))) == 84
    assert (
        hashlib.sha256(Path("baseline/predictions.json.gz").read_bytes()).hexdigest()
        == Path("baseline/seal.txt").read_text().strip()
    )
    state, obs = clock({"0": ["3:02"], "5": ["3:01"], "10": ["3:00"]})
    assert abs(state[10][0] - 180) < 1
    assert transform(np.eye(3), (3, 4)).tolist() == [3, 4]
    a = Stream()
    for i in range(3):
        a.step({"A1": [30 + i, 10]}, ["A1"])
    assert a.step({}, ["A1"])["A1"][3] == 1
    assert not a.step({}, [])
    tr = [dict(H2=[float(i), 8]) for i in range(6)]
    assert np.allclose(
        [r["H2"] for r in smooth(tr, [{"segment": 0}] * 6, 1)], [r["H2"] for r in tr]
    )
    d = read("fixture")
    held = hits = starts = total = pre = post = 0
    preds = 0
    for u, v in d["data"].items():
        p = Path("runs", u + ".gz")
        a = json.load(gzip.open(p))[0]["v18"]
        b = json.load(open("cache/" + u + ".json"))
        assert b["hash"] == read("native/" + u)["raw"]
        pre += b["pre"]
        post += b["post"]
        assert len(a) == 100 and b["pre"] > 0 and b["post"] > 0
        frames = [{}, {}]
        seen = {}
        for i, r in enumerate(a):
            f = {}
            for n, k, x, y in r["p"]:
                assert n not in f and 0 <= x <= 94 and 0 <= y <= 50
                if k in seen:
                    assert seen[k] == (n, r["segment"], i - 1)
                seen[k] = (n, r["segment"], i)
                f[n] = (k, x, y)
            assert max(Counter(n[0] for n in f).values(), default=0) <= 5
            frames.append(f)
        for j, l in enumerate(v["labels"]):
            if not l:
                continue
            total += len(l["true"])
            preds += len(frames[j])
            hits += sum(
                n in frames[j] and math.dist(frames[j][n][1:], xy) <= 5
                for n, xy in l["true"].items()
            )
        for s in d["spans"]:
            if s["hz"] != 5 or s["clip"] != u:
                continue
            for n in s["ids"]:
                path = [
                    frames[j][n][0]
                    if n in frames[j]
                    and math.dist(frames[j][n][1:], v["labels"][j]["true"][n]) <= 5
                    else None
                    for j in s["indices"]
                ]
                held += len(set(path)) == 1 and path[0] != None
                starts += path[0] != None
    z = next(r for r in rows("scores") if r["model"] == "v18" and r["group"] == "All")
    assert [held, starts, hits, preds, total] == [
        int(z[k]) for k in ("success", "started", "hits", "issued", "eligible")
    ]
    assert total == 68670 and int(z["spans"]) == 80 and len(rows("breaks")) == 160
    assert sum(
        pq.ParquetFile(p).metadata.num_rows for p in Path("parquet").rglob("*.parquet")
    ) == sum(int(r["rows"]) for r in rows("export"))
    print("verified", total, hits, held, starts, pre, post)


if __name__ == "__main__":
    check()
