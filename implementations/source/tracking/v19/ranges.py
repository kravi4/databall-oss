from fetch import *
import av
from fractions import Fraction

av.logging.set_level(av.logging.PANIC)


def locate(s):
    g = s["game_id"]
    n = int(s["bytes"])
    while (
        sum(l.startswith(g + " ") for l in (D / "heads").read_text().splitlines()) < 2
    ):
        time.sleep(1)
    jobs = []
    with av.open(
        str(D / (g + ".mp4")), options={"probesize": "2048", "analyzeduration": "1"}
    ) as f:
        v = f.streams.video[0]
        epoch = Fraction(f.start_time or 0, av.time_base)
        for c in json.load(open("inputs/manifest.json")):
            if c["game"] != g:
                continue
            t = epoch + c["offset"]
            f.seek(int((t - 0.3) / v.time_base), stream=v)
            lo = None
            for p in f.demux(v):
                if p.pos is None:
                    continue
                if lo is None:
                    lo = p.pos
                hi = p.pos + p.size
                if p.pts is not None and p.pts * v.time_base > t + 20.6:
                    break
            assert 0 < hi - lo < 40e6, (lo, hi)
            jobs.append((s, max(0, lo - 120000), min(n, hi + 200000), c["id"]))
    return jobs


def get(a):
    s, b, e, u = a
    for x in range(b, e, 4500000):
        fetch(s, x, min(e, x + 4500000))
    (D / (u + ".ready")).touch()


if __name__ == "__main__":
    with cf.ThreadPoolExecutor(16) as pool:
        pending = []
        for s in sources:
            jobs = locate(s)
            print("planned", s["game_id"], sum(j[2] - j[1] for j in jobs), flush=True)
            pending.extend([pool.submit(get, a) for a in jobs])
        for f in pending:
            f.result()
