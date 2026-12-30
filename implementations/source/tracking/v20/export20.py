from sensors import *
import pyarrow as pa, pyarrow.parquet as pq


def main():
    clips = json.load(open("inputs/manifest.json"))
    pri = read("priors")
    ctx = read("context")
    root = Path("parquet")
    root.mkdir(exist_ok=True)
    clocks = []
    meta = []
    manual = []
    coords = {
        "center": (47, 25),
        "left_foul_far": (19, 17),
        "left_foul_near": (19, 33),
        "right_foul_far": (75, 17),
        "right_foul_near": (75, 33),
    }
    for c in clips:
        u = c["id"]
        p = Path("runs/" + u + ".gz")
        oc = Path("cache/" + u + ".ocr")
        if not (p.exists() and oc.exists()):
            continue
        v = json.load(gzip.open(p))[0]["v20"]
        obs = json.load(open(oc))
        state, raw = clock(obs)
        quality = sum(abs(state[i][0] - r) <= 1 for i, r in raw.items() if 0 <= i < 100)
        use = quality >= 4
        cache = {
            int(k): a
            for k, a in json.load(open("cache/" + u + ".json"))["data"].items()
        }
        h, alt, before = geometry(pri[u], cache)
        for r in csv.DictReader(open("inputs/manual.csv")):
            if r["clip"] != u:
                continue
            i = int(r["index"])
            x, y = float(r["x"]), float(r["y"])
            if u.startswith("00225"):
                x *= 640 / 856
                y *= 360 / 480
            if i in h:
                point = transform(h[i], (x, y))
                target = coords[r["landmark"]]
                manual.append(
                    dict(
                        clip=u,
                        i=i,
                        original=math.dist(point, target),
                        refined=math.dist(refine(point, h[i], alt.get(i)), target),
                        ocr_diff=abs(state[i][0] - float(r["seconds"])) if use else "",
                    )
                )
        batch = []
        prev = {}
        for i, r in enumerate(v):
            stamp = round((c["offset"] + cache[i]["t"]) * 1000)
            clockms = round(state[i][0] * 1000) if use else None
            clocks.append(
                dict(
                    clip=u,
                    i=i,
                    ms=stamp,
                    clock=clockms,
                    raw=raw.get(i),
                    running=state[i][1] if use else None,
                )
            )
            row = {n: (k, x, y) for n, k, x, y in r["p"]}
            if r["b"]:
                row["ball"] = ("ball", *r["b"])
            now = {}
            for n in sorted(set(ctx[u][i]["line"]) | set(row) | {"ball"}):
                k, x, y = row.get(n, (None, None, None))
                vx = vy = ax = ay = None
                if k is not None:
                    if n in prev and prev[n][0] == k and prev[n][1] == r["segment"]:
                        _, _, px, py, t, a, b = prev[n]
                        dt = (stamp - t) / 1000
                        vx = (x - px) / dt
                        vy = (y - py) / dt
                        if a is not None:
                            ax = (vx - a) / dt
                            ay = (vy - b) / dt
                    now[n] = k, r["segment"], x, y, stamp, vx, vy
                batch.append(
                    dict(
                        game_id=c["game"],
                        clip=u,
                        period=c["q"],
                        frame=i,
                        video_ms=stamp,
                        game_clock_ms=clockms,
                        pts=cache[i]["pts"],
                        segment=str(r["segment"]),
                        entity="ball" if n == "ball" else "player",
                        jersey=n,
                        track_id=k,
                        x_ft=x,
                        y_ft=y,
                        z_ft=None,
                        vx=vx,
                        vy=vy,
                        ax=ax,
                        ay=ay,
                        visibility=r["visibility"].get(n, "unknown"),
                        source=(
                            r["ball_source"]
                            if n == "ball"
                            else r["source"].get(n, "unavailable")
                        ),
                        version="v20",
                        identity_score=r["risk"].get(n,[None]*3)[0],
                        proposal_support=r["risk"].get(n,[None]*3)[1],
                        optical_gate=r["risk"].get(n,[None]*3)[2],
                        covariance_xx=None, covariance_xy=None,covariance_yy=None,
                    )
                )
            prev = now
        dest = root / ("game=" + c["game"])
        dest.mkdir(exist_ok=True)
        pq.write_table(
            pa.Table.from_pylist(batch), dest / (u + ".parquet"), compression="zstd"
        )
        meta.append(
            dict(
                clip=u,
                rows=len(batch),
                clock_support=quality,
                accepted=int(use),
                maps=len(alt),
                pre=len(before),
            )
        )
    dump("export", meta)
    dump("clocks", clocks)
    dump("geometry", manual)


if __name__ == "__main__":
    main()
