import zipfile, json, gzip, os, numpy as np
from pathlib import Path
from collections import defaultdict

D = Path(os.environ["D"])


def run():
    z = zipfile.ZipFile(Path.home() / "Downloads/NBA-2025-26-Available-Tracking.zip")
    for g in ["0042500303"] + ["004250031" + str(i) for i in range(1, 8)]:
        nm = next(n for n in z.namelist() if n.endswith("/" + g + "/tracking.jsonl.gz"))
        points = []
        segments = []
        prev = None
        for raw in gzip.GzipFile(fileobj=z.open(nm)):
            r = json.loads(raw)
            clock = r["game_clock_ms"]
            if r["phase"] != "period" or clock is None:
                continue
            d = {}
            for side, key in enumerate(("home_players", "away_players")):
                for p in r[key]:
                    if p["on_court"] and p["xyz"] and None not in p["xyz"][:2]:
                        x, y = p["xyz"][:2]
                        if abs(x) <= 47 and abs(y) <= 25:
                            d[str(p["player_id"])] = [
                                round(x + 47, 3),
                                round(y + 25, 3),
                                side,
                            ]
            points.append([r["period"], clock, r["timestamp_ms"], d])
            if (
                prev
                and prev[0] == r["period"]
                and 100 <= prev[1] - clock <= 300
                and 100 <= r["timestamp_ms"] - prev[2] <= 300
            ):
                for n in d.keys() & prev[3].keys():
                    segments.append([d[n][0] - prev[3][n][0], d[n][1] - prev[3][n][1]])
            prev = points[-1]
        with gzip.open(D / (g + ".traj.gz"), "wt") as f:
            json.dump(points, f)
        print(
            g,
            len(points),
            len(segments),
            np.percentile(np.linalg.norm(segments, axis=1), [50, 95, 99]),
            flush=True,
        )


if __name__ == "__main__":
    run()
