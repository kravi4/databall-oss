"""Exploratory validation only. No module in inference imports this file."""

from verify19 import rows
from evaluate import m
from links import *


def main():
    d = read("fixture")
    out = []
    stats = []
    for u, c in sorted(d["data"].items()):
        pred = m(json.load(gzip.open("runs/" + u + ".gz"))[0]["v19"])
        lab = c["labels"]
        for s in [s for s in d["spans"] if s["clip"] == u and s["hz"] == 5]:
            for n in s["ids"]:
                ix = s["indices"]
                for init in (0, 1, 3, 5):
                    for replace in ("none", "absent", "off_target", "track", "all"):
                        token = None
                        ok = True
                        for h, j in enumerate(ix):
                            if h < init:
                                continue
                            y = lab[j]["true"][n]
                            p = pred[j - 2].get(n) if j >= 2 else None
                            if p is None:
                                if replace not in ("absent", "all"):
                                    ok = False
                                continue
                            k, x = p
                            if token is None:
                                token = k
                            if token != k and replace not in ("track", "all"):
                                ok = False
                            if math.dist(x, y) > 5 and replace not in (
                                "off_target",
                                "all",
                            ):
                                ok = False
                        out.append(
                            dict(
                                clip=u,
                                poss=s["id"],
                                n=n,
                                replace=replace,
                                prefix=init,
                                held=int(ok),
                            )
                        )
        for i, l in enumerate(lab):
            if not l or i < 2:
                continue
            for n, x in l["true"].items():
                k = i - 2
                if n not in pred[k]:
                    continue
                e = math.dist(pred[k][n][1], x)
                if k > 0 and n in pred[k - 1] and pred[k - 1][n][0] == pred[k][n][0]:
                    speed = math.dist(pred[k - 1][n][1], pred[k][n][1]) * 5
                else:
                    speed = -1
                stats.append([u[:10], -1 if speed < 0 else min(int(speed / 5), 4), e])
    dump("repairs", out)
    dump(
        "repair_summary",
        [
            dict(
                prefix=i,
                repair=r,
                success=sum(
                    a["held"] for a in out if a["prefix"] == i and a["replace"] == r
                ),
            )
            for i in (0, 1, 3, 5)
            for r in ("none", "absent", "off_target", "track", "all")
        ],
    )
    summary = []
    for g in sorted({r[0] for r in stats}):
        for b in range(-1, 5):
            a = np.array([e for game, s, e in stats if s == b and game != g])
            test = np.array([e for game, s, e in stats if s == b and game == g])
            if not len(a) or not len(test):
                continue
            p = np.mean(a <= 5)
            q = np.quantile(a, 0.9)
            summary.append(
                dict(
                    game=g,
                    bin=b,
                    n=len(test),
                    p=p,
                    brier=np.mean(((test <= 5) - p) ** 2),
                    radius90=q,
                    coverage=np.mean(test <= q),
                )
            )
    dump("group_calibration", summary)
    print(
        "calibration",
        *[
            np.average([r[k] for r in summary], weights=[r["n"] for r in summary])
            for k in ["brier", "radius90", "coverage"]
        ]
    )


if __name__ == "__main__":
    main()
