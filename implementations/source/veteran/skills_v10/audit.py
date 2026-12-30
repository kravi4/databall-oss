import numpy as np
import pandas as pd
import json
from veteran.skills_v7.base import V1, V2, V3, V4, V5, V6, B as V7
from veteran.skills_v9.base import B, V8, ROOT, read, digest
from veteran.validation.run import check


def main():
    out = ROOT / "var/skills_v10/bench"
    for d in [V1, V2, V3, V4, V5, V6, V7, V8, B]:
        print(d, len(check(d)["hashes"]))
    drift = [
        k
        for k, v in json.loads((B / "registration.json").read_text())["inputs"][
            "files"
        ].items()
        if digest(ROOT / k) != v
    ]
    print("drift", drift)
    assert not drift
    rows = []

    def test(k, a, b, n):
        np.testing.assert_allclose(a, b, atol=0.00051)
        rows.append([k, a, b, n])

    def rm(g, k):
        return ((g.actual - g[k]) ** 2).mean() ** 0.5

    for z in pd.read_csv(B / "primary.csv").itertuples():
        g = read("cases/" + z.target + "__" + z.panel)
        for k, v in [(z.reference, z.base), ("v9_joint", z.score)]:
            test(
                z.target + "_" + z.scope + "_" + k,
                np.sqrt(
                    np.average(
                        (g.actual - g[k]) ** 2,
                        weights=None if z.weight == "case" else g[z.weight],
                    )
                ),
                v,
                len(g),
            )
    for k, j, b in [
        ("relocation__strict", "opportunity", 5.72906),
        ("net_rating__strict_subset", "structure", 4.89815),
    ]:
        g = read("cases/" + k)
        test(k, rm(g, "v9_" + j), b, len(g))
    g = read("cases/rotation__strict").merge(
        pd.read_parquet(V8 / "rotations.parquet")[
            ["arm", "team_id", "move_date", "season", "player_id", "arrival", "partial"]
        ],
        on=["arm", "team_id", "move_date", "season", "player_id"],
        validate="1:1",
        suffixes=("", "_old"),
    )
    for v, h in [(True, [7.82807, 7.75065]), (False, [7.73387, 8.54290])]:
        f = g[g.arrival.eq(True) if v else (g.before.gt(0) & ~g.arrival.eq(True))]
        for k, x in zip(["partial", "v9_joint"], h):
            test(k + str(v), rm(f, k), x, len(f))
    g["route"] = np.where(g.arrival.eq(True), g.v9_joint, g.partial)
    test(
        "route",
        rm(g, "route"),
        np.sqrt((11580 * 7.73387**2 + 1667 * 7.75065**2) / 13247),
        len(g),
    )
    for k, b, c in [("v8", 2.88941, 0.8017), ("phase", 2.88833, 0.8883)]:
        f = read("risk").query("panel=='strict' and target=='surplus_m' and method==@k")
        test(k, f.crps.mean(), b, len(f))
        test(k + " off", f[f.phase == "offseason"].coverage90.mean(), c, len(f))
    h = f[f["mean"] > 0]
    assert len(h) == 149 and (h.actual <= 0).sum() == 97
    test("pred", h["mean"].mean(), 1.114, len(h))
    test("obs", h.actual.mean(), -0.356, len(h))
    for k, b in [("platt", 0.17302), ("v8", 0.18052)]:
        h = read("recalibrated").query("panel=='strict' and method==@k")
        test(k + " BS", h.brier.mean(), b, len(h))
    g = read("game_replay").query("arm=='strict'")
    for j, b in zip(["baseline", "epv", "expected"], [11.510, 12.024, 12.448]):
        test(
            j,
            ((g.points - g[j]) ** 2).groupby(g.season).mean().pow(0.5).mean(),
            b,
            len(g),
        )
    for _, x in g.groupby("season"):

        def margin(j):
            return np.mean(
                np.diff(
                    (x[j] - x.points)
                    .to_numpy()[np.argsort(x.game_id.to_numpy())]
                    .reshape(-1, 2)
                )
                ** 2
            )

        assert margin("epv") < margin("baseline") < margin("expected")
    z = pd.DataFrame(rows, columns=["name", "value", "reference", "n"])
    z.to_csv(out / "audit.csv", index=False)
    print(z.tail(14))


if __name__ == "__main__":
    main()
