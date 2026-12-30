from veteran.skills_v7 import opportunity, rotation_audit, risk, decisions
from veteran.skills_v7.base import B, ROOT, V5, V6, V1, V2, V3, V4, check, digest
import pandas as pd
import numpy as np
import json

out = ROOT / "var/skills_v8"
for p in [V1, V2, V3, V4, V5, V6, B]:
    check(p)
for k, h in json.loads((B / "registration.json").read_text())["inputs"][
    "files"
].items():
    assert digest(ROOT / k) == h, k
r = out / "replay"
r.mkdir()
(r / "cases").symlink_to(B / "cases")
(r / "comparisons.csv").symlink_to(B / "comparisons.csv")
for mod in [opportunity, rotation_audit, risk, decisions]:
    mod.B = r
    mod.OUT = r
    mod.run()
for name in ["rotation_audit", "risk_scores", "decisions", "rotation_scores"]:
    pd.testing.assert_frame_equal(
        *[pd.read_csv(d / (name + ".csv")) for d in (B, r)],
        check_exact=False,
        atol=1e-8,
    )
for name in ["allocation", "risk"]:
    pd.testing.assert_frame_equal(
        *[pd.read_parquet(d / (name + ".parquet")) for d in (B, r)],
        check_exact=False,
        atol=1e-8,
    )
for row in pd.read_csv(B / "primary.csv").itertuples():
    g = pd.read_parquet(B / f"cases/{row.target}__{row.panel}.parquet")
    w = None if row.weight == "case" else g[row.weight]
    for k, v in [(row.reference, row.base), ("v7_joint", row.score)]:
        np.testing.assert_allclose(
            np.sqrt(np.average((g[k] - g.actual) ** 2, weights=w)), v
        )
print("V7 replay passed")
print(pd.read_csv(r / "decisions.csv").query("panel=='strict' and method=='local'"))
