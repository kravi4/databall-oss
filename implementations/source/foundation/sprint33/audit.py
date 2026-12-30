"""Historical aggregate metadata and memory-only test windows."""

from pathlib import Path
import runpy, json, csv, sys, hashlib

sys.path.insert(0, "../sprint28")
import ready

ev = Path("evidence")
ledger = ready.read("../../multi_agent/unified_tasks.csv")
assert next(q for q in ledger if q["id"] == "WM00-G")["status"] == "queued"
runpy.run_path("../sprint28/ready.py", run_name="__main__")
assert (ev / "clips.csv").read_bytes() == Path(
    "../sprint28/evidence/clips.csv"
).read_bytes()
z = ready.read(ev / "clips.csv")
report = {}
for p in sorted({q["provider"] for q in z}):
    r = [q for q in z if q["provider"] == p]
    report[p] = dict(
        games=len(set(q["game"] for q in r)),
        indexed=len(r),
        historical_clips_with_windows=sum(int(q["historical_windows"]) > 0 for q in r),
        **{
            k: sum(int(q[k]) for q in r)
            for k in [
                "historical_windows",
                "historical_spans",
                "V17_success",
                "eligible",
            ]
        },
        new_scores=None,
        transfer_gap=None,
    )
assert sum(q["eligible"] for q in report.values()) == 0
(ev / "attrition.json").write_text(json.dumps(report, indent=2))
print(report)
