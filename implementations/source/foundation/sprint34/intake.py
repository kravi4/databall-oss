"""Metadata-only deny-by-default review preparation. Does not approve assets."""

from pathlib import Path
import csv, hashlib, json, runpy, shutil, zipfile

runpy.run_path("../sprint33/audit.py", run_name="__main__")
ev = Path("evidence")
out = Path("clearance")
out.mkdir(exist_ok=True)


def table(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(name, obj):
    (out / name).write_text(json.dumps(obj, indent=2, sort_keys=True))


inventory = "../../tracking/v27/manifests/acquisition.csv"
split = "../../var/foundation8/manifest.json"
ac = {r["game"]: r for r in table(inventory)}
dev = {r["game"]: r for r in json.load(open(split))["rows"]}
rows = table(ev / "clips.csv")
assert len({r["clip"] for r in rows}) == 84 and len({r["game"] for r in rows}) == 7
# Smallest strict pilot per provider by window and span count, then identifier.
pilot = []
for provider in ["Game Pulse", "SportVU"]:
    subset = [
        r for r in rows if r["provider"] == provider and int(r["historical_windows"])
    ]
    pilot.append(
        min(
            subset,
            key=lambda r: (
                int(r["historical_windows"]),
                int(r["historical_spans"]),
                r["clip"],
            ),
        )["clip"]
    )
items = []
for r in rows:
    game = r["game"]
    a = ac[game]
    v = dev[game]
    assert (
        a["source"] == r["provider"]
        and a["rights"] == "review"
        and v["bin"] == "development"
        and not v["eligible"]
    )
    assert (
        a["local_raw"] == "unavailable"
        and a["new_test"] == "0"
        and a["role"] == "development"
    )
    items.append(
        dict(
            game=game,
            provider=a["source"],
            clip=r["clip"],
            pilot=int(r["clip"] in pilot),
            asset_description=a["description"],
            historical_windows=r["historical_windows"],
            historical_spans=r["historical_spans"],
            role=v["bin"],
            acquisition_status=a["local_raw"],
            first_hold="no documented scope",
            access=0,
            video_revision="",
            tracking_revision="",
            pts_hash="",
            anchor_hash="",
            roster_hash="",
            span_hash="",
            visibility_hash="",
            v17_hash="",
        )
    )
with (out / "scope.csv").open("w") as f:
    w = csv.DictWriter(f, fieldnames=list(items[0]))
    w.writeheader()
    w.writerows(items)
scope = digest(out / "scope.csv")
for source in ["footage", "SportVU", "Game Pulse"]:
    group = [r for r in items if source in ["footage", r["provider"]]]
    save(
        source.replace(" ", "") + ".json",
        dict(
            status="UNSIGNED",
            category=source,
            scope_digest=scope,
            candidate_pilot=[r["clip"] for r in group if r["pilot"]],
            candidate_full=[r["clip"] for r in group],
            purpose="Private offline retrospective reconstruction evaluation only",
            prohibited=[
                "training",
                "model selection",
                "redistribution",
                "publication",
                "deployment",
            ],
            required={
                k: None
                for k in "grantor authority_proof license_reference signed_source_hash approved_ids approved_revisions lawful_access_path compute_identity reviewer_identity storage_location retention_deadline derivative_terms deletion_proof signed_at expiry revocation_contact".split()
            },
        ),
    )
for k in ["appointment", "decision"]:
    obj = json.load(open("../sprint4/" + k + ".json"))
    obj["task"] = "WM00-G"
    save(k + ".json", obj)
save(
    "sources.json",
    {
        p: digest(p)
        for p in [
            inventory,
            split,
            "../sprint28/ready.py",
            "../sprint33/READINESS.md",
            "../sprint20/CLEARANCE.md",
            "../sprint4/review.md",
            "../sprint9/paper/wm.tex",
            "../sprint33/evidence/clips.csv",
        ]
    },
)
print("pilot", pilot, "all held")
