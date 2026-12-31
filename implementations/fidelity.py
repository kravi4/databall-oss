"""Generate a strict native coverage ledger, with no fallback to compact runs."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
SPEC = {
    "002": (
        "Tactical fits",
        "courts.py",
        "Upstream action reconstruction and downstream evaluation",
    ),
    "004": (
        "State fits",
        "courts.py",
        "Prepared possessions and a constant load prior",
    ),
    "009": (
        "Motion model",
        "optical.py",
        "Trajectory extraction and identity adjudication",
    ),
    "015": (
        "Defense estimates and scores",
        "courts.py",
        "Event construction and downstream player validation",
    ),
    "020": (
        "Graph motion model",
        "optical.py",
        "Optical ingestion and downstream identity analysis",
    ),
    "026": (
        "Dynamic action models",
        "courts.py",
        "Profile construction from prepared data and downstream evaluation",
    ),
    "029": (
        "Robust motion experiment",
        "optical.py",
        "Field corruptions and independent tracking evidence",
    ),
    "030": (
        "Team strength models",
        "courts.py",
        "Prepared baseline forecasts and adapted comparison loop",
    ),
    "034": (
        "Detection and landmarks",
        "optical.py",
        "External comparators and native feed throughput",
    ),
    "042": (
        "Native arena stages",
        "native.py 042",
        "Four RMSE checks pass. Reused control differs beyond reported precision. Full chain unverified",
    ),
    "023": (
        "Original choice experiment",
        "panels.py 023",
        "Option generation from dated transaction, roster and news records",
    ),
    "038": (
        "Original linkage models",
        "panels.py 038",
        "Reporting, source adjudication and downstream history A/B",
    ),
    "039": (
        "Native training and scoring",
        "native.py 039",
        "Documented nine-network run. BYOD changes the study population",
    ),
    "040": (
        "Native training and scoring",
        "native.py 040",
        "Independent full BYOD rerun. Both relational RMSEs verified on recorded runtime",
    ),
    "041": (
        "Native training and scoring",
        "native.py 041",
        "Independent full BYOD rerun. Supplement uses a synthetic challenge",
    ),
    "065": (
        "Original discovery search",
        "panels.py 065",
        "Event extraction, matching, transfer and analyst reports",
    ),
    "068": (
        "Original posterior and ranking",
        "panels.py 068",
        "Upstream matches, context adjustment, graph, transport and full evaluation",
    ),
    "070": (
        "Original scoring study",
        "native.py 070",
        "Prepared forecasts. Recreating predecessor forecasts requires Study 067",
    ),
}


def group(script, gap, items):
    for k, stage in items.items():
        assert k not in SPEC
        SPEC[k] = (stage, script, gap)


group(
    "lineup_folds.py",
    "Requires point-in-time player profiles and lineup cases. First-appearance selection remains upstream",
    {"001": "Original rolling lineup trainer"},
)
group(
    "acquisitions.py",
    "Prepared covariates and fixed 25-game outcomes. Missing upstream cohort and complete benchmark suite",
    {
        "005": "Original trial nuisance fits and pseudo-outcomes",
        "008": "Minutes-to-production correction only",
        "010": "Joint hurdle, empirical residuals and copula",
        "016": "Direct and stacked minutes fits",
        "017": "Two surplus distributions and risk calibration",
        "028": "Destination utility and smoothed choice likelihood",
    },
)
group(
    "rotations.py",
    "Prepared complete rosters and adapted predictors. No historical acquisition selection or full panel inference",
    {
        "003": "Arrival-preserving allocation",
        "006": "Hurdle, minutes projection and lineup intervals",
        "007": "Gaussian fit and predictive scores",
        "011": "Paired loss contrasts only",
        "012": "Possession simulation and opportunity allocation",
        "013": "V9 insertion simulation",
        "018": "V10 insertion simulation",
        "024": "V11 insertion simulation",
    },
)
group(
    "season_replay.py",
    "Prepared shots, boxes or schedule. Requires real feature vintages and release-specific controls",
    {
        "022": "Coach and team substitution hazards",
        "027": "Forecast issuance and settlement only",
        "031": "Possession profile estimator",
        "032": "Pair profile construction only",
        "033": "Local event registration and historical predictions",
    },
)
group(
    "identities.py",
    "Controlled corruptions of supplied tracks. Missing independent visual identity and broadcast evaluation",
    {
        "014": "Gap classification and calibration",
        "019": "Segment motion smoothing",
        "021": "Robust trajectory smoother",
        "025": "Kalman measurement model",
        "035": "Reciprocal swaps",
        "036": "Dynamic assignment",
        "037": "Spatial identity association without digit cues",
    },
)
group(
    "historical.py",
    "Requires verified constant lineups and event ownership. Restricted game/role matching. No private reconstruction, transport study or narrative validation",
    {
        "061": "Raw and matched pair accounting",
        "063": "Five shot-probability models",
        "064": "Hierarchical player and zone fits",
        "069": "Directional rolling ridge forecasts",
    },
)
SPEC["043"] = (
    "Partial training",
    "cascade.py 043",
    "Nine population files, refits, diffusion, role and long fits exercised. Routing fitted. Test case generation and scoring unfinished",
)
for i in [*range(44, 61), 62, 66, 67]:
    k = f"{i:03}"
    if i <= 53:
        gap = f"Experimental cascade.py {k} training chain unverified. Historical assertions limit BYOD."
    else:
        gap = "No full pixel training or identity evaluation. 057 reuses the 056 scene."
    SPEC[k] = (
        "Population only" if i <= 53 else "Population and sample rendering",
        f"worlds.py {k}",
        gap,
    )


SPEC["054"] = (
    "Rendered, trained and scored",
    "camera_chain.py",
    "Local full arm 620/1,200 vs paper 629. See camera_verify.py for per-arm differences",
)
SPEC["055"] = (
    "Three neural fits and frame policy",
    "recovery_chain.py",
    "Experimental --full rendering and held-out scoring unverified",
)


def render():
    studies = json.loads((ROOT / "studies.json").read_text())
    assert [s["id"] for s in studies] == [f"{n:03}" for n in range(1, 71)]
    lines = [
        "# Native coverage by study",
        "",
        "[Commands and data contracts](native.md) · [Compact training for all 70](training.md) · [Original source index](INDEX.md)",
        "",
        "Each row identifies an exercised stage. See the [workflows and verification limits](prepared.md). None of the population-only or partial rows counts as full reproduction. A shared benchmark tests a release's forecast model on supplied features. It cannot stand in for a paper-specific experiment. Compact-only rows have no native command. The final column identifies outstanding work or scope limits.",
        "",
        "| Paper | Execution level | Script under implementations | Outstanding or conditional |",
        "|---|---|---|---|",
    ]
    for s in studies:
        k = s["id"]
        if k in SPEC:
            status, cmd, gap = SPEC[k]
        elif s["area"] == "Player":
            status = "Shared " + s["directory"].split("_")[-1].upper() + " benchmark"
            cmd = "walkforward.py"
            gap = (
                "Historical inputs and study-specific "
                + ", ".join(Path(p).stem for p in s["algorithms"])
                + " pipeline"
            )
        else:
            status = "Compact only"
            cmd = "—"
            gap = {
                "Tracking": "Frames, identity references, camera inputs and detector stack",
                "Simulation": "Arena, previous checkpoints and study-specific training and evaluation",
                "Teammates": "Possession-level reconstruction, exposure matching and original analysis",
            }[s["area"]]
        title = s["title"].replace("|", "/")[:110]
        lines.append(
            f"| [{k}](../research/studies/{k}/main.pdf) {title} | {status} | `{cmd}` | {gap} · [code](source/{s['directory']}/) |"
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    print(render(), end="")
