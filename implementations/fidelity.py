"""Generate a strict native coverage ledger, with no fallback to compact runs."""

from pathlib import Path
import json

ROOT = Path(__file__).resolve().parent
SPEC = {
    "002": ("Tactical fits", "courts.py", "Upstream action reconstruction and downstream evaluation"),
    "004": ("State fits", "courts.py", "Prepared possessions and a constant load prior"),
    "009": ("Motion model", "optical.py", "Trajectory extraction and identity adjudication"),
    "015": ("Defense estimates and scores", "courts.py", "Event construction and downstream player validation"),
    "020": ("Graph motion model", "optical.py", "Optical ingestion and downstream identity analysis"),
    "026": ("Dynamic action models", "courts.py", "Profile construction from prepared data and downstream evaluation"),
    "029": ("Robust motion experiment", "optical.py", "Field corruptions and independent tracking evidence"),
    "030": ("Team strength models", "courts.py", "Prepared baseline forecasts and adapted comparison loop"),
    "034": ("Detection and landmarks", "optical.py", "External comparators and native feed throughput"),
    "042": ("Native arena stages", "native.py 042", "Six-component rounding mismatch. Full chain and independent BYOD run unverified"),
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


def render():
    studies = json.loads((ROOT / "studies.json").read_text())
    assert [s["id"] for s in studies] == [f"{n:03}" for n in range(1, 71)]
    lines = [
        "# Native coverage by study",
        "",
        "[Commands and data contracts](native.md) · [Compact training for all 70](training.md) · [Original source index](INDEX.md)",
        "",
        "Each row identifies the furthest archived execution path available here. A shared benchmark tests a release's forecast model on supplied features. It cannot stand in for a paper-specific experiment. Compact-only rows have no native command. The final column identifies outstanding work or scope limits.",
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
