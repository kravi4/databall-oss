"""Generate the paper-by-paper endpoint and schema guide."""

import argparse
import json
from reproduce import ROOT, plans, SCHEMAS


def guide():
    rows = plans()
    examples = json.loads((ROOT / "expected.json").read_text())
    lines = [
        "# All 70 evaluation recipes",
        "",
        "[Quickstart and assumptions](replay.md) · [Original code](INDEX.md) · [Experiment template](../docs/experiment.md)",
        "",
        "Choose a paper number in the command below. Add `--inputs ../tables` for your own prepared data. Use a new output directory each time. The two model names describe the contrast from the study. The example data contain simulated predictions.",
        "",
        "```bash",
        "uv run --script implementations/reproduce.py 069 --out ../demo-069",
        "```",
        "",
        "The last column gives one regression check per paper from the seeded example. Differences use challenger minus reference. These numbers describe fictional examples only.",
        "",
        "| Paper | Endpoint | Reference → challenger | CSV layout | Synthetic check |",
        "|---|---|---|---|---|",
    ]
    for sid, p in rows.items():
        k = p["design"]
        stat, value = examples[sid]
        lines.append(
            f"| [{sid}](../research/studies/{sid}/main.pdf) | [{p['quantity']}](source/{p['algorithms'][0]}) | {p['reference']} → {p['challenger']} | [{k}](#{k}) | {stat} {value:.6g} |"
        )
    lines += [
        "",
        "## CSV headers",
        "",
        "Files use three-digit paper numbers, for example `069.csv`. Keep these exact field names. See the [field definitions and exclusions](replay.md) before preparing data.",
    ]
    for name, header in sorted(SCHEMAS.items()):
        lines.extend(
            [
                "",
                f"### {name}",
                "",
                ", ".join(s for s, r in rows.items() if r["design"] == name),
                "",
                "```csv",
                header.replace(" ", ","),
                "```",
            ]
        )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    page = ROOT / "recipes.md"
    if parser.parse_args().write:
        page.write_text(guide())
    if page.read_text() != guide():
        raise SystemExit("Stale recipes.md")
