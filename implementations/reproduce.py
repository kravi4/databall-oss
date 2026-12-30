# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["numpy==2.3.5", "pandas==2.2.3", "scipy==1.17.0"]
# ///
"""Run published endpoint designs on synthetic or user-prepared predictions."""

from pathlib import Path
import argparse
import csv
import hashlib
import io
import json
import platform
import tempfile
import scipy
import pandas as pd
import numpy as np
from replay_data import synthetic
from replay_stats import loss, directional, require
from replay_motion import simulate, broadcast

ROOT = Path(__file__).resolve().parent
SCHEMAS = {
    "weighted": "case actual control candidate w",
    "rmse": "case actual control candidate",
    "minutes": "case actual control candidate roster",
    "draws": "case draw phase actual control candidate",
    "panel": "case actual control candidate target",
    "binary": "case actual control candidate",
    "annual": "case actual control candidate season",
    "rank": "case option actual control candidate",
    "multi": "case option actual control candidate",
    "interval": "case actual control candidate lower upper issued closed",
    "stability": "case control candidate second_offense second_defense",
    "history": "case actual control candidate w season",
    "span": "span frame x y rx ry ax ay ref_valid alt_valid ref_token alt_token",
    "detection": "image truth ref_hits ref_boxes alt_hits alt_boxes",
    "collective": "id game_id opp mass total shots throws losses src rec fta fga credited",
    "search": "id channel delta se mass games ess pos neg held held_mass held_games held_ess held_pos held_neg novel",
}
SCHEMAS["balanced"] = SCHEMAS["search"] + " theta sigma scale"
for field in ["single", "pair", "ten", "masked"]:
    SCHEMAS[field] = "play scenario frame slot hidden x y rx ry ax ay"
for field in ["volume", "efficiency", "finishing"]:
    SCHEMAS[field] = "id game arm n points attempts fg expected dunks direct"


def plans():
    with (ROOT / "endpoints.psv").open() as f:
        rows = list(csv.DictReader(f, delimiter="|"))
    studies = json.loads((ROOT / "studies.json").read_text())
    require(len(studies) == len(rows) == 70, "expected 70 entries")
    for i, (row, study) in enumerate(zip(rows, studies), 1):
        require(
            row["id"] == study["id"] == f"{i:03}" and row["design"] in SCHEMAS,
            "invalid plan",
        )
        row.update(study)
    return {r["id"]: r for r in rows}


def digest(b):
    return hashlib.sha256(b).hexdigest()


def evaluate(plan, b):
    k = plan["design"]
    i = int(plan["id"])
    reader = csv.reader(io.StringIO(b.decode("utf-8-sig")), strict=True)
    header = next(reader, [])
    require(
        len(header) == len(set(header)) and set(header) == set(SCHEMAS[k].split()),
        "unexpected CSV header",
    )
    require(all(len(r) == len(header) for r in reader), "ragged CSV")
    g = pd.read_csv(io.BytesIO(b), dtype=str, keep_default_na=False, index_col=False)
    require(
        set(g) == set(SCHEMAS[k].split()) and not g.empty,
        "unexpected columns or empty CSV",
    )
    require(not g.apply(lambda s: s.str.strip().eq("").any()).any(), "blank value")
    if k in ("volume", "efficiency", "finishing", "search", "balanced", "collective"):
        scores = directional(g, k)
    elif k in ("span", "detection"):
        scores = broadcast(g, k, i)
    elif k in ("single", "pair", "ten", "masked"):
        scores = simulate(g, k, i)
    else:
        g.attrs["project"] = i == 6
        scores = loss(g, k)
    return {"rows": len(g), "input_sha256": digest(b), "results": scores}


def headline(plan, r):
    k = plan["design"]
    i = int(plan["id"])
    if i in (9, 35):
        return "correct starts difference", r["challenger"]["start"] - r["reference"][
            "start"
        ]
    if i in (20, 36):
        return "hit rate difference", r["challenger"]["points"] - r["reference"][
            "points"
        ]
    if i == 37:
        return "hindsight recoveries", r["hindsight_spans_ignoring_token"]
    if i == 33:
        return "interval coverage", r["coverage90"]
    if i in (39, 40, 41, 45, 46, 49):
        return "RMSE difference (ft)", r["challenger"]["rmse_feet"] - r["reference"][
            "rmse_feet"
        ]
    if i in (59, 60):
        return "tail difference (ft)", r["challenger"]["worst_tenth_max_ft"] - r[
            "reference"
        ]["worst_tenth_max_ft"]
    if i == 47:
        return "tail overlap", r["tail_overlap"]
    if i == 70:
        return "pair passes missed by full roster", r["challenger"]["pair_only"]

    if k == "panel":
        return "targets with lower RMSE", sum(
            x["rmse"]["difference"] < 0 for x in r.values()
        )
    if k == "history":
        return "RMSE difference", r["difference"]
    if k == "draws":
        return "CRPS difference", r["overall"]["crps"]["difference"]
    if k == "span":
        return "retained span difference", r["challenger"]["retained"] - r["reference"][
            "retained"
        ]
    if k == "detection":
        return "F1 difference", r["alt"]["f1"] - r["ref"]["f1"]
    if k == "collective":
        return "offset pairs", r["offset"]
    if k == "stability":
        return "offense correlation", r["offense"]
    if k in ("search", "balanced"):
        return "shortlist repeat difference", r["challenger"]["repeats"] - r[
            "reference"
        ]["repeats"]
    if "mean_lift" in r:
        name = {"volume": "points100", "efficiency": "value", "finishing": "dunks100"}[
            k
        ]
        return name + " lift", r["mean_lift"][name]
    if "delta" in r:
        return "continuity difference", r["delta"]
    key = next(name for name in ("rmse", "brier", "top5") if name in r)
    return key + " difference", r[key]["difference"]


def encode(x):
    return (
        json.dumps(
            x, sort_keys=True, indent=2, allow_nan=False, default=lambda a: a.item()
        )
        + "\n"
    )


def replay(ids, destination, source=None):
    registry = plans()
    require(not destination.exists(), "choose a fresh output directory")
    require(
        destination.resolve() != ROOT.parent
        and ROOT.parent not in destination.resolve().parents,
        "keep outputs outside this checkout",
    )
    if source:
        require(source.is_dir(), "input directory does not exist")
        for sid in ids:
            f = source / (sid + ".csv")
            require(
                f.is_file() and not f.is_symlink(), f"missing or linked input {sid}.csv"
            )
    mode = "prepared" if source else "synthetic"
    code = [
        ROOT / f
        for f in [
            "reproduce.py",
            "endpoints.psv",
            "studies.json",
            "replay_motion.py",
            "replay_data.py",
            "replay_stats.py",
            "run.py",
            "examples.py",
        ]
    ] + sorted((ROOT / "portable").glob("*.py"))
    summary = [
        "# Databall endpoint replay",
        "",
        f"Mode **{mode}** · {len(ids)} reports",
        "",
        "Synthetic forecasts are illustrative. Prepared runs score submitted predictions. Neither reruns the original training pipeline.",
        "",
        "| Paper | Endpoint | Statistic | Result |",
        "|---|---|---|---|",
    ]
    manifest = dict(
        mode=mode,
        scope="endpoint evaluation",
        python=platform.python_version(),
        numpy=np.__version__,
        pandas=pd.__version__,
        scipy=scipy.__version__,
        code={str(p.relative_to(ROOT)): digest(p.read_bytes()) for p in code},
        studies=ids,
    )
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        work = Path(tmp) / "output"
        work.mkdir(mode=0o700)
        if not source:
            (work / "inputs").mkdir()
        for sid in ids:
            plan = registry[sid]
            try:
                if source:
                    b = (source / (sid + ".csv")).read_bytes()
                else:
                    b = (
                        synthetic(plan["design"], int(sid))
                        .to_csv(index=False, lineterminator="\n")
                        .encode()
                    )
                    (work / "inputs" / (sid + ".csv")).write_bytes(b)
                result = evaluate(plan, b)
                result.update(
                    study=plan,
                    mode=mode,
                    scope="Endpoint only. Arm labels describe the paper. Inputs are simulated or supplied predictions.",
                )
                stat, value = headline(plan, result["results"])
                summary.append(
                    f"| [{sid}]({sid}.json) | {plan['quantity']} | {stat} | {value:.7g} |"
                )
                (work / (sid + ".json")).write_text(encode(result))
            except Exception as error:
                raise ValueError(f"Study {sid}: {error}") from error
        (work / "README.md").write_text("\n".join(summary) + "\n")
        (work / "manifest.json").write_text(encode(manifest))
        sums = "".join(
            f"{digest(f.read_bytes())}  {f.relative_to(work)}\n"
            for f in sorted(work.rglob("*"))
            if f.is_file()
        )
        (work / "SHA256SUMS").write_text(sums)
        require(not destination.exists(), "output appeared during run")
        work.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paper", help="001 to 070, or all")
    parser.add_argument(
        "--inputs",
        type=Path,
        help="directory containing NNN.csv for each requested paper",
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="new directory outside the checkout"
    )
    args = parser.parse_args()
    ids = list(plans()) if args.paper == "all" else [args.paper.zfill(3)]
    if not set(ids) <= plans().keys():
        parser.error("unknown study")
    try:
        replay(ids, args.out, args.inputs)
    except (ValueError, OSError, AssertionError, KeyError, csv.Error) as e:
        parser.error(str(e))
    print(f"Wrote {len(ids)} endpoint reports in {args.out}")
