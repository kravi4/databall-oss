"""Build, search or check the public research collection using only Python."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import re
from collections import defaultdict

ROOT = Path(__file__).resolve().parents[1]


def table(name):
    with (ROOT / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def catalog():
    studies, notes = (
        json.loads((ROOT / name).read_text()) for name in ("studies.json", "notes.json")
    )
    return studies, notes, table("metrics/metric_registry.csv")


def slug(name):
    return re.sub("[^a-z0-9]+", "-", name.lower()).strip("-")


def group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def indexes():
    studies, notes, metrics = catalog()
    header = "[Research home](../README.md)"
    pages = {}
    landing = [
        "# Working papers",
        header,
        "Each entry links to a full manuscript and its editable LaTeX. Figures sit beside the source. The topic pages include abstracts. Numbers follow the original series.",
    ]
    sources = {
        r["id"]: r
        for r in json.loads((ROOT.parent / "implementations/studies.json").read_text())
    }
    for category, rows in group(studies, "area").items():
        name = slug(category) + ".md"
        landing.append(f"## [{category}]({name})")
        listing = []
        full = ["# " + category, "[All papers](README.md) · " + header]
        for item in rows:
            k = item["id"]
            code = " · ".join(
                f"[{Path(p).stem}](../../implementations/source/{p})"
                for p in sources[k]["algorithms"]
            )
            module = sources[k]["directory"]
            links = f"[PDF]({k}/main.pdf) · [LaTeX]({k}/main.tex) · [Figures]({k}/) · Code · {code}"
            listing.append(
                f"* **{k}** · [{item['title']}]({k}/main.pdf) · [LaTeX]({k}/main.tex) · [Implementation](../../implementations/source/{module}/)"
            )
            full.extend(
                [
                    f"## {k} · {item['title']}",
                    f"{links} · {item['pages']} pages",
                    item["abstract"],
                ]
            )
        landing.append("\n".join(listing))
        pages["studies/" + name] = full
    pages["studies/README.md"] = landing
    guide = [
        "# Supporting volumes and technical notes",
        header,
        "These include protocols, critiques, audits and overlapping editions. A proposal or a reproduction check is not a new empirical finding. Historical file paths identify the original research environment.",
    ]
    for row in notes:
        guide.append(
            f"* [{row['title']}]({row['id']}.pdf) · {row['pages']} pages · \x60{row['id']}\x60"
        )
    pages["notes/README.md"] = guide
    guide = [
        "# Metric cards by family",
        "[Metric guide](README.md) · " + header,
        "These are research definitions. The executable metrics have a separate [public interface](../../docs/research.md).",
    ]
    for family, rows in sorted(group(metrics, "family").items()):
        name = slug(family) + ".md"
        guide.append(f"* [{family}]({name}) · {len(rows)} definitions")
        body = [
            "# " + family,
            "[All families](catalog.md) · [Evidence guide](README.md)",
            "Design records only. A metric's presence here does not establish validation or implementation.",
        ]
        for row in rows:
            body.extend(
                [f"## {row['id']} · {row['name']}", row["question"], row["intuition"]]
            )
            for key in (
                "formula",
                "unit",
                "denominator",
                "assumption",
                "benchmark",
                "falsifier",
                "blocker",
                "next_test",
            ):
                if row[key]:
                    body.append(
                        f"**{key.replace('_', ' ').capitalize()}** — {row[key]}"
                    )
        pages["metrics/" + name] = body
    pages["metrics/catalog.md"] = guide
    for name, body in pages.items():
        yield ROOT / name, "\n\n".join(body).strip() + "\n"


def search(query):
    studies, notes, metrics = catalog()
    rows = [
        (
            r["id"],
            r["title"],
            r["topics"] + " " + r["abstract"],
            f"studies/{r['id']}/main.pdf",
        )
        for r in studies
    ]
    rows += [(r["id"], r["title"], "", f"notes/{r['id']}.pdf") for r in notes]
    rows += [
        (
            r["id"],
            r["name"],
            r["question"] + " " + r["family"] + " " + r["formula"],
            "metrics/" + slug(r["family"]) + ".md",
        )
        for r in metrics
    ]
    tokens = query.casefold().split()
    for key, title, body, path in rows:
        if all(t in f"{key} {title} {body}".casefold() for t in tokens):
            print(f"{key}  {title}  research/{path}")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def validate():
    studies, notes, metrics = catalog()
    ids = {r["id"] for r in metrics}
    require(len(ids) == len(metrics), "duplicate metrics")
    require(
        ids == {r["id"] for r in table("metrics/metric_validation_contracts.csv")},
        "validation IDs",
    )
    support = table("metrics/metric_season_coverage.csv")
    pairs = {(r["metric_id"], int(r["season"])) for r in support}
    require(
        len(pairs) == len(support)
        and pairs == {(i, y) for i in ids for y in range(2015, 2027)},
        "season grid",
    )
    require(len({r["id"] for r in studies}) == len(studies), "duplicate studies")
    for row in studies:
        folder = ROOT / "studies" / row["id"]
        text = (folder / "main.tex").read_text()
        require(r"\begin{abstract}" in text and r"\end{document}" in text, str(folder))
        require(
            all((folder / k).is_file() for k in ("forest.pdf", "diagnostic.pdf")),
            str(folder),
        )
    for path, content in indexes():
        require(path.read_text() == content, f"Stale index {path}")
    for path in [
        ROOT.parent / "README.md",
        *ROOT.rglob("*.md"),
        *(ROOT.parent / "docs").glob("*.md"),
    ]:
        for link in re.findall(r"\]\(([^)\s]+)\)", path.read_text()):
            if link.startswith(("http:", "https:", "#", "mailto:")):
                continue
            target = (path.parent / link.split("#")[0]).resolve()
            require(
                target.is_relative_to(ROOT.parent) and target.exists(),
                f"Broken link in {path}: {link}",
            )
    for p in ROOT.rglob("*.pdf"):
        with p.open("rb") as f:
            require(f.read(5) == b"%PDF-", str(p))
    print(
        f"{len(studies)} papers, {len(notes)} notes, {len(ids)} designs, {len(pairs)} seasonal records"
    )


def benchmark():
    for row in table("versions/v13-focus.csv"):
        base, score = float(row["base"]), float(row["score"])
        gain = 1 - score / base
        require(math.isclose(score - base, float(row["delta"]), abs_tol=1e-10), "delta")
        require(math.isclose(gain, float(row["gain"]), abs_tol=1e-10), "gain")
        print(
            row["arm"],
            row["hypothesis"],
            f"{gain:+.4%}",
            "meets" if gain >= 0.005 else "misses",
            "0.5% margin",
        )


def checksums():
    items = []
    for f in sorted(ROOT.rglob("*")):
        if (
            not f.is_file()
            or f.name == "SHA256SUMS"
            or "__pycache__" in f.parts
            or f.name.startswith(".")
        ):
            continue
        items.append(
            f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT)}\n"
        )
    return "".join(items)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--search")
    action.add_argument("--build", action="store_true")
    action.add_argument("--check", action="store_true")
    action.add_argument("--benchmark", action="store_true")
    args = parser.parse_args()
    if args.search:
        search(args.search)
    elif args.benchmark:
        benchmark()
    else:
        if args.build:
            for path, content in indexes():
                path.write_text(content)
        validate()
        benchmark()
        manifest = ROOT / "SHA256SUMS"
        if args.build:
            manifest.write_text(checksums())
        require(manifest.read_text() == checksums(), "Research checksums differ")
