from links import *
import zipfile


def main():
    root = Path.home() / "databall"
    video = json.load(gzip.open(root / "var/footage/footage_listings.json.gz"))
    benchmark = {r["game"] for r in json.load(open("inputs/manifest.json"))}
    extra = {r["game"] for r in csv.DictReader(open("expansion/training.csv"))}
    games = []

    def add(g, source, verified, count, desc, quality):
        games.append(
            dict(
                game=g,
                source=source,
                integrity=verified,
                listed=int(g in video),
                frames=count,
                description=desc,
                quality=quality,
                role=(
                    "development"
                    if g in benchmark
                    else "motion" if g in extra else "unpaired"
                ),
                rights="review",
            )
        )

    for r in csv.DictReader(open(root / "catalog/data/sportvu.csv")):
        p = root / "var/statrapm/raw" / r["file"]
        ok = p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"]
        add(
            r["game_id"],
            "SportVU",
            "sha256" if ok else "check",
            "",
            r["name"],
            r["status"],
        )
    with zipfile.ZipFile(
        Path.home() / "Downloads/NBA-2025-26-Available-Tracking.zip"
    ) as z:
        m = json.load(
            z.open(next(a for a in z.namelist() if a.endswith("/manifest.json")))
        )
        names = set(z.namelist())
        for r in m["games"]:
            if r["status"] != "archived":
                continue
            g = r["game_id"]
            entry = next(
                (n for n in names if n.endswith("/" + g + "/tracking.jsonl.gz")), None
            )
            add(
                g,
                "Game Pulse",
                "member" if entry else "missing",
                r["frames"],
                r["matchup"],
                r.get("complete_lineup_frames"),
            )
    dump("inventory", games)
    for s in ("SportVU", "Game Pulse"):
        a = [r for r in games if r["source"] == s and r["quality"] != "empty"]
        print(
            s,
            len(a),
            len({r["game"] for r in a}),
            len({r["game"] for r in a if r["listed"]}),
            Counter(r["integrity"] for r in a),
            sum(int(r["frames"] or 0) for r in a),
        )


if __name__ == "__main__":
    main()
