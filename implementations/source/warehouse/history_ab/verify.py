from pathlib import Path
import hashlib, json, csv, sys
from concurrent.futures import ThreadPoolExecutor


def digest(p):
    with open(p, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def preflight():
    groups = {
        "catalog": {
            r["path"]: r["sha256"]
            for r in csv.DictReader(open("catalog/data/files.csv"))
        }
    }
    for v in [12, 13]:
        root = Path(f"var/skills_v{v}/bench")
        spec = json.load(
            open(
                "research/releases/v13/release.json"
                if v == 13
                else root / "release.json"
            )
        )
        groups[str(v)] = {str(root / k): h for k, h in spec["hashes"].items()}
    for key, files in groups.items():
        with ThreadPoolExecutor(3) as pool:
            bad = [p for p, h in zip(files, pool.map(digest, files)) if files[p] != h]
        print(key, len(files), len(bad), flush=True)
        if bad:
            raise ValueError(bad[:4])
    return {k: len(v) for k, v in groups.items()}


if __name__ == "__main__":
    if len(sys.argv) == 1:
        preflight()
    else:
        root = Path(sys.argv[1])
        files = json.loads((root / "sha256.json").read_text())
        for name, h in files.items():
            if digest(root / name) != h:
                raise ValueError(name)
        print("Verified", len(files), "files")
