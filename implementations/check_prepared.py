"""Train twice for a named study family and verify held-out outputs."""

from pathlib import Path
import argparse, json, subprocess, sys
from hashlib import sha256

ROOT = Path(__file__).resolve().parent
JOBS = {
    "historical": (
        "inputs",
        "pairs.csv attempts.csv flow.csv investigations.csv results/predictions.csv results/rates.csv results/scores.csv results/talent2026.csv",
    ),
    "lineup_folds": ("lineups.csv", "scores.csv channels.csv training.csv"),
    "relationships": (".", "predictions.csv rates.csv scores.csv talent2026.csv"),
    "identities": (".", "results/gate.csv errors.csv"),
    "rotations": (
        "rosters.csv",
        "players.csv possessions.csv risk.csv contrasts.csv insertions.csv",
    ),
    "season_replay": (".", "hazard.csv hazards.csv profiles.csv edges.csv replay.csv"),
    "acquisitions": (
        ".",
        "trial.csv corrections.csv minutes.csv risk.csv paired.csv choice.csv destinations.csv",
    ),
    "worlds": (".", "044/result.json"),
}


def run(name, root):
    a, b = root / "synthetic", root / "supplied"
    if root.exists() or ROOT.parent in root.parents:
        raise ValueError("new external path required")
    root.mkdir(mode=0o700)
    path, targets = JOBS[name]
    script = ROOT / (name + ".py")
    command = ["uv", "run", "--script", str(script)]
    if name == "worlds":
        command.append("044")
    subprocess.run(command + ["--out", str(a)], check=True)
    subprocess.run(command + ["--inputs", str(a / path), "--out", str(b)], check=True)

    def read(f):
        if name == "worlds":
            return json.dumps(
                json.loads(f.read_text())["population"], sort_keys=True
            ).encode()
        return f.read_bytes()

    results = {}
    for f in targets.split():
        first = read(a / f)
        if first != read(b / f) or not first:
            raise ValueError("round trip differs for " + f)
        results[f] = sha256(first).hexdigest()
    (root / "verified.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=JOBS)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    run(a.family, a.out.resolve())
