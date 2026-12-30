"""Compare archived manuscripts with fresh Tectonic builds in temporary directories."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

import pymupdf

STUDIES = Path(__file__).resolve().parents[1] / "studies"


def text(path):
    with pymupdf.open(path) as doc:
        return ["".join(page.get_text().split()) for page in doc]


def rebuild(folder, offline):
    with tempfile.TemporaryDirectory() as work:
        for name in ("main.tex", "diagnostic.pdf", "forest.pdf", "mechanisms.pdf"):
            if (folder / name).is_file():
                shutil.copyfile(folder / name, Path(work) / name)
        cmd = ["tectonic"]
        if offline:
            cmd.append("--only-cached")
        subprocess.run([*cmd, "main.tex"], cwd=work, check=True, timeout=180)
        expected = text(folder / "main.pdf")
        actual = text(Path(work) / "main.pdf")
        if not expected or expected != actual:
            raise SystemExit(f"{folder.name}: page count or extracted text differs")
        print(f"{folder.name} matched {len(actual)} pages", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    ids = sorted(p.name for p in STUDIES.glob("[0-9][0-9][0-9]") if p.is_dir())
    parser.add_argument("study", choices=[*ids, "all"])
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    for number in ids if args.study == "all" else [args.study]:
        rebuild(STUDIES / number, args.offline)
