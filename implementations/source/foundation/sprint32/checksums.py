from pathlib import Path
import hashlib, os

for folder in [Path("."), Path(os.environ["D32"])]:
    with open(folder / "SHA256SUMS", "w") as out:
        for p in sorted(folder.rglob("*")):
            if p.is_file() and p.name != "SHA256SUMS":
                with p.open("rb") as f:
                    print(
                        hashlib.file_digest(f, "sha256").hexdigest(),
                        p.relative_to(folder),
                        sep="  ",
                        file=out,
                    )
