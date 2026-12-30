# Local path definitions only. No acquisition or publication.
from pathlib import Path
CACHE = Path("var/statrapm")
RAW = CACHE / "raw"
OUT = Path(__file__).parent / "results"
