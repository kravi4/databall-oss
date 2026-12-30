# Local path definitions only. No acquisition or publication.
from pathlib import Path
WORK = Path(__file__).resolve().parents[1] / "var"
DB = WORK / "databall.duckdb"
