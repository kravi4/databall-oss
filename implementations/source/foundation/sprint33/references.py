"""Matched privileged diagnostics run separately, after each prediction batch."""

from privileged import audit, R, time, Path
import zipfile

if __name__ == "__main__":
    for i in range(0, 1200, 30):
        while not zipfile.is_zipfile(R / f"new{i}.npz"):
            time.sleep(4)
        audit(i)
