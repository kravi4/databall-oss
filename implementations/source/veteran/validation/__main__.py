"""Local-only validation entry point."""

import argparse
import json
from pathlib import Path
from .snapshot import STORE, require, digest, verify
from .run import publish, check
from .shadow import ledger, submit, resolve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=["run", "replay", "check", "submit", "resolve", "status"]
    )
    parser.add_argument("--file", type=Path)
    parser.add_argument("--receipt")
    parser.add_argument("--study")
    args = parser.parse_args()
    if args.command in ("run", "replay"):
        publish(args.command == "replay")
        return
    ptr = json.loads((STORE / "current.json").read_text())
    path = STORE / "runs" / ptr["vintage"]
    require(digest(path / "release.json") == ptr["release"], "release mismatch")
    if args.command == "check":
        check(path)
        verify(STORE / "vintages" / ptr["vintage"], ptr["vintage"])
        print(ptr)
        return
    if args.command == "status":
        with ledger(STORE / "shadow.sqlite") as db:
            key = args.study or ptr["study"]
            n, resolved = db.execute(
                "SELECT count(*),count(outcome.receipt) FROM package LEFT JOIN outcome USING(receipt) WHERE package.study=?",
                (key,),
            ).fetchone()
            print(
                json.dumps(
                    {
                        "study": key,
                        "packages": n,
                        "resolved": resolved,
                        "pending": n - resolved,
                        "mode": "shadow only",
                    }
                )
            )
        return
    require(args.file, "supply a JSON file")
    data = json.loads(args.file.read_text())
    db = ledger(STORE / "shadow.sqlite")
    try:
        if args.command == "submit":
            require(args.study, "choose a locked study")
            print(json.dumps(submit(db, args.study, data)))
        else:
            require(args.receipt, "missing receipt")
            resolve(db, args.receipt, data)
    finally:
        db.close()


if __name__ == "__main__":
    main()
