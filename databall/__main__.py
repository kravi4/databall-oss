import argparse
import json
from pathlib import Path

import pandas as pd

from .analyst import compare
from .lineups import rapm, COLUMNS
from .metrics import BASE, DETAIL, Panel, network
from .investigator import ask, markdown
from .research import write_bundle, freeze, score


def main():
    parser = argparse.ArgumentParser(description="Analyze local basketball possessions")
    parser.add_argument("file", nargs="?")
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--pair", type=int, nargs=2, metavar=("SOURCE", "TARGET"))
    action.add_argument("--metrics", action="store_true")
    action.add_argument("--network", action="store_true")
    action.add_argument("--ask", metavar="QUESTION")
    action.add_argument("--study", nargs=2, metavar=("LAST_TRAIN_GAME", "DIRECTORY"))
    action.add_argument("--freeze", type=int, metavar="LAST_TRAIN_GAME")
    action.add_argument("--evaluate", type=Path, metavar="PLAN_JSON")
    parser.add_argument("--markdown", action="store_true")
    args = parser.parse_args()
    if args.markdown and not args.ask:
        parser.error("--markdown requires --ask")
    try:
        if args.metrics:
            print(json.dumps({"base": BASE, "event": DETAIL}, indent=2))
            return
        if not args.file:
            parser.error("Provide a possession CSV")
        data = pd.read_csv(args.file)
        if args.network:
            result = network(Panel(data))
        elif args.ask is not None:
            result = ask(data, args.ask)
            if args.markdown:
                print(markdown(result))
                return
        elif args.study:
            result = write_bundle(data, int(args.study[0]), args.study[1])
        elif args.freeze is not None:
            result = freeze(data, args.freeze)
        elif args.evaluate:
            result = score(data, json.loads(args.evaluate.read_text()))
        else:
            Panel(data)
            if not args.pair:
                print(rapm(data[COLUMNS]).round(3).to_string())
                return
            result = compare(data[COLUMNS], *args.pair)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
