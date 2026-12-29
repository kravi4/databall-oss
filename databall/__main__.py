import argparse
import json

import pandas as pd

from .analyst import compare
from .lineups import rapm


def main():
    parser = argparse.ArgumentParser(description="Analyze a local possession CSV")
    parser.add_argument("file")
    parser.add_argument("--pair", type=int, nargs=2, metavar=("SOURCE", "TARGET"))
    args = parser.parse_args()
    try:
        data = pd.read_csv(args.file)
        if args.pair:
            print(json.dumps(compare(data, *args.pair), indent=2))
        else:
            print(rapm(data).round(3).to_string())
    except (ValueError, OSError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
