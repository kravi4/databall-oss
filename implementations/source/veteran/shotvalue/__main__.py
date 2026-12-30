"""Offline rebuild from the existing local court and league caches."""

from . import (
    aggregate,
    attention,
    evaluate,
    explorer,
    extract,
    geometry,
    profiles,
    quality,
    league,
    zones,
    scorecard,
)


def main():
    for task in [
        extract.run,
        quality.run,
        attention.run,
        zones.run,
        geometry.run,
        aggregate.run,
        profiles.run,
        evaluate.run,
        league.run,
        scorecard.run,
        explorer.build,
    ]:
        print(task.__module__, flush=True)
        task()


if __name__ == "__main__":
    main()
