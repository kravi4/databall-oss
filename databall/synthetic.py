"""Generate fictional possessions without fetching any data."""

import csv
import random
import sys

from .lineups import COLUMNS


def generate(stream):
    rng = random.Random(120)
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(COLUMNS)
    for game in range(1, 17):
        for possession in range(1, 81):
            left = rng.sample(range(1, 9), 5)
            right = rng.sample(range(11, 19), 5)
            attack, defense = (left, right) if possession % 2 else (right, left)
            together = 1 in attack and 2 in attack
            shooter = 2 if together and rng.random() < 0.18 else rng.choice(attack)
            points = rng.choice([2, 2, 3]) if rng.random() < 0.46 else 0
            out.writerow(
                [
                    game,
                    possession,
                    (game + possession) % 2,
                    *attack,
                    *defense,
                    shooter if points else 0,
                    points,
                ]
            )


if __name__ == "__main__":
    generate(sys.stdout)


def generate_events(stream, games=32):
    """Fictional experiment with a shooting opportunity redistributed to player 2."""
    from .metrics import EXTRA

    rng = random.Random(220)
    out = csv.writer(stream, lineterminator="\n")
    out.writerow(COLUMNS + EXTRA)
    for game in range(1, games + 1):
        for possession in range(1, 121):
            left = rng.sample(range(1, 9), 5)
            right = rng.sample(range(11, 19), 5)
            attack, defense = (left, right) if possession % 2 else (right, left)
            linked = 1 in attack and 2 in attack and rng.random() < 0.24
            actor = 2 if linked else rng.choice(attack)
            kind = 4 if linked else rng.choices(range(1, 7), [24, 15, 32, 5, 10, 14])[0]
            fta = 2 if kind == 5 else 0
            pts = 0
            passer = 0
            if kind <= 4 and rng.random() < [0.58, 0.41, 0.35, 0.81][kind - 1]:
                pts = 3 if kind == 3 else 2
                if linked:
                    passer = 1
                elif rng.random() < 0.55:
                    passer = rng.choice([p for p in attack if p != actor])
            if fta:
                pts = sum(rng.random() < 0.75 for _ in range(fta))
            out.writerow(
                [
                    game,
                    possession,
                    (game + possession) % 2,
                    *attack,
                    *defense,
                    actor if pts else 0,
                    pts,
                    actor,
                    kind,
                    passer,
                    fta,
                ]
            )
