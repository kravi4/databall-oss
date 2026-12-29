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
            shooter = 2 if together and rng.random() < .18 else rng.choice(attack)
            points = rng.choice([2, 2, 3]) if rng.random() < .46 else 0
            out.writerow([game, possession, (game + possession) % 2, *attack,
                          *defense, shooter if points else 0, points])


if __name__ == "__main__":
    generate(sys.stdout)
