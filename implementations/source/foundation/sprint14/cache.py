from assoc import *

tests = [
    ("original", 0),
    ("original", 1),
    ("original", 2),
    ("hard", 0),
    ("transfer", 0),
    ("transfer", 1),
    ("transfer", 2),
    ("zone", 0),
]
if __name__ == "__main__":
    for name, level in tests:
        makecase(name, level)
