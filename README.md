# Databall

**When one player scores more, does the team gain anything?**

Databall is a Python toolkit for studying basketball lineups with reproducible, possession-level evidence. Start with two teammates, compare scoring when they share the floor and when they play apart, and check how much the rest of the offense changes.

This first release includes a game-matched teammate comparison, offensive and defensive regularized adjusted plus-minus (RAPM), a CSV validator, and a synthetic league fixture. The examples require no credentials, external data feeds or hosted model.

## Five-minute experiment

Use Python 3.12. From the repository root, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python -m databall examples/synthetic.csv --pair 1 2
python -m databall examples/synthetic.csv
python -m unittest discover -s tests -v
```

The first command after installation asks how player 2 scores when player 1 is present. The second fits RAPM for every player. Both analyses run offline after installation.

| Synthetic example | Player 1 off | Player 1 on | Change per 100 possessions |
|---|---:|---:|---:|
| Player 2 | 23.85 | 38.38 | +14.53 |
| Everyone else on offense | 74.27 | 63.22 | −11.05 |
| Team | 98.11 | 101.60 | +3.49 |

The generator deliberately gives player 2 more opportunities alongside player 1. The team change has a wide 95% game-bootstrap interval of roughly −18 to +27. An analyst should investigate where the shots came from before claiming the lineup improved. Figures are rounded independently.

## How the analysis works

```text
possession CSV
      |
      +-- validate game keys, ten distinct players and scoring
      |
      +-- compare teammates --> matched games --> scoring and uncertainty
      |
      +-- fit RAPM ----------> offense, defense and exposure
```

Try reversing the direction with `--pair 2 1`. The recipient changes, so the eligible possessions can change too. See [the research note](docs/methods.md) for assumptions, equations and failure modes.

## Bring your own data

Follow the [data contract](docs/data.md). Use data you have permission to analyze. Keep original feeds, footage, credentials and player-level exports outside this repository. Only fictional examples ship here.

## Where we want to go

We want an analyst to trace a basketball claim back to individual possessions and actively search for counterexamples. Useful next contributions include schedule-aware comparisons, uncertainty for player ratings and additional synthetic scenarios that break naive metrics. See [contributing](CONTRIBUTING.md) and [security](SECURITY.md).

Released under [Apache 2.0](LICENSE). No affiliation with a professional league or data provider.
