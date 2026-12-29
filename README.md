# Databall

**When one player scores more, does the team gain anything?**

Databall is a Python toolkit for studying basketball lineups with reproducible, possession-level evidence. Start with two teammates, compare scoring when they share the floor and when they play apart, and check how much the rest of the offense changes.

Databall 0.2 includes a local analyst, 24 directional scoring and opportunity rates, an assist network, offensive and defensive regularized adjusted plus-minus (RAPM), and a research runner that evaluates scouting leads on later games. Two fictional datasets let you try the workflow offline after installation.

[Analyst and research guide](docs/research.md) · [Data contract](docs/data.md) · [Methods](docs/methods.md) · [Contributing](CONTRIBUTING.md)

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

## Find a relationship and try to disprove it

The second example deliberately routes extra dunk attempts from player 1 to player 2. See if the analyst can recover that connection without naming either player.

```bash
python -m databall examples/events.csv --ask "top dunk credit" --markdown
python -m databall examples/events.csv --ask "compare 1 to 2 dunk" > evidence.json
python -m databall examples/events.csv --network > assists.json
python -m databall examples/events.csv --study 20 study-demo
```

The analyst finds player 1 → 2, traces 173 credited baskets across all shot types, identifies the least supportive game and checks the relationship with another teammate on court. The separate study freezes rankings on 20 games and tests them on 12 later games. None of the 1,008 synthetic hypotheses pass the full correction. A useful scouting lead can still have weak statistical support.

```text
possession CSV ── validate lineups, scoring and event identities
       |
       +── named pair ── overlap ── scoring, shot mix, evidence
       +── all pairs ─── rank ───── challenge the strongest lead
       +── study ─────── freeze ─── held games, baselines, uncertainty
       +── lineups ───── RAPM ───── offensive and defensive estimates
```

See [the walkthrough](docs/research.md) for the supported question syntax, abstentions, evidence fields and research assumptions. The analyst uses fixed local tools. It needs no hosted model.

## Bring your own data

Follow the [data contract](docs/data.md). Use data you have permission to analyze. Keep original feeds, footage, credentials and player-level exports outside this repository. Only fictional examples ship here.

## Where we want to go

Useful next contributions include schedule-aware comparisons, uncertainty for player ratings and additional synthetic scenarios that break naive metrics. See [contributing](CONTRIBUTING.md) and [security](SECURITY.md).

Released under [Apache 2.0](LICENSE). No affiliation with a professional league or data provider.
