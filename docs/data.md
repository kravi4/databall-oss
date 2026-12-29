# Possession contract

One offensive possession per CSV row. All columns are required integers in this exact order.

```text
game,possession,home,o1,o2,o3,o4,o5,d1,d2,d3,d4,d5,scorer,pts
1,1,1,1,2,3,4,5,11,12,13,14,15,2,3
1,2,0,11,12,13,14,15,1,2,3,4,5,0,0
```

* The positive game and possession IDs jointly form a unique key. Keep player IDs positive and stable across games.
* Home is 1 when the offense is at home and 0 when away.
* Supply five distinct offensive players and five distinct defenders. No player may occupy both sides.
* A scoreless possession has zero points and scorer 0. Otherwise the scorer must be one of the five offensive IDs.
* This version assumes one scoring player and one lineup per possession. Exclude unresolved substitutions, mixed scoring and administrative points with explicit accounting. Never duplicate a possession to fit the format. Analyze one coherent competition and season at a time.

The shipped example was generated with Python 3.12 using `python -m databall.synthetic > examples/synthetic.csv`. It uses fictional IDs, a seeded random process and no source data. Do not attach proprietary feeds to issues or pull requests.

## Optional terminal-event schema

[events.csv](../examples/events.csv) appends exactly four columns to the basic schema, in the following order. Use this format only when a single terminal event accounts for the possession.

| Column | Meaning |
|---|---|
| actor | Offensive ID taking the shot, free throw trip or turnover, even on a miss |
| kind | 1 non-dunk rim attempt, 2 other two, 3 three, 4 dunk, 5 free throw trip, 6 turnover |
| passer | One credited offensive assister on a made field goal, or 0 if unassisted |
| fta | 1–3 for a free throw trip and 0 otherwise |

Never use 0 to stand for unknown assist coverage. A shooter must match the scorer on makes. On misses and turnovers the scorer is 0. A turnover awards no points. Free throw points cannot exceed attempts. The validator rejects assists on misses, self-assists, invalid shot values and off-court actors.

This contract cannot represent every play. Do not flatten multiple attempts, an and-one or a multi-scorer possession into one event to force coverage. Document exclusions and selection bias. Use comparable games and stable identifiers. For sequential studies assign globally unique increasing game numbers in actual availability order, never split a game or put simultaneous games on opposite sides of a cutoff. If the source lacks release times, label the analysis retrospective.

To regenerate the 3,840-row event example, run

```bash
python -c 'import sys; from databall.synthetic import generate_events; generate_events(sys.stdout)' > examples/events.csv
```

The generator deliberately routes additional dunk attempts from player 1 to player 2. Neither their effect size nor the scoring distribution is calibrated to a real league.
