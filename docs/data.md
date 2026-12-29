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
