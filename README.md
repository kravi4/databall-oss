# Databall

**Basketball research you can read, question and build on.**

[Research library](research/README.md) · [All 70 papers](research/studies/README.md) · [Paper → code](implementations/INDEX.md) · [Metric explorer](research/metrics/catalog.md) · [Run the analyst](#five-minute-experiment) · [Replicate a study](docs/replication.md)

When a teammate gets easier shots, does the whole offense improve? Databall follows that question from individual possessions to five-player lineups, roster decisions and the limits of what game records can tell us.

> In [Study 069](research/studies/069/main.pdf), the recipient scored more in 11,500 comparisons. In **4,772 of them (41.5%)**, team scoring was flat or lower. That gap is why the analyst checks what happened to the other four players.

## Run the original models

[Native reproduction guide](implementations/native.md) · [Execution status for every paper](implementations/native-coverage.md)

Run the original simulation chain for Studies 039–041, including all three generations of models and their validation controls.

```bash
uv run --script implementations/native.py 041 --out ../assignment
```

[Verify Studies 040 and 042](implementations/native.md#read-the-evidence). The Study 042 six-component RMSE now matches at 4.277 feet after rebuilding the temporal checkpoints with the recorded runtime.

**Start with a real training loop.** This command fits the archived Study 001 lineup networks on synthetic data, reloads their weights, scores 11 held-out seasons in two cohorts and repeats the work through the supplied-data interface.

```bash
python3 implementations/check_prepared.py lineup_folds --out ../lineup-check
```

[Choose a research workflow](implementations/prepared.md) · [See every remaining gap](implementations/native-coverage.md)

All 70 papers have compact workflows. The deeper paths vary. For 50 papers we have exercised archived estimators, transforms or scoring stages, including [Study 054 with a numerical discrepancy](implementations/prepared.md#camera-training-and-evaluation). Studies 043 and 055 have partial training. For 18 the verified path covers simulation inputs, including sample rendering for eight. **Full native reproduction of all 70 remains open.**

## Reconstruct a teammate analysis

Start with game scores, roster roles, lineups and individual actions. This command builds the matched comparisons, trains the shot and player models and evaluates transfer forecasts across twelve simulated seasons. It then repeats the run through the CSV interface and compares the outputs.

```bash
python3 implementations/check_prepared.py historical --out ../history-check
```

See [input definitions and example outputs](implementations/prepared.md#historical-teammate-reconstruction) for your own games.

## Train from observations across all 70 papers

Run from the clone with [uv](https://docs.astral.sh/uv/). The first command generates example observations, fits the selected methods and scores held-out cases. The second accepts your own prepared tables.

```bash
uv run --script implementations/train.py all --out ../fits
uv run --script implementations/train.py all --inputs ../my-observations --out ../my-run
```

**67 workflows fit a model or statistical component.** Three perform direct accounting or tests. The compact suite covers one experiment per paper with shared learners and adaptations. For a full nine-network training and validation run, start with Study 039.

[Training and data guide](implementations/training.md) · [Methods and headers by paper](implementations/training-matrix.md) · [Full Study 039](implementations/training.md#full-study-039-experiment)

## Replay all 70 paper evaluations

From a clone with uv installed, generate fictional inputs and score one comparison per paper.

```bash
uv run --script implementations/reproduce.py all --out ../synthetic-replay
```

Open `../synthetic-replay/README.md` for the results. To evaluate your own forecasts or tracking output, follow the [input guide](implementations/replay.md) and [70-paper recipe list](implementations/recipes.md). Supply one CSV per paper, or choose a single ID such as `070`.

```bash
uv run --script implementations/reproduce.py all --inputs ../my-tables --out ../my-results
```

Each recipe reproduces a selected scoring step. Synthetic predictions demonstrate how the evaluation works. Recreating the published findings also requires the historical samples, original training and study-specific controls.

## Run the research code

Look up any of the **70 papers** in the [implementation index](implementations/INDEX.md). Each entry links to its algorithms, surrounding modules and exhibit code. For a first run, try [five CSV analysis commands](implementations/inputs.md) on synthetic examples or your own records. [Recreate the Study 039 simulation](implementations/README.md#recreate-the-study-039-simulator) without game data.

| Goal | Implementation | Example |
|---|---|---|
| Forecast player outcomes using only earlier labels | [Chronological residual model](implementations/source/veteran/skills_v2/learner.py) | `forecast` |
| Compare two sets of forecasts on identical cases | [Paired historical evaluation](implementations/source/warehouse/history_ab/bench.py) | `history` |
| Estimate player and zone effects relative to expected makes | [Shot conversion model](implementations/source/basketball_intelligence/bi19/shooting.py) | `shots` |
| Measure how much individual lift reaches the team | [Collective scoring](implementations/source/basketball_intelligence/bi22/collective.py) | `collective` |
| Find tracking errors outside a selected pair | [Ten-player evaluation](implementations/source/foundation/sprint35/harness.py) | `tracking` |

## Follow a discovery

Start with Victor Wembanyama and Stephon Castle. Each paper tests a different part of the story. These are historical associations. Changes in lineup, opponent and role can explain them too.

| Question | Evidence | Read and extend |
|---|---|---|
| Did Castle get more shots? | He took 5.6 fewer per 100 possessions alongside Wembanyama. Estimated value per attempt rose by 0.143 points. | [063 · Shot mix](research/studies/063/main.pdf) · [Source](research/studies/063/main.tex) |
| Who set up the dunks? | Wembanyama received assist credit on 8 of 20 on-court attempts. The remaining plays need a closer look. | [064 · Finishing](research/studies/064/main.pdf) · [Source](research/studies/064/main.tex) |
| Would an analyst discover this on its own? | The lead ranked 8,322nd. Close twos took 49 of the top 50 slots. | [065 · Discovery](research/studies/065/main.pdf) · [Source](research/studies/065/main.tex) |
| Did a broader search help? | Mixing shot categories produced a more varied shortlist with the same 23 practical repeats out of 50. | [068 · Retrieval](research/studies/068/main.pdf) · [Source](research/studies/068/main.tex) |

**Try the next test.** Can you recover a hidden dunk connection in fictional data and then find the game that most challenges it? [Run the local analyst](#find-a-relationship-and-try-to-disprove-it).

## Explore the library

The 70 numbered working papers include abstracts, PDFs, editable LaTeX and figure files. The [49 supporting volumes and notes](research/notes/README.md) include overlapping editions, research protocols and engineering audits. Historical work spans seasons ending 2015–2026. Each study defines its own sample.

| I want to understand… | Start here | Go deeper |
|---|---|---|
| Teammate effects and offensive value | [Teammate impact](research/studies/teammate-impact.md) | [Passing](research/metrics/passing.md) · [Shooting](research/metrics/shooting.md) · [Lineup synergy](research/metrics/lineup-synergy.md) |
| Whether a player fits a new roster | [Player value and roster decisions](research/studies/player-value-roster-decisions.md) | [V1–V13 model comparisons](research/versions/README.md) |
| What a broadcast can actually measure | [Broadcast tracking](research/studies/broadcast-tracking.md) | [Positioning](research/metrics/positioning.md) · [Off-ball movement](research/metrics/off-ball.md) |
| Simulating ten players at once | [Basketball world models](research/studies/basketball-world-models.md) | [World-model protocol](research/notes/world-model.pdf) |
| How errors change a result | [Historical data quality](research/studies/historical-data-quality.md) | [Validation](research/metrics/validation.md) · [Research standard](research/standard.md) |
| How to design an analyst agent | [16 architecture chapters](research/platform/README.md) | [Mathematical framework](research/notes/intelligence.pdf) · [60 measurement cards](research/metrics/dictionary.md) |

Search the library without installing the toolkit. The benchmark command recalculates six published model comparisons from aggregate losses.

```bash
git clone https://github.com/kravi4/databall-oss.git
cd databall-oss
python3 research/tools/library.py --search "castle"
python3 research/tools/library.py --benchmark
python3 research/tools/library.py --check
```

### What can I run today?

- **Public toolkit.** Run 24 directional rates, an assist network, offensive and defensive regularized adjusted plus-minus (RAPM), local analyst reports and held-game evaluation on two synthetic datasets or compatible records you supply.
- **Research catalog.** Explore [373 metric designs](research/metrics/catalog.md) across 15 families. The [4,476 metric-season entries](research/metrics/metric_season_coverage.csv) describe evidence requirements and coverage. A design can still lack observations, implementation or validation.
- **Reproduction.** [Rebuild the manuscripts](docs/replication.md) and recalculate selected decisions. Full historical reruns require separately authorized data, upstream artifacts and study-specific environments. See [reproduction limits](implementations/README.md). Original feeds, video and private infrastructure stay outside this repository.

## Five-minute experiment

Use Python 3.12. From the repository root, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install .
python implementations/examples.py collective | python implementations/run.py collective -
python -m databall examples/synthetic.csv --pair 1 2
python -m databall examples/synthetic.csv
python -m unittest discover -s tests -v
```

The collective example measures scoring redistribution. The named pair command asks how player 2 scores when player 1 is present. The unnamed lineup command fits RAPM for every player. Both analyses run offline after installation.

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

Follow the [data contract](docs/data.md). Use data you have permission to analyze. Keep original feeds, footage, credentials and player-level exports outside this repository. The example CSVs contain fictional observations.

## Build on the research

Pick a [metric](research/metrics/README.md), fill out the [experiment template](docs/experiment.md) and use the [code map](docs/replication.md) to find the estimator and tests. Include a case where the metric should fail.

Useful next contributions include schedule-aware comparisons, uncertainty for player ratings and additional synthetic scenarios that break naive metrics. See [contributing](CONTRIBUTING.md) and [security](SECURITY.md).

Released under [Apache 2.0](LICENSE). No affiliation with a professional league or data provider.
