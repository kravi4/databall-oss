# Train, predict and evaluate

[All 70 methods and CSV headers](training-matrix.md) · [Source index](INDEX.md) · [Scoring formulas](recipes.md) · [Manuscripts](../research/studies/README.md)

## Run from a fresh clone

Install [uv](https://docs.astral.sh/uv/), then run from the repository root. The script requests Python 3.12 and pinned numerical libraries including CPU PyTorch on Linux. The first invocation downloads dependencies. Training reads local files and needs no service account, GPU or database. Choose a new directory outside the checkout on each run.

```bash
uv run --script implementations/train.py all --out ../fits
```

Open `../fits/README.md` for the scoreboard. Replace `all` with a paper ID for a single study. For example, this fits five negative-binomial models and then repeats the experiment through the external CSV reader.

```bash
uv run --script implementations/train.py 068 --out ../discovery
uv run --script implementations/train.py 068 --inputs ../discovery/inputs --out ../refit
diff -r ../discovery/predictions ../refit/predictions
```

### What ran

| Scope in report | Papers | Interpretation |
|---|---:|---|
| original fit | 3 | 001, 023 and 068 call the archived training routines with prepared local features. |
| original component | 1 | 064 fits shot offsets and reports their Brier scores separately from its matched dunk calculation. |
| component | 54 | A selected learner, architecture or shared baseline reconstructed with compact inputs, controls or optimization. See exceptions below. |
| adaptation | 9 | A new estimator exercises the endpoint with a reduced feature set. |
| accounting | 3 | 061, 065 and 069 compute matched contrasts, sign tests or team accounting without training a predictor. |

The suite answers whether the selected computation can run on new observations. A passing result does **not** recover the paper's original data, every comparator, upstream feature engineering, search space, sample size or findings. Some papers share a model. The published reference and challenger names in [endpoints.psv](endpoints.psv) belong to the historical experiments. Use the method and scope fields in the run report to identify the new experiment. To inspect the complete study sources, follow the [original code map](INDEX.md).

## Bring your own observations

Start with the generated `inputs` folder. Create a separate directory and replace each table with your own authorized data using the [exact headers](training-matrix.md). For a single paper only its files are needed. A missing table fails the run. There is no automatic substitution of generated rows.

```bash
uv run --script implementations/train.py all --inputs ../my-observations --out ../my-run
uv run --script implementations/reproduce.py all --inputs ../my-run/predictions --out ../rescore
```

Use UTF-8 CSV, a single header, finite values, unique keys and no blanks. Identifiers are strings. Preserve leading zeros. Set `split` to `train` or `test` for the compact runner. Keep the test population untouched while choosing features and hyperparameters. Partition by game before constructing rows. Audit repeated players, team seasons, opportunity support and labels revised after the cutoff. CSV validation cannot establish feature availability or data rights.

### Player, roster and market tables

* For a concrete example, make each 002 row one move. Supply an immutable case key, ending season, realized points plus rebounds plus assists, an earlier projection in the same units and three numeric features known at decision time. For example use prior minutes, age and receiving-team pace. Record the definitions alongside your data. Keep the last seasons for testing. The residual learner standardizes on training rows, clips at four standard deviations, fits regularized deviations from the prior and checks predictions against a separate linear solve.
* Other general tables share these columns. Use at least eight earlier training cases per target with varying features. The compact runner freezes a single forecast origin. A panel also requires target IDs. Use positive weights for weighted rows, roster groups for minutes, phase labels for predictive draws, binary 0/1 outcomes for binary tasks and integer class IDs for multiclass tasks. Supply all classes in training. The stability experiment also consumes defense and second-half labels. Interval widths use the training residual quantile, so coverage needs independent assessment.
* 001 has ten rows per case, offense in slots 0–4, defense in 5–9. Repeat the same positive exposure weight, home indicator and scoring per 100. Provide the 16 player features at the forecast date. The additive player offsets are zero here. 023 needs 29 distinct destination options and one chosen row per case. Preserve complete choice sets.
* 034 operates on prepared image proposals with confidence, contrast, a binary match and the repeated true count for each image. It fits a calibration layer. Training a pixel detector requires images and separate annotations.

### Motion tables

Each play contains 40 consecutive frames at 5 Hz, five players in slots 0–4, their opponents in 5–9 and the ball in 10. Supply complete ground truth in feet on the 94 by 50 court, zero-based frames and a stable scenario per play. The runner creates gaps from these coordinates. Use disjoint plays and stable identities throughout. Match the synthetic scenario conventions when evaluating scenario-specific endpoints.

* The broadcast experiments hide the middle 20 frames of one player. Fixed valid identity tokens isolate positional error. No video decoding, OCR, camera calibration or player detection occurs.
* Compact 039 uses one JEPA seed and mask design. 040–049 hide one entire track and use the other players and ball. 044–045 initialize without private checkpoints.
* Pair recovery uses sparse sightings and offline interpolation, generally every fifth frame plus the last. 056 also removes the first sighting. 052 learns residuals between sightings. 058, 060 and 067 reuse a regression head on track residuals, so they cannot establish lens performance. 062 and 066 choose between two identity hypotheses. 070 adds a learned blend to the ten-player diagnostic. Whole-path metrics include anchor frames. These are offline reconstruction tasks and can use future sightings.
* Compact inputs are held in memory. Start with the templates before scaling to large cohorts. The synthetic generator supplies controlled movement, not calibrated league frequencies.

### Teammate tables

Each directed pair ID maps to source i and recipient j. Provide one row per pair, game and arm, with arm 0 absent and 1 present. Use equal positive matched possession mass n per arm. Split by game with the same pairs in both periods. Build the matched support before aggregating. Count recipient points, attempts, field points (fg), dunk, rim, cut, layup and lob attempts, direct dunk credits, total team points and source points. Channels may overlap. Source points and direct credits must vanish in the off arm.

063 estimates a recipient field-points prior with ten pseudo-attempts. Avoid duplicating recipient opportunities across pairs when preparing that prior. 064 additionally requires independent shot rows in `064-shots.csv` with shooter j, zone 0–6, binary hit and pre-shot probability strictly between zero and one. 065 and 068 compare earlier signals with later game contrasts. The compact posterior uses one shared competition, tier and context. Supply multiple games per split. 069 needs opponent ID, shots, throws, losses, free throw attempts and credited points. Preserve signed team accounting. On/off differences alone do not identify causal effects.

## Full Study 039 experiment

```bash
uv run --script implementations/replay39.py ../nine-networks --train
```

This runs the archived simulator, training and scoring programs. It generates 192 training, 32 validation and 64 test plays, trains JEPA, supervised and no-physics variants at seeds 17, 27 and 41, chooses controls on validation and scores two test masks. Inspect `evidence/results.json`, `evidence/training.json` and `arrays/`. The original trainer enforces a 180-second time budget per fit. Results can differ across numerical platforms.

For your own data, use the 039 header and include a third split called `validation`. Supply two equally sized scenario groups per split. The adapter alternates them in lexical order for the archived scorer. Record the scenario order in `evidence/inputs.json`. The adapter applies the archived observation corruption to complete coordinates. Supply independently checked trajectories.

```bash
uv run --script implementations/replay39.py ../my-nine --train --inputs ../my-tracks/039.csv
```

## Audit and extend

```bash
python3 -B implementations/train_extract.py
uv run --script implementations/train.py --test
uv run --script implementations/train.py --guide | diff implementations/training-matrix.md -
(cd ../fits && shasum -a 256 -c SHA256SUMS)
```

The compact runner records input and source hashes, dependency versions and study IDs in `manifest.json`. Each numbered folder has a report with split counts and evaluation statistics. Depending on the method it may also have neural weights, objective traces, coefficients or priors. Some routines only retain forecasts or preprocessing state. Refit from the original input for a complete replay. Compare prediction files within one environment. Binary checkpoint metadata can vary. Keep fitted artifacts, identifiers and row-level predictions private.

[train_extract.py](train_extract.py) checks source digests and extracts named definitions without running historical batch jobs. Each kernel includes source locations. It removes checkpoint loads for two cold starts and redirects camera output. Edit the extraction recipe and regenerate with `--write` when changing a kernel. Extend [train_tables.py](train_tables.py), [train_motion.py](train_motion.py) or [train_team.py](train_team.py) and the scope map in [train.py](train.py) together. Add a test that changes held-out outcomes without changing predictions, compare against a named original implementation, and document remaining differences before upgrading a scope label.
