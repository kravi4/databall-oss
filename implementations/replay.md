# Reproduce a study evaluation

[70 recipes and CSV headers](recipes.md) · [Paper code](INDEX.md) · [Scorers](replay_stats.py) · [Tracking evaluation](replay_motion.py) · [Synthetic generator](replay_data.py)

Run from the repository root. The first command runs every recipe and writes examples. The second uses the prepared-data path on those same files. The third shows how to substitute a single table.

```bash
uv run --script implementations/reproduce.py all --out ../examples-70
uv run --script implementations/reproduce.py all --inputs ../examples-70/inputs --out ../round-trip
uv run --script implementations/reproduce.py 069 --inputs ../my-tables --out ../my-069
```

The script declares Python 3.12, NumPy 2.3.5, pandas 2.2.3 and SciPy 1.17.0. The first uv invocation may download dependencies. With an installed environment use `python implementations/reproduce.py` in place of `uv run --script implementations/reproduce.py`. The scoring code reads local files and works offline. Choose a fresh directory outside the checkout with an existing parent.

## What this reproduces

Each recipe runs a selected evaluation from a paper. The public implementations share scoring functions when the statistical question is the same. Some call original functions, including the distribution score, chronological research comparisons, support floor, identity checks and dependence correction. Others are smaller adaptations. The [recipe map](endpoints.psv) fixes the endpoint and reference comparison for each paper.

Synthetic mode produces fictional outcomes, model predictions and errors. Model names in the reports identify the intended roles. The generator does not fit those named models. Prepared mode scores the predictions, observations or sufficient statistics you supply. Neither mode regenerates the original historical records, model training, all paper tables, original uncertainty analyses or formal scientific decisions.

For actual end-to-end simulation code see [Study 039](README.md#recreate-the-study-039-simulator). For model fitting components including chronological residual learning and shot conversion see [the five component workflows](inputs.md). For study-specific training, feature reconstruction, approval and asset requirements use the [original source map](INDEX.md).

## A worked example

Run `uv run --script implementations/reproduce.py 069 --out ../team-demo`. Open `../team-demo/inputs/069.csv`. There are two games with 50 matched possessions each. The recipient gains three points in one game and two in the other. The team loses a point in one game and gains a point in the other. The report records one positive recipient, one offset and zero team lift.

Copy that CSV to a separate directory. Increase both values in the total column by one and rerun with the new directory as `--inputs`. Team lift becomes two per 100 and the offset count falls to zero. The recipient rate stays at five. In real data reconcile those additional points to scoring records.

## Outputs and checks

- **README.md** summarizes one statistic per paper. Positive loss differences mean higher error. Positive continuity and recall differences mean better recovery.
- **NNN.json** records the endpoint, intended arms, code links, input hash, row count and full evaluation output. Prepared runs do not copy source tables. Results can include your target, phase and scenario labels, so keep them private when necessary.
- **manifest.json** records dependency versions, selected IDs, mode and SHA-256 fingerprints of runner code. **SHA256SUMS** covers the reports, manifest and generated examples. Run `shasum -a 256 -c SHA256SUMS` inside the output directory. For comparisons across modes compare the results and input hashes. The manifests deliberately differ.
- **inputs/** exists only for synthetic runs. Supply one file per selected paper named `001.csv` through `070.csv`. Use the [exact headers](recipes.md), UTF-8, finite numeric fields and no missing cells. IDs are strings. Avoid patient, account or private provider identifiers. The runner checks all required files before scoring. Failed runs leave no published output folder.

## Preparing your own evaluation

Freeze the evaluation units, upstream predictions, exclusions, arms and thresholds before looking at scores. Retain one consistent eligible population for both arms. Restrict features to what was available at prediction time. The runner cannot independently establish chronology from scores, detect selection bias or confirm rights to your source.

### Forecasts and decisions

- **rmse, weighted, panel** use observed outcome, reference estimate and challenger estimate in the same units per case. Weighted rows require positive exposure w. Panel rows are unique by case and target. The summary counts targets with lower challenger error. For lineup studies, select first appearances upstream.
- **minutes** requires unique player-game cases and a roster identifier unique to one regulation team-game. Actual minutes must sum to 240 with no player over 48. Study 006 projects positive candidate workloads onto the 240-minute budget using the public equal-curvature allocator. Study 003 scores supplied predictions directly. Omit overtime.
- **draws** uses equal-weight paired samples per case and a fixed actual outcome and transaction phase. Report empirical continuous ranked probability score, central 90% coverage and loss counts among positive challenger selections. Use matching monetary units throughout.
- **binary, annual** require a zero or one outcome and probabilities in [0,1]. Annual averages season-specific Brier scores equally. For 022 include only rows with known participation.
- **rank, multi** use one row per option, exactly one observed choice per case. Rank reports top-five retrieval by descending score with lexical option tie breaks. Multi requires complete probability vectors and sums squared errors across categories before averaging cases.
- **interval** uses margin forecasts, lower and upper limits for the challenger and ISO timestamps issued strictly before closed. Report empirical coverage, mean width and both RMSEs. This timing check cannot certify a prospective study.
- **stability** uses control and candidate as first-half offense and defense estimates and the two named second-half columns for corresponding estimates from disjoint games. The two correlations describe separate skills. Use one case per player-season. The public calculation pools the submitted rows.
- **history** follows [paired rescoring](inputs.md#history--study-038-paired-rescoring) with a unique case ID. Use 2–15 seasons. Relative gain is null at zero reference error.

### Motion and film

- **span** is one named player across consecutive frames. Enter one row for every reference position, including missed detections. x,y are truth in feet. rx,ry and ax,ay are the reference model and challenger coordinates. A validity flag of zero marks an abstention. Use numeric placeholders and a placeholder token on those rows. A retained span requires every position within five feet and one continuous token. Study 037 includes an explicitly optimistic, two-arm point oracle ignoring token switches.
- **detection** starts after one-to-one matching on images at a shared declared threshold. Supply labeled person counts, total boxes and matched hits per arm. The scorer pools counts for recall and F1.
- **single, pair, ten, masked** use exactly 40 aligned samples per play, frames 0–39 at five Hz, fixed identity slots starting at 0 and a constant scenario tag per play. Supply one, two, ten or eleven slots respectively. For masked, the last slot is the ball. Hidden is 1 on evaluated frames and must be 1 everywhere except the masked recipe. No reassignment to truth is allowed. Use complete finite coordinate predictions in court feet. Report failed or unsupported plays separately when no trajectory exists.
- The synthetic motion generator uses Study 039 plays with seeded cumulative errors. The two simulated systems share truth. Continuous success requires all evaluated points within five feet. The worst tenth averages the largest per-play maximum errors, rounding the count up. The exploratory percentile interval uses 1,024 paired play resamples. It assumes independent plays. Separate repeated seeds before interpretation. Study 070 also scores slots 0 and 1 against the full ten.

### Teammates

- **volume, efficiency, finishing** require two arms per ordered pair and game with equal matched mass n. Use arm 1 for together and 0 for apart. Supply weighted points, field attempts, field-goal points fg, expected field-goal points expected, dunk attempts and dunks directly assisted by the source. Direct must be zero when absent. Use the same mass for all outcomes. Each arm needs 200 possessions, ten games and eight effective games using squared total mass divided by summed squared game masses. Efficiency also needs attempts on both sides. Lifts average supported pairs equally.
- **search, balanced** use a complete pair-by-channel grid. Provide discovery lift delta per 100, its standard error se, matched mass, game count, effective games, positive and negative game counts, plus a binary novelty flag. Held is later lift per 100. Held-prefixed columns refer to disjoint games. Ties contribute to game counts only. For balanced supply posterior location theta, positive posterior deviation sigma and positive channel scale on the original [ranking scale](source/basketball_intelligence/bi21/rank.py).
- Search compares magnitude with support-aware ranking. Balanced compares global and interleaved posterior utility. Both count repeats in at most 50 leads. A practical repeat has the original sign and at least one unit of held lift. The full submitted grid enters Benjamini–Yekutieli adjustment, using one-sided held-game sign probabilities and p=1 for unsupported tests. Eligibility is at least 4 discovery games, 3 effective games and 30 mass. Testing also needs nonzero discovery direction, 3 held games, 2 effective and 20 mass. These scores do not imply causation.
- **collective** uses the [game contrast contract](inputs.md#collective--study-069-teammate-displacement). The runner receives signed counts, not raw possessions or rates. The summary counts cases where recipient lift is positive and team lift nonpositive.

## Maintaining the suite

From `implementations/`, run `python -m unittest test_reproduce` and `python guide.py`. Tests rebuild the synthetic suite twice, replay every emitted table as prepared data and compare the 70 headline values to [fixed regression expectations](expected.json). These values were captured from the public fixtures. They detect changes and do not validate historical model accuracy. For deliberate changes review the endpoint, hand-check examples and regenerate the page with `python guide.py --write`.
