# From a paper to a working experiment

[All 70 papers](native-coverage.md) · [Earlier native runners](native.md) · [Compact training](training.md) · [Source index](INDEX.md)

The easiest way to contribute is to reproduce one table, change one input, and inspect what moved. Use Python 3.12 and uv. Start at the repository root. Run locally on a CPU with fresh directories outside the checkout. The first invocation installs dependencies. Generated data, checkpoints and local databases belong outside Git.

## Refit twice with one command

```bash
python3 implementations/check_prepared.py rotations --out ../rotation-check
```

The first run writes a synthetic fixture and fits the models. The second process reads that fixture through the supplied-input interface. Inspect `verified.json` for the hashes of the compared tables. A missing table or mismatch stops the check. This verifies the interface and deterministic results on one machine. Independent real-data validation requires a separate population and a suitable reference.

| Family argument | Paper IDs | Input to supply with the individual script | Inspect first |
|---|---|---|---|
| lineup_folds | 001 | lineups.csv | scores.csv |
| acquisitions | 005, 008, 010, 016, 017, 028 | directory with cases.csv and 023.csv | paired.csv, risk.csv, choice.csv |
| rotations | 003, 006, 007, 011–013, 018, 024 | rosters.csv | possessions.csv, insertions.csv |
| identities | 014, 019, 021, 025, 035–037 | directory with trajectories.npz | results/gate.csv, errors.csv |
| season_replay | 022, 027, 031–033 | directory with possessions.csv, boxes.csv, coaches.csv, schedule.csv | profiles.csv, edges.csv, hazard.csv, replay.csv |
| historical | 061, 063, 064, 069 | games, controls, actions and roles CSVs | flow.csv, results/rates.csv, results/predictions.csv |
| relationships | 061, 063, 064, 069 | directory with pairs.csv, attempts.csv, investigations.csv | rates.csv, shot2026.parquet, predictions.csv |
| worlds | 044 in CI | directory with 044/panel.npz | 044/result.json |

To train directly on your data, use the script with the same name as the family. For example, make a copy of the generated CSV, replace its rows while retaining the header and run the second command.

```bash
uv run --script implementations/rotations.py --out ../example
uv run --script implementations/rotations.py --inputs ../my-data/rosters.csv --out ../my-run
uv run --script implementations/relationships.py --inputs ../my-panels --out ../my-analysis
```

Use only data you have rights to process. Supply integer identifiers, finite numeric fields and seasons **ending** 2015–2026. Treat cutoffs as UTC and provide real availability times. Output folders can contain sensitive data. Never load a stranger's pickles or checkpoints. Archived Python is hash-checked before extraction. Public adapters provide the data and select mathematical routines. Original archives stay unchanged.

## What each workflow measures

**Lineup folds.** Use one row per season, case and slot 0–9. Slots 0–4 are offense. Repeat the home flag, observed outcome per 100, possession weight, trusted flag and availability across the ten rows. Supply pregame skills and off/stop offsets. The original training loop uses up to three earlier seasons, the June 1 cutoff and 80 optimizer steps per fold. The public runner reloads all 22 checkpoints and scores five heads plus their mean. Select first appearances and construct profiles upstream. Example output contains 3,036 score rows.

**Acquisition experiments.** Each cases.csv row is a unique decision rid with a cutoff and later label_at. Inputs include pre-move summaries, model forecasts, market phase, estimated risk and roster features. Use the generated column names and the [source definitions](source/veteran/). Supply observed 25-game averages m (minutes), y (production) and u (attempts), plus surplus, separately from features. Include movers and non-movers and all four phases in training. The independent 023.csv follows the [29-club choice contract](native.md). Keep candidate menus grouped by leg. The examples run original propensity and outcome fits, exposure corrections, joint residual draws, stacking, risk distributions and destination choice. The paired-minus-independent estimate must equal the estimated covariance contribution. Study 008 covers its minutes correction only. Study 010 uses one horizon and a reduced predictor set. Historical screening, feature generation, all horizons and portfolio decisions remain open.

**Roster experiments.** Supply one row per player on a complete team-season with one incoming player, five or more eligible incumbents, positive anchor support and 240 actual minutes. Include inactive cases in earlier seasons. Use probability units, with continuation at most 0.45 for the bounded simulation. The archived routines fit a hurdle and a heteroscedastic Gaussian, construct five-player intervals and compare analytical points with 1,000 simulated possessions. The insertion experiments preserve V9's negative and V10/V11's positive sign for the final contribution field. The example uses a five-minute load deviation across versions. Its effects are scenario sensitivities. The data do not identify causal impacts. The 011 component computes paired loss contrasts only.

**Tracking.** Use the [5 Hz optical contract](native.md#trajectories-and-pixels) with at least 220 frames per clip. Keep games disjoint across train, cal and test. The archived gap classifier uses six original training shards in the paper. The adapter pools training clips and caps samples at available rows. It fits logistic regression and held-out probability calibration. The smoothing and association routines score controlled noise and swaps. Study 037 receives no jersey evidence. Reconstructing the original broadcast pipeline requires real detections, cameras and independently adjudicated identities.

**Season replay.** Start with the [court tables](native.md#possessions-and-team-strength). Add league scoring per 100 and opponent adjustment oppD to possessions. The example uses neutral context. Boxes require game_id, player_id, season, available_at, known, m and pra. Coaches require a unique season/team and coach. Profiles and pair edges use pre-June observations. Coaching models use prior seasons. Schedule and possession fixtures are independent. Only historical replay is used. Synthetic receipt timestamps are one hour before the scheduled date and the model cutoff is 30 minutes before it. The adapter refits the home indicator as −1/+1 and checks the SQLite forecast against direct prediction before settlement. Issuance timestamps vary, so compare replay.csv. Historical feature availability, actual deployments and transfer benchmarks remain separate.

**Relationships.** The three inputs are independent prepared panels. For 061 supply one row per directed pair, game and role count with on/off exposures n1/n0, point and secondary counts p and s, auxiliary counts u and same-role count k. Unsupported effects stay null. For 063/064 supply one row per attempt, v in {2,3}, hit, seven-zone z (0 for unknown), cell, late, family, competition and tier. For 069 supply ordered pairs, contexts, role codes, mechanism, deltaf and positive exposure mf. The five mechanisms are cut, dunk, layup, lob and rim. Ridge uses previous context, allowing unknown levels. The example produced 120 pair summaries, 1,680 attempts and 540 held-out transfer predictions. It does not reconstruct possessions, match pairs, reproduce a fixed historical transport count or evaluate analyst narratives.

## Simulation populations and longer chains

```bash
uv run --script implementations/worlds.py 054 --out ../scene
uv run --script implementations/worlds.py 054 --inputs ../scene --out ../scene-copy
uv run --script implementations/worlds.py all --out ../populations
```

The command accepts 044–060, 062, 066 and 067. Each folder contains a 1,200-case population, schema and per-array digests in synthetic mode. For your own data supply ID/panel.npz with [these exact keys, shapes and dtypes](world_shapes.json). The x array is a court trajectory with ten players and the ball in feet. Preserve the simulator's player order, histories, time bases, labels and masks. Shape checks cannot establish independent provenance. For camera studies the runner renders cases 0, 600 and 1199, decodes frames and hashes the JPEG sequence. Study 057 shares the 056 scene. Pixel learning, production of every video and final identity metrics remain open. Compare population and sequence hashes with the same OpenCV build.

**Experimental orchestration for 043–053.** The following commands can take hours. They run the 039–042 parent first and require shasum. Review [the stage plan](cascade.py) before starting.

```bash
uv run --script implementations/cascade.py 043 --out ../transfer-test
uv run --script implementations/cascade.py 045 --inputs ../complete-tree --out ../transfer-own
```

The supplied tree must include [039–042](native.md), 043 and every requested successor. Under 043 supply float32 arrays with trailing shape (40,11,2). The leading counts are fit 4200, val 600, original 1200, hard 400 and follow 1200. For trainB 1800, valB 400, transfer 600 and zone 300 add a four-play axis after the count. For 044 onward supply the panel files above. The adapter creates local run locks and records successful subprocesses in completed.jsonl. A local checksum provides no historical attestation. Original numerical guards can reject changed populations. Preserve the failing job and log. Never replace a target with a new observed value.

Study 043 ran through the training stages, association and routing. The held-out cache did not finish. For 044–053 only the population path has been verified. The same applies to 056–060, 062, 066 and 067 with sample rendering.

## Historical teammate reconstruction

```bash
uv run --script implementations/historical.py --out ../history
uv run --script implementations/historical.py --inputs ../history/inputs --out ../from-files
uv run --script implementations/historical.py --self-test
```

Use the four CSVs in `../history/inputs` as templates. The example contains 168 simulated regular-season games, 20,160 possessions and 16,138 shots. Supply all twelve season end years 2015–2026. Use consistent numeric IDs. Game IDs must be unique across seasons. Provide confirmed offensive attribution and constant five-player units. Split out administrative events upstream. This interface cannot infer substitutions, settle ambiguous event ownership or authenticate publication dates.

| File | Required information |
|---|---|
| games.csv | Numeric season, game_id, sortable day, home_team_id, away_team_id, home_pts and away_pts. Use regular_season for training and tier_a of strict, sensitivity or hold. |
| roles.csv | One row per season, team and pid with rolecode, coach and numeric known_day strictly earlier than the relevant game. Use consistent role groups and one coach per team-season. |
| controls.csv | Unique game_id and ordered control, period_no, offensive team_id, remaining seconds b and e, control_points, attempts, verified (0/1), offensive slot0–4 and defensive slot5–9. Ten distinct roster members. Use 0 for uncertain attribution, which removes the control from kept exposure. |
| actions.csv | Unique action_id within game_id, control, person_id, action_type (Made Shot, Missed Shot, Free Throw or Turnover), pts, shot_value, shot_distance in feet, x and y in tenths of a foot relative to the attacking basket, sec remaining in the period, sub_type and description. Blank geometry is unknown. Include misses and repeat attempts. |

The [BI17 sample](source/basketball_intelligence/bi17/sample.sql) and [contrast](source/basketball_intelligence/bi17/contrast.sql) group exposure by game and count of players occupying the source role. Each matched block contributes the smaller of on and off possession counts. The estimates weight within-block rate differences by that mass. Both sides need 200 supported possessions, ten matched games and eight effective games. A failed support check leaves the matched estimate blank. The runner checks the same exposure mass independently for each mechanism.

Read `flow.csv` before `results/rates.csv`. Columns m01 and m02 describe points and field attempts per 100 possessions for recipient j with i present versus absent. The first example pair (10 → 11 in 2015) has 420 possessions on each side, 74 versus 66 points and 66 versus 65 shots. The matched differences are +1.905 and +0.238. These describe a simulated association. The design cannot isolate a causal effect.

[BI18](source/basketball_intelligence/bi18/shots.py) derives geometry, family and late-clock indicators, with an explicit AS for DuckDB's family alias. [BI19](source/basketball_intelligence/bi19/shooting.py) fits player and zone residuals from earlier seasons. [BI20](source/basketball_intelligence/bi20/extract.py) supplies the five shot tags. The layup flag counts assisted makes. Tags overlap. The public adapter builds 960 matched rows in this fixture for the [BI22 transfer model](source/basketball_intelligence/bi22/transfer.py). Inspect held-out predictions and RMSE by model in results. This narrower transfer test omits historical transport labels, discovery selection and analyst reports. A supplied-data round trip checks the interface using the same fixture.

## Camera training and evaluation

```bash
uv run --script implementations/camera_chain.py --out ../camera
uv run --script implementations/worlds.py 053 --out ../dev
uv run --script implementations/worlds.py 054 --out ../test
mkdir ../panels
cp -R ../dev/053 ../test/054 ../panels/
uv run --script implementations/camera_chain.py --inputs ../panels --out ../supplied
uv run --script implementations/camera_verify.py ../camera --compare ../supplied
```

Study 054 needs shasum and about 400 MB per run here. Supply independent `053/panel.npz` and `054/panel.npz` populations using the [shape contract](world_shapes.json). The code checks the source hashes, reconstructs four predecessor controls, learns the frame policy and motion prior, renders 21,600 JPEGs and scores the archived cameras and sampling policies. The evaluator checks all play-level rows against exported predictions and recomputes aggregate metrics. The comparison checks arrays exactly on one runtime and ignores wall-clock and CPU timings. Compare only equivalent populations.

On the local synthetic run all four predecessor whole-recovery rates matched (94.25%, 86.67%, 42.00%, 6.25%). The eight non-pixel arms matched the [paper](../research/studies/054/main.tex) on whole counts. Image-based arms diverged. The full arm recovered 620 of 1,200 versus 629 in the paper. Raw linear recovered 507 versus 475. Nine of 35 compared whole counts matched. The two input paths agreed exactly on all exported predictions and score rows. The cause of the paper residuals remains unresolved. Use `--require-paper` to make any compared whole-count residual fatal. This comparison is meaningful only for the original synthetic populations. It does not certify every reported statistic.

### Study 055

```bash
uv run --script implementations/recovery_chain.py --out ../recovery
uv run --script implementations/recovery_chain.py --inputs ../panels --out ../recovery-byod
```

Both commands rebuild 054, train the three networks (17, 27, 41), fit the scheduling policy and invoke the original development checks. An experimental `--full` option adds 1,200 held-out movies of 241 frames each, pixel extraction and evaluation. For that option add `055/panel.npz` to the input tree. Budget several GB and a long CPU run with six rendering workers. The three network fits, policy and development controls passed locally in stages. The full run has not been validated. See foundation/sprint26/run.log and evidence/results.json for completed evaluation. Treat a missing result or failed check as incomplete.
