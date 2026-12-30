# Original training and evaluation programs

[Coverage of all 70 studies](native-coverage.md) · [Original sources](INDEX.md) · [Smaller training workflows](training.md)

## Choose an experiment

Run from the repository root with uv, Python 3.12 and a new output path outside the checkout. The first invocation resolves libraries. No Databall account, cloud bucket or private database is needed. Run one command at a time on a machine with spare CPU, memory and disk. The simulation chain can take tens of minutes or longer. It creates thousands of files.

| Goal | Command | What the command actually runs |
|---|---|---|
| Nine-network pilot | `uv run --script implementations/native.py 039 --out ../pilot` | Simulator, three model variants at three seeds, validation choice and two held-out tasks |
| Invisible player | `uv run --script implementations/native.py 040 --out ../relational` | 039 followed by all 60 relational fits, refits, invariants, scoring, report and challenge |
| Assignment and temporal models | `uv run --script implementations/native.py 041 --out ../assignment` | 039 and 040 followed by assignment, 63 main fits, refits, ten evaluation modes and follow-up |
| Ten-player scoring | `uv run --script implementations/native.py 070 --out ../ten` | Archived 1,200-case scoring and paired bootstrap on prepared simulated forecasts |
| Destination choice | `uv run --script implementations/panels.py 023 --out ../choice` | Original rolling conditional logit fits and menu scoring |
| Identity resolution | `uv run --script implementations/panels.py 038 --out ../identity` | Original linkage models, calibration and decision thresholds |
| Relationship discovery | `uv run --script implementations/panels.py 065 --out ../search` | Original five-channel search, adjusted sign tests and later-fold checks |
| Mechanism ranking | `uv run --script implementations/panels.py 068 --out ../rank` | 065 plus 59 yearly negative-binomial fits, ranking and a public held-out summary |
| Player release benchmarks | `uv run --script implementations/walkforward.py --out ../folds` | V5–V13 feature sets, chronological model arms, weighted scoring and uncertainty |

The [coverage ledger](native-coverage.md) distinguishes original programs from shared benchmarks and compact implementations. The 70-study command in [training.md](training.md) remains the smaller suite. **Full native coverage of all 70 studies remains open.** No native runner silently substitutes the compact suite. The original historical populations, restricted media, adjudications and release-specific checkpoints are outside this checkout.

## Read the evidence

The simulation launcher verifies archived source hashes, then invokes the original Python jobs in an isolated output tree. Look in `foundation/sprintNN/run.log` and `foundation/sprintNN/evidence/` for logs and summaries. Arrays and trained states live under `var/foundationNN`. Each successful launch creates a manifest and SHA256SUMS. Use `(cd ../pilot && shasum -a 256 -c SHA256SUMS)` to check integrity. Time fields and serialized model files can vary across machines.

For synthetic 039–041 runs, inspect `anchor-comparison.json` for selected RMSE checks in feet. Agreement means matching a value rounded to three decimals. The check covers selected tables only. Here are the local results from running the original stages, using the previous 039 simulation checkpoints for the 040 and 041 checks.

| Source | Comparison | Paper | Local |
|---|---|---:|---:|
| [039](../research/studies/039/main.pdf) | JEPA repair | 10.471 | 10.471 |
| 039 | JEPA forecast | 5.530 | 5.530 |
| [040](../research/studies/040/main.pdf) | Frozen 039 | 14.543 | 14.543 |
| 040 | ABCDEF | 11.714 | **11.893** |
| [041 follow-up](../research/studies/041/main.pdf) | 039 | 15.271 | 15.271 |
| 041 follow-up | 040 | 17.730 | **17.606** |
| 041 follow-up | Motion prior | 18.483 | 18.483 |
| 041 follow-up | Integrated | 5.712 | 5.712 |
| 041 follow-up | Temporal | 3.597 | 3.597 |

The two discrepancies share the relational model. Their cause is unresolved. Compare per-seed loss traces, simulator hashes and tensor-library versions before drawing conclusions. The tests keep the published targets fixed. This run verified the individual native stages. The complete chained 040 and 041 commands have not been independently repeated on external data.

## Supply trajectories

```bash
uv run --script implementations/native.py 041 --inputs ../tracks --out ../my-assignment
uv run --script implementations/native.py 070 --inputs ../ten --out ../ten-replay
```

The first command expects the following structure. For 040 omit the 041 folder. For 039 supply the CSV alone inside the input directory.

```text
tracks/
  039.csv
  040/d0.npz  040/d1.npz  040/d2.npz
  041/d0.npz  041/d1.npz  041/d2.npz
```

* Follow the [039 CSV contract](training.md#full-study-039-experiment). Keep train, validation and test separate. Use two balanced scenarios per split.
* For 040 and 041 the three files are train, validation and test in that order. Each contains `x`, a finite float32 array shaped (plays, 40, 11, 2). Use 5 Hz, feet, 94 by 50 court, two ordered groups of five players and the ball last. The original protocols expect 5,000/1,000/1,000 plays for 040 and 6,000/1,200/1,200 for 041. Supply integer `marks` shaped (plays, 40, 5) for 041. Each defensive slot points to an offensive slot from 0 through 4 or unmatched code 5. Keep one owner per trajectory and audit all assignment labels before training. Repeated tracks are rejected. The supplied array loader was tested on the generated population of 169,400 tracks across both stages.
* The original 041 follow-up uses 1,200 newly simulated challenges even with supplied training data. Its results measure simulator transfer. The original validation selector reads validation cases only, although the batch job has already written predictions for other modes. This is a retrospective replay.
* For 070 copy the generated `070.npz` as a schema template. [native_stress.py](native_stress.py) lists all required array dimensions. Supply 1,200 unique spans with complete truth at 40 ticks, two distinct named slots, three ten-player forecast arrays in feet, two radius arrays, visibility at 201 observation ticks, observed ball pixels, camera coefficients and drift. Include at least one 25-tick gap. The adapter creates the archive's expected file layout and independently recounts named-pair successes. The synthetic example perturbs truth for scoring tests. It provides no evidence of upstream camera or tracking accuracy. The identity and paired metrics matched after an input round trip, excluding CPU times.

## Supply feature panels

```bash
uv run --script implementations/panels.py 023 --inputs ../choice/023.csv --out ../choice-replay
uv run --script implementations/panels.py 038 --inputs ../identity/038.parquet --out ../link-replay
uv run --script implementations/panels.py 065 --inputs ../rank/observations.parquet --out ../search-replay
uv run --script implementations/panels.py 068 --inputs ../rank/observations.parquet --out ../rank-replay
mkdir ../features
cp ../folds/v*/v*.csv ../features/
uv run --script implementations/walkforward.py --inputs ../features --out ../folds-replay
```

Replace the example rows with your own permitted observations. Preserve headers and units. Keep feature vintages, evidence and identity mappings with the local data. Do not load serialized models from untrusted sources.

**023.** Provide one row per eligible destination. Use 29 alternatives per leg and arm, a constant source, season, phase, trade, date and player, a binary named flag and exactly one chosen team. The 13 feature columns are defined in [choice.py](source/veteran/intelligence/choice.py). Supply 2015–2026. Earlier seasons fit deadline and expanded options. The news method adjusts logits before normalization. Inspect weights, probabilities and top-one, top-five and log losses for 2018 onward. Creating historically eligible alternatives remains the caller's responsibility.

**038.** Each candidate row joins a unique leg to pid with the same season, package, date and candidate label across that leg. Use exact_name, suffix and origin_ok flags, similarity from zero to one, nonnegative day gap and support, plus last_teams. The [linkage model](source/warehouse/history_ab/models.py) fits five folds per later year, excludes held identities and saves classifiers, thresholds and calibration. Candidate labels are retrospective proxies. The separate historical rescoring and reporting studies still require source evidence.

**065 and 068.** Each input row identifies a pair (id, source i, recipient j), team, season, comp, tier, game_id, fold, positive role stratum k, arm, positive exposure n and counts of cut, dunk, layup, lob and rim. Supply both arms per pair-game-stratum. The common mass is the smaller exposure. The runner rescales each arm to that mass and sums by pair-game. Preserve whole games within folds. Folds 0–5 drive discovery and 6–9 assess repetition. The original search explicitly asserts 23,075 pairs and 115,375 hypotheses. Do not pad smaller cohorts. Use the compact suite for different sizes. The original 068 fit omits 2015 cuts. The public held.csv compares six rankings at four depths. Its repetition statistic measures later direction and magnitude. Independent mechanism validation, causal claims and the complete BI21 analyst experiment remain open.

**Walk-forward comparisons.** Use v5.csv through v13.csv with 2018–2026 cases. Each version has its own archived features. Supply unique case_id, season, snapshot at or before cutoff, label_at strictly later, prior, actual, positive exposure w and binary released. Released rows are excluded from fitting. Train only on earlier available labels. The runner invokes archived projection arms, shuffle controls and scoring on an unseen-lineup panel. Inspect annual folds, prediction support, paired bootstrap differences, sign tests and Holm adjustments. Changing all final-year labels left predictions unchanged in all nine versions. This verifies a shared comparison layer. It does not generate historical player features or replay the separate economic, roster and tactical hypotheses.

The panel commands use checksum-verified numerical definitions from the public source archive with new local data readers. Private database connections and authorization records are never imported. The historical source and manuscript files remain unchanged.

## Maintenance

Run `python3 implementations/fidelity.py | diff implementations/native-coverage.md -` to verify the coverage ledger. Run `(cd implementations && python3 -B -m unittest test_native)` with the numerical dependencies installed. CI checks short round trips. The multi-stage simulation chains run separately because of their CPU and memory requirements. When extending coverage, record the original entry points, data-generation and split rules, control selection, fitted state, case-level forecasts, numerical disagreements and unsupported dependencies.
