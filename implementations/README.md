# From paper to implementation

[Original training jobs and reproducibility checks](native.md) · [Native coverage by paper](native-coverage.md)

[70-paper code index](INDEX.md) · [Input contracts](inputs.md) · [Portable functions](portable/) · [Original source tree](source/) · [Research library](../research/README.md)

## Fit on new observations

```bash
uv run --script implementations/train.py all --out ../fits
```

Read the [training guide](training.md) and [70-paper method matrix](training-matrix.md) for input contracts, component scope and the full 039 experiment. Use the following evaluation commands if you already have predictions.

## One command for all 70 evaluations

```bash
uv run --script implementations/reproduce.py all --out ../synthetic-replay
```

Each study produces one endpoint report. To run a paper on your predictions, supply a folder with its three-digit CSV filename, e.g. `070.csv`.

```bash
uv run --script implementations/reproduce.py 070 --inputs ../predictions --out ../tracking-replay
```

[Read the workflow](replay.md) · [Look up the 70 comparisons and CSV headers](recipes.md)

## Three ways to use this collection

| Goal | Where to start | What you can check |
|---|---|---|
| Inspect a published method | Look up its number in the [index](INDEX.md). | Trace features, fitting, scoring and the exhibit script. |
| Run on your data | Pick one of the [five CSV commands](inputs.md) below. | Test a component on a new population and compare with a synthetic example. |
| Extend an experiment | Read the [study templates](../docs/experiment.md) and [archive guide](#working-with-the-archive). | Replace the input adapter, document eligibility and rerun against the original comparator. |

The 70 papers share implementations. A directory can support several papers. The original jobs assume historical file layouts, fixed cohorts, earlier checkpoints and sometimes private review records. This release includes the research algorithms and selected portable entry points. It does **not** provide 70 self-contained replications.

## First run

From the repository root with Python 3.12 and an activated virtual environment, run

```bash
python -m pip install .
python implementations/examples.py collective | python implementations/run.py collective -
python implementations/examples.py tracking | python implementations/run.py tracking -
```

The first example asks whether a recipient's scoring lift survives at team level. The recipient gains five points per 100, peers lose five and the team stays even. The second example makes a six-foot error for one player in one frame. The selected pair passes while the whole lineup fails.

```text
paper number
    │
    ├── INDEX.md ── source/ ── original study code and exhibit builders
    │                  │
    │              extract.py ── selected functions without batch startup
    │                  │
    └── inputs.md ── portable/ ── run.py ── CSV results
```

[extract.py](extract.py) copies named functions using their Python syntax trees. Its two adaptations inject a dated schedule into V13 and accept precomputed game contrasts for Study 069. The collective estimator retains accounting checks. Comparisons to the original cohort's separate displacement and recipient tables require those tables. Run the extractor without arguments to check for drift.

## Recreate the Study 039 simulator

[Paper](../research/studies/039/main.pdf) · [Generator](source/foundation/sprint10/sim.py) · [Training](source/foundation/sprint10/pilot.py) · [Scoring](source/foundation/sprint10/score.py)

Choose a fresh output path outside the repository. The simulator builds 192 training, 32 validation and 64 test possessions. It tests speed and acceleration limits, repeated trajectories and hidden-coordinate leakage.

```bash
python implementations/replay39.py ../simulation-039
```

The output contains arrays and an evidence report. Compare the report to [the archived simulation summary](simulation39.json). Coordinate digests may vary by numerical environment. The release check reproduced all three digests on the build machine. The [full training path](training.md#full-study-039-experiment) was exercised on synthetic plays through both the simulator and CSV entry points. The simulator run gave JEPA test RMSEs of 10.470946 and 5.529899 feet.


## Working with the archive

| Area | Inputs and order | Key dependency |
|---|---|---|
| [Player value](source/veteran/) | Assemble date-stamped features, freeze the plan, fit on earlier seasons, score on later units and compare controls. | V1–V13 consume earlier outputs. V9–V13 require frozen plan locks and V13 checks its parent's digest. Use [portable/player.py](portable/player.py) for fresh inputs. |
| [History](source/warehouse/history_ab/) | Build dated legs and candidates, impose one-to-one matching with abstention, rescore unchanged predictions and shadow refits separately. | Event records, external observations and manual rulings must be supplied independently. |
| [Broadcast](source/tracking/) | Map camera coordinates, infer tracks, freeze predictions and only then score labels. Versioned modules preserve earlier alternatives. | Authorized frames, detector weights, synchronized references and mappings. The CSV scorer starts after inference. |
| [Simulation](source/foundation/) | Generate trajectories, mask views, train, freeze predictions, score and analyze failure by scenario. | Later sprints can depend on earlier fitted models, rendered pixels and optical references. |
| [Teammates](source/basketball_intelligence/) | Freeze possession ownership, build matched game totals, estimate shot offsets, rank hypotheses and test team displacement. | Archived drivers retain original session and provenance checks. Build new input tables with your own rights and eligibility rules. |
| [Exhibits](source/papers/) | Convert study outputs into figures and tables. | These scripts expect their study's working directory, aggregate tables and sometimes prior artifacts. For document-only builds use [the LaTeX workflow](../docs/replication.md). |

Treat the archive as source for inspection. Some modules execute on import, write outputs, call local programs or load serialized models. Use a disposable directory, trusted inputs and a separate environment. Avoid recursive test discovery inside the archive. The public CLI imports only the portable modules. Never load untrusted model files.

The standard installation supports the portable commands. Historical studies use different dependency sets, including PyTorch, scikit-learn, DuckDB, PyArrow, Matplotlib, OpenCV, PyAV and ONNX Runtime. No universal environment lock is claimed.

## Verify and contribute

```bash
python implementations/catalog.py
python implementations/extract.py
(cd implementations && python -m unittest test_public)
(cd implementations/source/foundation/sprint35 && python -m unittest test35)
```

Optional original module tests, run from `implementations/source` in an isolated environment with the toolkit dependencies, scikit-learn, DuckDB, PyArrow and PyTorch installed

```bash
python -m unittest warehouse.history_ab.test_ab veteran.skills_v5.test_models
```

[recorded.json](recorded.json) contains original SHA-256 references for published code from Studies 039–070. The catalog checks 1,828 paper/file associations including repeated dependencies. Studies 001–038 used output-ledger mappings. Their code links follow release and exhibit scripts. [SHA256SUMS](SHA256SUMS) pins the public source snapshot independently of those original records.

Excluded material includes raw records, video, trained weights, access and cloud configuration, acquisition clients, administrative jobs and private ledgers. Three path-only adapters replace archive clients or database setup. The V2 input resolver accepts a local vintage when registration is absent. The V13 test module omits a standalone database mutation command. The archived V13 suite still needs the historical parent artifacts.

Keep historical snapshots intact. Add new work alongside the originals and cite the paper ID, source function, input provenance and changed assumptions. For reviewed updates regenerate with `python implementations/catalog.py --write` and `python implementations/extract.py --write`, inspect the diff and rerun checks. A changed original digest is a provenance issue to investigate.
