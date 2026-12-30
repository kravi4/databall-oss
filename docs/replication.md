# From reader to contributor

[Original training jobs and reproducibility checks](../implementations/native.md) · [Native coverage by paper](../implementations/native-coverage.md)

[Research library](../research/README.md) · [Contribution guide](../CONTRIBUTING.md) · [Experiment template](experiment.md)

See the [paper-to-code index](../implementations/INDEX.md) for study-specific algorithms and [CSV guide](../implementations/inputs.md) for runnable methods.

For observation-level inputs, use [training and validation](../implementations/training.md) and the [method matrix](../implementations/training-matrix.md). For existing predictions, start with the [one-command evaluation suite](../implementations/replay.md) and [70 input schemas and examples](../implementations/recipes.md).

## Pick the level of reproduction you can support

| Goal | Inputs | Check |
|---|---|---|
| Read a finding | PDF, uncertainty and the study population | Identify exactly who was eligible. |
| Rebuild the paper | LaTeX and bundled figure PDFs | Compare text, tables and page count. |
| Recalculate a decision | Released aggregate losses | Compare the sign, gain and required margin. |
| Replay the public estimator | Generated possession data and a frozen plan | Compare supported IDs, estimates, ranks and checksums in the same environment. |
| Independently replicate a study | A new authorized dataset and explicit protocol | Declare every input, cohort and method difference. |

### Rebuild a manuscript

Each numbered directory includes a standalone `main.tex` and the figure PDFs that it references. Compile in a scratch directory so the historical PDF stays intact. Install Tectonic separately. It may download TeX packages if they are missing. There is no need to enable shell escape.

```bash
work=$(mktemp -d)
cp research/studies/069/main.tex research/studies/069/{forest,diagnostic}.pdf "$work/"
(cd "$work" && tectonic main.tex)
printf '%s\n' "$work/main.pdf"
```

For a paper with a third figure, copy `mechanisms.pdf` as well. Fonts, tool versions and embedded dates can change the PDF bytes. A clean compile checks the sources. It does not independently verify the statistical claims.

### Recalculate an actual model decision

```bash
python research/tools/library.py --benchmark
```

The script reads [V13 summary losses](../research/versions/v13-focus.csv), calculates challenger minus reference and relative gain, and checks both against the published table. Inspect [the decision record](../research/versions/V13.md) for why a small gain still failed.

### Replicate a scouting question with new inputs

1. Choose an estimand. For example, which ordered pair has more recipient dunk attempts per 100 possessions with the source on court?
2. Define the comparison. The [public estimator](methods.md) weights games by smaller-arm exposure. The [historical study](../research/studies/064/main.pdf) adds role matching. Record that difference.
3. Create a [valid input](data.md), save game IDs in chronological order and keep exclusions. Separate the discovery window before tuning.
4. Freeze eligibility, search policy and scoring rules. The [runner](research.md) supports separate freeze and evaluation commands. Retain the plan somewhere trusted.
5. Inspect both missing-support and sign-reversal cases. Compare a zero forecast, the raw estimate and the pooled estimate on the same supported cases.
6. Publish a minimal synthetic fixture and aggregate evidence only where permitted. Include uncertainty, the incumbent, subgroup harms and one result that would reverse your conclusion.

## Code map

| Change | Start here | Required test |
|---|---|---|
| Input validation or RAPM | [lineups.py](../databall/lineups.py) | Reject duplicate identities and compare with a dense oracle. |
| Game matching | [analyst.py](../databall/analyst.py) | Verify the recipient and team share the denominator. |
| Directional metrics or network | [metrics.py](../databall/metrics.py) | Reconcile observed points and explain missing denominators. |
| Evidence and claims | [investigator.py](../databall/investigator.py) | Trace to possession IDs and decline unsupported questions. |
| Ranking and inference | [research.py](../databall/research.py) | Modify future rows and prove the discovery plan stays unchanged. |
| Simulation | [synthetic.py](../databall/synthetic.py) | Regenerate the fixture with the documented seed. |
| Library and research records | [library.py](../research/tools/library.py) | Check links, metadata, metric-season coverage and hashes. |

## How to cite the work

Cite the study number, full title, version of the repository and PDF link. For example, cite Databall Study 064, *Where did Castle get his dunks?*, working paper, followed by a link pinned to the commit you used. Press **Y** on the GitHub file page to get a permalink. Include a separate code citation if you use the toolkit. Do not assign an arXiv identifier, peer review or an individual author unless the cited edition establishes it.

## Check all 70 manuscripts

With Tectonic on your path, install the optional PDF reader in a separate virtual environment. Run the check only on sources you trust. Each compile uses a temporary directory. Add `--offline` to require cached TeX packages.

```bash
python -m venv .paper-env
.paper-env/bin/python -m pip install pymupdf
.paper-env/bin/python research/tools/rebuild.py 069
.paper-env/bin/python research/tools/rebuild.py all
```

The [checker](../research/tools/rebuild.py) compares page counts and extracted text after removing whitespace on each page. For an edited paper, inspect figure content, layout and equations visually as well. The [library manifest](../research/SHA256SUMS) records the original file digests.
