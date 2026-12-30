# Contributing

Start with a focused issue describing the basketball question, evidence needed and one way the proposed metric could mislead. Use fabricated data and add a regression test for the failure case.

Run `python -m unittest discover -s tests -v` before opening a pull request. Explain your unit of analysis, denominator, exclusions, uncertainty and baseline. Keep network requests out of tests. Include no scraped files, media, personal information, credentials or private paths.

The ignore file is intentionally restrictive. Extend it explicitly for new public file types. Only submit work you have permission to license under Apache 2.0. Include attribution for approved third-party material.

## Turn a paper into a pull request

1. Link the study number and page, or identify a [metric design](research/metrics/catalog.md). State the smallest claim your change can test.
2. Copy the [experiment template](docs/experiment.md) into your proposal. Freeze who qualifies, how the comparison works and when the analyst must abstain before inspecting outcomes.
3. Use the [code map](docs/replication.md) to find the implementation. Add a fictional example with a known answer and a counterexample. For instance, shift every extra point a recipient scores away from another teammate. The team gain must be zero.
4. Report the baseline, changed result and exclusions. Explain whether a difference comes from an estimator change or a different sample. Include negative results.
5. Run the checks below. For a new or corrected research artifact, review the source diff first and regenerate the indexes and manifest with `python research/tools/library.py --build`. Inspect the resulting diff before committing.

```bash
python -m unittest discover -s tests -v
python research/tools/library.py --check
git diff --check
```

## Maintain the archive

Keep prior editions citable. Link a correction or replication to the original and explain the difference. Discuss new study IDs in an issue before adding a directory. The source catalogs are [studies.json](research/studies.json), [notes.json](research/notes.json) and [metric_registry.csv](research/metrics/metric_registry.csv). Edit these inputs instead of generated lists. Update validation contracts, coverage records and expected counts together when changing the registry.

For manuscript submissions include editable LaTeX, all referenced figures, a rendered PDF and reproduction instructions. Follow the [research standard](research/standard.md) and label unavailable evidence. Review embedded metadata and attachments before sharing a PDF. A successful checksum check verifies file integrity only.
