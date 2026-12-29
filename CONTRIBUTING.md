# Contributing

Start with a focused issue describing the basketball question, evidence needed and one way the proposed metric could mislead. Use fabricated data and add a regression test for the failure case.

Run `python -m unittest discover -s tests -v` before opening a pull request. Explain your unit of analysis, denominator, exclusions, uncertainty and baseline. Keep network requests out of tests. Include no scraped files, media, personal information, credentials or private paths.

The ignore file is intentionally restrictive. Extend it explicitly for new public file types. Only submit work you have permission to license under Apache 2.0. Include attribution for approved third-party material.
