# What does each metric actually measure?

[Browse 373 design records](catalog.md) · [60 original basketball intelligence cards](dictionary.md) · [Mathematical models](models.md) · [Validation protocol](validation.md)

A useful metric specifies who could have done something, what an observer actually saw, and what would disprove the interpretation. These designs include deliberately ambitious questions. **The public package implements 24 directional rates.** For executable names run `python -m databall --metrics`. A proposed formula, a populated season and a validated measure are three different things.

## Worked example · B01 and B02

B01 asks whether the recipient scores more with a particular teammate. B02 asks whether that player gets more shots. Both questions require a recipient on the floor in both comparison groups. A scorer-only export cannot tell you how many missed attempts a player had.

1. Look up [B01 and B02](facilitation.md) and the original [measurement contracts](dictionary.md).
2. Check [the on-court evidence](../studies/061/main.pdf) and [the shot mix study](../studies/063/main.pdf). Different denominators can change which pairs qualify.
3. Run `python -m databall examples/events.csv --ask "compare 1 to 2 attempts"`. Compare the player and team rows in that same report.
4. Challenge the estimate by changing the replacement player, checking for role changes, and dropping influential games. The public example matches by game. The historical studies add restrictions, including position and lineup overlap.

## Evidence requirements

| Code | Cards | What must be observed |
|---|---:|---|
| E | 13 | Events, possession boundaries, actors and side |
| L | 13 | E plus ten on-court identities and reliable substitutions |
| O | 12 | L plus aligned positions and relevant tactical labels |
| H | 9 | O plus independent human judgments, negatives and disagreement |
| S | 13 | H plus feasible alternatives, calibrated transitions and policy evaluation |

The codes apply to the original 60 cards. They describe requirements for interpretation. They do not grant data rights.

## Machine-readable resources

| File | Use |
|---|---|
| [Registry](metric_registry.csv) | Versioned definitions, assumptions, units, falsifiers and unknowns |
| [Validation contracts](metric_validation_contracts.csv) | Comparators, controls, synthetic tests and failure criteria |
| [Season grid](metric_season_coverage.csv) | 4,476 historical inventory rows, including missing and blocked cells |
| [Readiness](metric_readiness.csv) | Identity, reliability, generalization and authorization status at design time |
| [Aliases](metric_aliases.csv) · [Dependencies](metric_dependencies.csv) · [Relationships](metric_relationships.csv) | Detect renamed, overlapping and derived measures |
| [Source requirements](metric_source_dependencies.csv) · [Annotations](annotation_requirements.csv) | Plan the data needed for a new implementation |
| [Basketball ontology](basketball_ontology.json) · [Event ontology](event_ontology.json) | Entities, observation times and provenance |
| [Benchmark families](benchmark_families.csv) · [Representation rules](representation_rules.csv) | Compare candidate representations on common tasks |
| [Original definitions](definitions.psv) | Pipe-separated source of the first 60 cards |

The source paths in these snapshots identify the historical environment. They are not downloads. Empty coverage cells mean unknown or unavailable. Never turn them into zero performance. Join versioned definitions on ID and version and add the season for coverage. Do not count aliases as new observations.
