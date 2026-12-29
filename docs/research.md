# From a scouting question to a repeatable study

## 1. Ask a question

The analyst is a deterministic local program. It recognizes a small grammar, runs fixed statistical tools and never executes user text. There are no API keys, model downloads or network calls.

```bash
python -m databall --metrics
python -m databall examples/events.csv --ask "compare 1 to 2 dunk" --markdown
python -m databall examples/events.csv --ask "top all balanced" > lead.json
python -m databall examples/events.csv --network > network.json
```

* Use `compare SOURCE to TARGET METRIC` for a named pair. The metric defaults to recipient scoring, called `player`. The source is the teammate whose presence varies. The recipient stays on offense.
* Use `top CHANNEL POLICY` for discovery. Channels are player, team, attempts, rim, midrange, three, dunk, assisted and turnovers. Use all for a mixed list. Only player and team are searchable on the basic schema. A positive turnover change means more losses.
* Choose magnitude, stability (default), balanced or credit. The analyst returns the first supported positive lead, without a held test. Use the study workflow for evaluation.
* JSON includes all supported rates, input digest, matched game IDs, changes after leaving out each game, the least supportive game's possessions, a scoring breakdown by ID, and direct-assist possession keys where recorded. Markdown is a shorter human-readable view.
* Unsupported questions return an abstention. A credited assist establishes only a recorded connection. The engine cannot infer screens, player intent, defensive assignments, or the value of a pass that was never made.

## 2. Read the result

The 24 event-format rates are defined by the [metric registry](../databall/metrics.py). Each uses the same game overlap weights described in [methods](methods.md). Seven also work on basic data. Do not sum overlapping categories. In particular, paint combines rim and dunk. The off-arm value for direct assists from an absent player is zero by construction. Use that count as evidence, never as proof of improvement.

Team scoring splits into source, recipient and other players. The per-scorer breakdown includes substitutions and differences in playing time. The analyst reruns the comparison with one frequent teammate present to challenge a simple pairing story. That check changes the sample. Four matched games and 30 weighted possessions per arm are minimum screens, not reliability guarantees.

For each field attempt, estimate expected points from other games in its zone plus 20 prior attempts worth one point each. Expected field points plus finishing residual plus free throw points exactly reproduces recipient scoring. The diagnostic uses other games, including later games, and is excluded from prospective rankings. Bootstrap intervals condition on that reference and ignore selection.

Effective field-goal percentage is field points divided by twice attempts. Conventional true shooting is points divided by twice (attempts + 0.44 × free throws). Ratios use matched rates and return null without a denominator. Shot mix reports Jensen–Shannon divergence in bits and an ordered transport distance across near-rim, other twos and threes. The latter sums absolute cumulative share differences, in category steps.

The network groups recorded assists by passer and recipient. Share is the conditional recipient frequency, entropy measures target diversity in bits and lift divides share by the recipient's fraction of all assist credits in the file. Lift depends on roster composition. It does not adjust for shared court time.

## 3. Freeze, then evaluate

For a reproducible retrospective example, use games 1–20 for discovery and 21–32 for evaluation.

```bash
python -m databall examples/events.csv --study 20 study-demo
(cd study-demo && shasum -a 256 -c SHA256SUMS)
```

The destination must be new. It contains plan.json, results.json, environment.json and SHA256SUMS. A failed evaluation can leave an incomplete directory. Verify all files before using results. Keep reports private if your inputs are private.

For an actual future test, use a training-only CSV and retain the plan in a trusted, dated location before collecting later games.

```bash
python -m databall training.csv --freeze 20 > plan.json
python -m databall combined.csv --evaluate plan.json > results.json
```

The evaluator reconstructs the entire discovery plan and rejects changes. Hashes detect drift. They do not authenticate when an analysis was planned. Use the same software versions for replay.

### Ranking and evaluation contract

Enumerate ordered teammates from discovery games, retaining pairs with at least four matched games and 30 possessions of overlap. Rank positive contrasts only. For change D, game mass m, total M and game count G, estimate the squared standard error as G/(G−1) × Σ[m × (game change − D)]²/M².

| Policy | Rule |
|---|---|
| magnitude | Descending D |
| stability | D × √(M/(M+100)) / (1+SE) |
| balanced | Interleave stability ranks by channel |
| credit | Require direct credits in at least three games for the event. Interleave by 100W/(M+100) × √(H/(H+3)) × min(D,1), where W is matched credit mass and H is credited games |

Credit is inapplicable to team totals and turnovers. Compare coverage and the number of returned leads alongside precision. Rankings use overlapping event families and mix point and count units. Interpret them as scouting priorities.

For held games, repeat the support screen and retain unsupported slots at p=1. A practical hit requires a held increase of at least one per 100, and a reversal is a decrease of at least one. Precision uses the actual number returned. NDCG discounts binary hits by 1/log₂(rank+1), with an ideal ordering over all positive training leads. Report null NDCG without any hits.

A one-sided exact binomial sign test counts positive informative games, ignoring absolute differences up to 1e-10. It assumes independent games with null positive probability at most one half. It tests sign consistency rather than average magnitude. Benjamini–Yekutieli adjustment covers all supported discovery pair and channel slots, including nonpositive directions at p=1. A pass requires q ≤ .05 and a practical hit. Team dependence across games can undermine the test. The correction does not cover repeated searches over cutoffs.

Per-channel RMSE compares zero change, raw discovery change and D × M/(M+500) on the same held-supported cases. Fit and evaluate on ordered games only. Do not tune on the test window. The seeded example is for software verification, not scientific evidence.
