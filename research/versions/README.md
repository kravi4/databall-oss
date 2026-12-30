# How the models changed

[Research home](../README.md) · [Study catalog](../studies/README.md)

Read these records when deciding whether an idea warrants another experiment. They preserve the team's decisions at the time of each comparison, including losses. Links to internal experiment files have been retired.

| Generation | What changed | Read |
|---|---|---|
| V1–V5 | Generalization to unfamiliar five-player lineups | [001](../studies/001/main.pdf) |
| V6 | Tactical measurement and selection after moves | [002](../studies/002/main.pdf) |
| V7 | Latent ability, minutes and uncertainty | [003](../studies/003/main.pdf) |
| V8 | Transfer, workload, risk and integrated valuation | [Decision record](V8.md) |
| V9 | Selection, opportunity and possession simulation | [Decision record](V9.md) |
| V10 | Defense, reserve opportunity and risk screens | [Decision record](V10.md) |
| V11 | Spatial evidence, coaching and market selection | [Decision record](V11.md) |
| V12 | Measurement error, adaptation and prospective readiness | [Decision record](V12.md) |
| V13 | Dynamic strength, player contribution and complementarity | [Decision record](V13.md) |

## Recalculate a decision

From the repository root run `python research/tools/library.py --benchmark`. This recomputes each V13 loss difference and relative gain from the [six focused aggregate comparisons](v13-focus.csv). A positive gain means lower error. The registered margin was 0.5%. No comparison reached it.

In the strict incoming-player comparison, the control scored 5.72610 RMSE and the challenger scored 5.73683. The gain was approximately −0.1874%. Ranking the challenger by its standalone error would hide what happened relative to the existing predictor. The historical intervals and Holm adjustments require the original blocks to reproduce.

See [all aggregate comparisons](v13-primary.csv) and the [measurement registry](v13-registry.csv). Recalculation checks the published arithmetic. It does not refit the models or recover withheld records.
