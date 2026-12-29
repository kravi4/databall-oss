# Teammate scoring and lineup impact

## Which games count?

Keep the recipient on offense. Split each game into possessions with the source on court and those without. Exclude games missing either condition. With arm counts n1 and n0, the weight of a game is m = min(n1, n0). Two games are the minimum for the implementation. Small samples can yield unstable intervals.

For each outcome, compute d = 100 × (points1/n1 − points0/n0) within each game. The reported change is Σ(m × d) / Σm. The total mass is a common weight per arm. It does not count independent trials.

Team points equal recipient points plus points by all other offensive players, including the source when present and replacements when absent. The identity survives matching because every term uses the same weights. A paired bootstrap resamples whole games 2,000 times with seed 2222. It preserves the two arms and all three outcomes together. The printed bounds are percentile intervals. Do not add interval endpoints.

A coach can change rotations in response to opponents, score or injuries. Matching on game alone does not isolate the effect of a player. Testing many pairs also raises the chance of extreme results. Use held games and correct for multiple testing before drawing stronger conclusions.

## Regularized adjusted plus-minus

For each possession build a sparse row X with +1 for the five offensive players, −1 for five defensive effects, an intercept and home indicator. Fit

    minimize ||100 × points − Xβ||² + λ × (||offense||² + ||defense||²)

The intercept and home effect are unpenalized. The default λ = 2500 is a fixed demonstration setting. A positive defensive coefficient lowers the opponent prediction. Exposure counts possessions on either side. Lineups that always appear together are difficult to distinguish. Shrinkage distributes their shared signal according to modeling assumptions.

The test suite compares the sparse solver against a separately assembled dense system. Before applying the model to real decisions, select penalties on earlier games and evaluate future games separately.
