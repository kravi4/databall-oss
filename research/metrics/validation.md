# Validation protocol and analyst contract

[Design](README.md) · [Metric-specific tests](dictionary.md) · [Methods](models.md) · [Research standard](../standard.md)

**Status** — proposed thresholds for a future freeze. No outcome test has run. The inventory is retrospective. Historical seasons have been studied before. Reserve confirmatory language for new data sealed before outcomes, including a separately registered collection if needed. A card may be accurate for description, unstable as a trait and useless as an acquisition feature at the same time.

## 1. Specify the claim before looking

Each card inherits its evidence requirements and validation track below, the negative control on its card, and all relevant common gates. Register a primary unit, horizon, loss, smallest useful gain and exclusion flow. Do not force descriptive counts to predict an unrelated endpoint. Make comparisons within one evidence class and show the cost of acquiring richer evidence.

|Track|Unit and target|Reference and primary check|What to withhold on failure|
|---|---|---|---|
|R · repeatability|Independent event or action reconstruction and later game blocks|Official totals, manual sample and simpler role rate. Arithmetic agreement, reliability and residual calibration|Withhold rates on failed totals and trait language on unstable measures|
|D · distributions|Next opponent attempt, first resolution or possession return|Offense-only prior against added defense. Held-out category log loss or point RMSE for scalar outcomes|Do not infer redirection from realized misses|
|P · partners|Beneficiary outcomes next 10 team games with exposure|Role, lineup main effects and additive RAPM versus directional term. Per-opportunity deviance and aggregated RMSE|No isolated partner attribution without separation and support|
|F · film|Cue, interval, assignment, action or timing|Independent double coding, simple nearest-player or fixed-distance heuristic. Macro F1, timing error and agreement|Limit weak labels to retrieval, suppress individual grades|
|V · value|Held-out observed return and blind option ordering|Clock-zone-role model and peer policy. RMSE for factual value, rank concordance for supported alternatives|No off-policy recommendation based on factual RMSE alone|
|T · transfer|Later encounter or unseen role, style or opponent|No-change hierarchical baseline plus prior exposure and difficulty. RMSE for returns and log loss for choices|Describe variation only, withhold learning claims|
|I · latent skill|Independent reviewer grades in later games|Role, item difficulty, player workload and prior raw success. Log loss and posterior calibration|Report separate observed rates if common scale fails|

### Five candidate primary comparisons

Only freeze a comparison after passing the prerequisite measurement gates. If a comparison is infeasible, retain it in the planned family as unavailable with no rejection. Do not replace it with a favorable secondary result.

|Area|Proposed comparison|Practical margin|Guard|
|---|---|---|---|
|A|Add pre-catch screen sequence and weak-side edges to a clock, lineup and ball-state model for remaining possession points|≥1% relative RMSE reduction|Same pre-release cutoff. Compare with ball-only and shuffled edges|
|B|Add partner terms to additive player effects for recipient points per 100 in next 10 team games|≥0.5 points/100 lower RMSE|Preserve zero-scoring possessions and show substitution support|
|C|Add defense to offense, context and active-player prior for next shooter-zone distribution|≥0.005 nats per attempt lower log loss|Check C04 against frozen prices and C11 against total return|
|D|Compare D07 option ordering with a turnover-minimizing rule on independent blind choice pairs|≥5 percentage points greater preferred-option agreement|Report unresolved pairs, tie rate and transition sensitivity|
|E|Add domain scores to role, exposure, cue difficulty and prior response rates for later blind judgments|≥0.01 nats per judgment lower log loss|Require stable anchors and no identity leakage to reviewers|

These margins are design choices. Validate their relevance with analyst review and feasibility simulations before registration. Gains in these tests cannot certify causal policy impact or automatic deployment.

## 2. Samples, time and matching

- Reserve seasons ending 2015–17 for initial development, then expand training through year $y-1$ and evaluate each of 2018–26 separately. Use actual label availability strictly before the origin and the forecast's own embargo. If training is too short, use locked defaults. Never fit scaling, imputation, detector thresholds, priors, strength ratings, clustering or winner selection on future rows. Split by entire game before any windowing.
- For historical replay store observation time, first available time, revision and imported time. Use the latest eligible vintage. Missing reliable publication time limits evidence to retrospective analysis. Freeze same-day decisions at their pregame or pre-move cutoff, remove ambiguous trade-day games and exclude labels whose follow-up overlaps the forecast origin. Extend tests with revised outcomes and future rows and require earlier outputs to remain identical.
- Show strict, strict outcome subset when defined, strict plus sensitivity, and all-history repaired panels with separate repair attribution. Publish regular season and playoffs separately. Keep player, roster, package and game keys stable. Separate veteran trades, free agents, waiver claims and offseason timing flags. A reused trade ID needs a dated source package key. Unmatched identities are attrition. Never use destination outcomes to resolve them.
- For acquisition transfer use actual pre-move records, realized destination and on-roster opportunity. Report next 1/10/20/82 team games when closed. Preserve the original endpoint rules for inactive games, shortened follow-up and repeated acquisitions. Separately test minutes, points plus rebounds plus assists, usage, rotation and incumbent spillovers. A per-minute effect needs a companion availability and exposure model. Observed destinations cannot identify the value of rejected destinations.
- V13 case accounting in `var/skills_v13/bench/attrition.csv` is a local reference. At horizon 20 its strict row lists 1,675 cases, 1,594 linked and 1,438 with PRA. Verify keys and labels afresh before claiming any overlap. The strict game count is never the acquisition sample size.
- For the two optical periods use a separate pilot. Partition games chronologically within each source into 60/20/20 development, tuning and sealed test blocks before labeling. Deduplicate related clips before partitioning. Train old to new as an explicit transport stress test. New to old is diagnostic only. Compare full event baseline, event baseline on spatial support and enriched model on identical rows. Two time periods cannot establish twelve-season spatial stability or separate source effects from era.

## 3. Measurement before modeling

1. **Integrity.** Reconcile counts, roles, periods, clock ties, scoring and transitions on every retained row. Fail closed on duplicate keys or a future input. Reconcile side totals exactly including explicit adjustments. Publish affected rows for each filter and all missing states. Compare separately with independently parsed event samples. Coordinates require both numeric range tests and film checks.
2. **Sampling.** Begin with a proposed 40 games per optical provider, stratified by team, competition, observed completeness and clock. Randomly draw 10 distinct opportunities per game including negative examples. Log inclusion probabilities. If rights or availability reduce this target, report the shortfall. Oversample rare cues only in a tracked auxiliary sample, with inverse sampling weights for prevalence. Split before drawing examples. This 800-opportunity pilot estimates label feasibility, not adequate power for all player pairs.
3. **Blind annotation.** Two independent reviewers see a prefix ending at the cue without outcome, model output or analyst thesis. Randomize order, mask identity where feasible and record recognizability. Collect feasible options, acceptable set, threat, role, confidence and ambiguity. Lock judgments before a different pass reveals the action and execution. A third reviewer adjudicates disagreements. Retain both original judgments. No unknown grade becomes a negative. Reserve reviewers and games for the final test.
4. **Proposed label gates.** Report class prevalence, confusion, sensitivity, precision, macro F1 and agreement by provider. Require game-bootstrap lower 95% bound of chance-corrected agreement ≥0.70 and macro F1 ≥0.75 against adjudication for automated tactical use. Require at least 30 positives and 30 negatives per provider for a label decision. Use ordinal weighted kappa for ordered grades and absolute agreement ICC for times. Match intervals one-to-one with intersection over union ≥0.5. Require median absolute onset error ≤100 ms and 90th percentile ≤250 ms. Rerun timing conclusions under ±200 ms perturbations.
5. **Stability.** Split whole games within season by alternating schedule blocks, compare halves and rolling windows, stratify by role and exposure, then test later seasons. Use Spearman–Brown $2r/(1+r)$ only for exchangeable equal halves. Require lower 95% reliability bound ≥0.60 for a persistent trait claim and independent later-game direction. A context-sensitive mechanism may still be published as a conditional description. Test redundancy with held-out residualization against the nearest M reference and established box, tracking and RAPM measures.
6. **Support.** Always publish raw denominators. Proposed player display floor is 10 games and 200 effective possessions or 40 independently graded opportunities over 10 games. Partner contrasts require 100 effective possessions and 5 games per arm, plus at least 10 games across arms. Require overlap balance with absolute standardized mean differences ≤0.10 after adjustment. Display a marked estimate without a directional claim when intervals cross zero. Suppress rankings if a player's 95% interval spans more than one training-population SD. No unseen pair receives an empirical estimate.
7. **Missingness.** Model observability from pre-action covariates, contrast complete and missing cases, report positivity and weighted sensitivity. For bounded outcomes in $[l,u]$ with observed fraction $q$, report $[q\bar y+(1-q)l,q\bar y+(1-q)u]$. For unbounded outcomes use stated pattern-mixture shifts of ±0.25 and ±0.5 training SD. Never infer full-history frame availability with weighting where an era has no coordinates.

## 4. Increment, uncertainty and evidence

Compare each card alone, added to a simple baseline, added to the strongest eligible incumbent, jointly by family, and removed from the joint model. Include exposure-only, missingness-only and shuffled controls. Hold cases, time, model capacity and tuning budget fixed. On the full eligible population issue incumbent fallback wherever challenger support is absent. Show paired intersection and full-policy coverage separately.

For team and player questions include rolling means, eFG, usage, assist rate, turnover rate, on/off, ridge RAPM, role and schedule strength. For registered outcomes use [V13 references and status](../versions/V13.md), [primary results](../versions/v13-primary.csv) and the [evaluation contract](../platform/10-scientific-validation.md). Inventory V1–V13 by endpoint, case ID, clock, unit, population and loss. Label each frozen, historical refit, absent or incompatible. Match the retained specialist and any earlier-fold selector. V13 remains experimental. Do not benchmark tactical label F1 against a veteran wins forecast. Keep the V12 prospective lock unchanged.

For observations $n$ with nonnegative locked weights,

$$
L_{\rm RMSE}=\sqrt{\frac{\sum w_n(y_n-\hat y_n)^2}{\sum w_n}},\quad
L_{\rm log}=-\frac{\sum w_n\log\hat p_n(y_n)}{\sum w_n},\quad
n_{\rm eff}=\frac{(\sum w_n)^2}{\sum w_n^2}.
$$

Log and disclose flooring at $10^{-8}$ followed by renormalization. Use Brier score for event risk, calibration intercept and slope, reliability plots and observed frequencies. For distributions use CRPS, 50/80/95% coverage, interval width and tails. Report $\Delta=L_{\rm new}-L_{\rm control}$ and $1-L_{\rm new}/L_{\rm control}$ when the denominator is positive. Recompute nonlinear scores on every draw. For benefit scores reverse the sign so negative loss differences consistently favor the candidate.

- Use paired whole-game blocks for within-season measurement and contiguous 14-day blocks for serial dependence sensitivity, with 7- and 28-day alternatives. Resample packages jointly for acquisition, repeat with player clustering and leave-team-out. Keep all related clips, lineups and both teams together. Rerun nuisance estimation in full-pipeline draws. Report 2,000 paired draws with seed 41201 and 95% percentile intervals. Distinguish fixed-model test uncertainty from refit uncertainty. Effective weights cannot replace cluster counts.
- For cross-season inference report annual effects, equal-year and opportunity-weighted summaries, worst-year harm and leave-one-year-out. Exact paired season sign flips require symmetric independent changes. Expanding training folds can violate this, so display dependence sensitivity and avoid confirmatory claims when unjustified. Nine nonzero years have minimum two-sided p of 0.00390625. Two eras have minimum 0.5. Spatial pilot results remain exploratory.
- Control the five primary comparisons with Holm at 0.05 across all five. Within the 60-card exploratory screen report raw values and Benjamini–Yekutieli adjusted q at 0.10 allowing dependence, separately tagging the planned outcome per card. Any additional windows or interactions are exploratory. For 60 Holm contrasts the first cutoff 0.000833 is unattainable with nine signs. Do not redefine the family after analysis.
- Before testing, use earlier block variance $s_b^2$ for a rough detectable paired difference $(z_{1-\alpha/2}+z_{0.8})s_b/\sqrt B$ for $B$ independent blocks. At five-test first-step alpha 0.01 and nine blocks the normal approximation is about 1.14 block SD. Simulate 5,000 panel draws preserving cluster sizes, attrition, dependence, tie rates and multiplicity for final power. Flag <80% power at the target margin. Report effect bounds rather than declaring equivalence from non-rejection.
- A forecast promotion candidate must meet the practical margin, have a corrected rejection and an upper paired loss bound below zero, remain calibrated and retain coverage with fallback. Predefine critical groups by role, team, era, source, competition and move mechanism. Flag relative loss increases >2% and withhold broad use for unresolved critical harms or unavailable support. No result here changes production.

## 5. Falsification suite

|Fixture|Required behavior|
|---|---|
|One passer, five equal passers, then zero assists|A01 equals 1, 5, missing. A02 equals zero when all makes are confirmed unassisted|
|Dummy screener and two symmetric contributors|Dummy gets zero, equals split equally, total equals modeled increment|
|Perfectly linked teammates, one never sits|No individual B01. A prior may be shown only as a forecast|
|Synthetic asymmetric +4 and −1 edges with randomized substitutions|Recover signs and B08 +5 at sufficient exposure. Under hidden confounding report bias|
|Identical offense laws, then disjoint laws|C01 equals 0 then log 2. Same prices give zero C04 even when JS is high|
|Fewer close attempts but more shooting fouls|C05 can improve while C11 worsens|
|High-value pass missed, poor pull-up made|Pre-action ranks unchanged when only outcome is swapped|
|Two equally good actions with noisy estimates|Report apparent maximization regret under the null|
|Masked corner, shifted clock, repeated frame|Abstain on the missing assignment. Do not create extra opportunities|
|Repeated exposure without learning and adaptive opponent selection|Naive slope can move. Report schedule and repetition bias|
|Reviewer severity correlated with provider|Do not combine latent scales without bridge items|
|Future rows appended or corrected after cutoff|Prior features, selections and predictions must remain byte-identical|

For stochastic recovery generate 1,000 seeded panels per regime. Include additive-only data, sparse interactions, nonrandom substitutions and informative missingness. Report bias, coverage and false discovery with binomial uncertainty. Demand nominal 95% interval coverage compatible with 95% under correctly specified simulations and show degradation under violations. Record failures even when a leaderboard improves.

## 6. Reproduction and agent handoff

~~~text
freeze source digests, code revision, labels, rights, cutoffs and tests
for origin in chronological folds:
    assign whole games and related clips before sampling
    train only on records and closed labels available before origin
    fit nuisance models out of fold and select controls on earlier blocks
    build the same eligible rows for candidate and control
    emit predictions, missing reasons, prior fallback and sufficient statistics
reconcile raw sums, adjudication, uncertainty, controls and harms
publish the permitted claim level for each metric and stratum
~~~

A report should begin with a falsifiable question such as “Did the opponent’s usual high-value shooters lose attempts, or did those players just miss?” Retrieve all eligible possessions before choosing examples. Require the population, denominator, observed versus expected values, uncertainty, source version, time window and strongest rival explanation. Pick one typical possession nearest the median effect, one strong example and one contrary example matched on game state. Use a deterministic tie break by game and source row. Include timestamps only for permitted, verified intervals. If no synchronized film exists, provide an event reference and omit visual claims.

Store the plan digest, environment, seeds, draw counts, fitted artifacts, inputs, joins, exclusions, case-level forecasts, paired losses, uncertainty, adverse results and reproduction commands under a new immutable study ID. Follow the [working-paper process](../standard.md) after an empirical run. Preserve the private case boundary. A finding may be classified as verified accounting, repeatable description, incremental prediction, scenario under assumptions or unresolved. None justifies a psychological diagnosis or an unqualified judgment about a player's intelligence.
