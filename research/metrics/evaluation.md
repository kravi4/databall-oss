# Evaluation

[All families](catalog.md) · [Evidence guide](README.md)

Design records only. A metric's presence here does not establish validation or implementation.

## M193 · Mean squared error

How does mean squared error vary within closed forecast?

Primary continuous possession score. Root for RMSE on the stated scale.

**Formula** — \sum_i w_i(Y_i-p_i)^2/W

**Unit** — outcome squared

**Denominator** — Primary continuous possession score. Root for RMSE on the stated scale. | \sum_i w_i(Y_i-p_i)^2/W

**Assumption** — pair exact rows and shift closure forward must hold

**Benchmark** — retained specialist

**Falsifier** — Compare to a matched reference. Report by season, role, support, destination history and prior exposure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M194 · Mean absolute error

How does mean absolute error vary within closed forecast?

Robust companion to squared loss.

**Formula** — \sum_i w_i|Y_i-p_i|/W

**Unit** — outcome units

**Denominator** — Robust companion to squared loss. | \sum_i w_i|Y_i-p_i|/W

**Assumption** — pair exact rows and shift closure forward must hold

**Benchmark** — retained specialist

**Falsifier** — Compare to a matched reference. Report by season, role, support, destination history and prior exposure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M195 · Brier score

How does brier score vary within closed forecast?

Binary event Z. Sum over categories for the multiclass version.

**Formula** — E[(Z-p)^2]

**Unit** — squared probability

**Denominator** — Binary event Z. Sum over categories for the multiclass version. | E[(Z-p)^2]

**Assumption** — pair exact rows and shift closure forward must hold

**Benchmark** — retained specialist

**Falsifier** — Compare to a matched reference. Report by season, role, support, destination history and prior exposure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M196 · Log loss

How does log loss vary within closed forecast?

Clip for numerical evaluation at a declared epsilon and report clips.

**Formula** — -E[\log p_{\mathrm{observed}}]

**Unit** — nats

**Denominator** — Clip for numerical evaluation at a declared epsilon and report clips. | -E[\log p_{\mathrm{observed}}]

**Assumption** — pair exact rows and shift closure forward must hold

**Benchmark** — retained specialist

**Falsifier** — Compare to a matched reference. Report by season, role, support, destination history and prior exposure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M197 · Calibration intercept

How does calibration intercept vary within closed forecast?

Use logit g with unit slope. Zero is ideal.

**Formula** — a\text{ in }g(EZ)=a+g(p)

**Unit** — log odds

**Denominator** — Use logit g with unit slope. Zero is ideal. | a\text{ in }g(EZ)=a+g(p)

**Assumption** — pair exact rows and shift closure forward must hold

**Benchmark** — retained specialist

**Falsifier** — Compare to a matched reference. Report by season, role, support, destination history and prior exposure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M198 · Calibration slope

How does calibration slope vary within closed forecast?

Estimate intercept jointly. A value below one can indicate excessive spread.

**Formula** — b\text{ in }g(EZ)=a+b g(p)

**Unit** — unitless

**Denominator** — Estimate intercept jointly. A value below one can indicate excessive spread. | b\text{ in }g(EZ)=a+b g(p)

**Assumption** — pair exact rows and shift closure forward must hold

**Benchmark** — retained specialist

**Falsifier** — Compare to a matched reference. Report by season, role, support, destination history and prior exposure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M199 · Interval coverage

How does interval coverage vary within closed forecast?

Pair with mean width and nominal level. Observation intervals need realized labels.

**Formula** — E[1_{L\le Y\le U}]

**Unit** — share

**Denominator** — Pair with mean width and nominal level. Observation intervals need realized labels. | E[1_{L\le Y\le U}]

**Assumption** — pair exact rows and shift closure forward must hold

**Benchmark** — retained specialist

**Falsifier** — Compare to a matched reference. Report by season, role, support, destination history and prior exposure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M200 · Continuous ranked score

How does continuous ranked score vary within closed forecast?

Independent predictive draws X and X prime. Smaller is better.

**Formula** — E|X-y|-\tfrac12 E|X-X'|

**Unit** — outcome units

**Denominator** — Independent predictive draws X and X prime. Smaller is better. | E|X-y|-\tfrac12 E|X-X'|

**Assumption** — pair exact rows and shift closure forward must hold

**Benchmark** — retained specialist

**Falsifier** — Compare to a matched reference. Report by season, role, support, destination history and prior exposure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M201 · Relative loss reduction

How does relative loss reduction vary within study fold?

Positive favors the candidate. Suppress for a zero baseline loss.

**Formula** — 1-L_1/L_0

**Unit** — fraction

**Denominator** — Positive favors the candidate. Suppress for a zero baseline loss. | 1-L_1/L_0

**Assumption** — duplicate one cluster and recompute support must hold

**Benchmark** — frozen prior release

**Falsifier** — A good ranking can still be miscalibrated. A high effective sample does not repair hidden selection.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M202 · Repeatability

How does repeatability vary within study fold?

Disjoint time blocks with equal entity weights as primary for coefficient stability.

**Formula** — {\rm Corr}(b_{\mathrm{early}},b_{\mathrm{late}})

**Unit** — correlation

**Denominator** — Disjoint time blocks with equal entity weights as primary for coefficient stability. | {\rm Corr}(b_{\mathrm{early}},b_{\mathrm{late}})

**Assumption** — duplicate one cluster and recompute support must hold

**Benchmark** — frozen prior release

**Falsifier** — A good ranking can still be miscalibrated. A high effective sample does not repair hidden selection.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M203 · Model reliability

How does model reliability vary within study fold?

Share of variance attributed to persistent heterogeneity under the model.

**Formula** — \tau^2/(\tau^2+v)

**Unit** — fraction

**Denominator** — Share of variance attributed to persistent heterogeneity under the model. | \tau^2/(\tau^2+v)

**Assumption** — duplicate one cluster and recompute support must hold

**Benchmark** — frozen prior release

**Falsifier** — A good ranking can still be miscalibrated. A high effective sample does not repair hidden selection.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M204 · Effective exposure

How does effective exposure vary within study fold?

With policy ratios use decision-level weights. Keep cluster count separate.

**Formula** — (\sum_i w_i)^2/\sum_i w_i^2

**Unit** — equivalent rows

**Denominator** — With policy ratios use decision-level weights. Keep cluster count separate. | (\sum_i w_i)^2/\sum_i w_i^2

**Assumption** — duplicate one cluster and recompute support must hold

**Benchmark** — frozen prior release

**Falsifier** — A good ranking can still be miscalibrated. A high effective sample does not repair hidden selection.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M205 · Support coverage

How does support coverage vary within study fold?

Record why unsupported rows fail. Preserve the original test universe.

**Formula** — \sum_i w_i1_{\mathrm{eligible}}/W

**Unit** — share

**Denominator** — Record why unsupported rows fail. Preserve the original test universe. | \sum_i w_i1_{\mathrm{eligible}}/W

**Assumption** — duplicate one cluster and recompute support must hold

**Benchmark** — frozen prior release

**Falsifier** — A good ranking can still be miscalibrated. A high effective sample does not repair hidden selection.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M206 · Top-list overlap

How does top-list overlap vary within study fold?

J common selections between two size K lists under different refits.

**Formula** — J/(2K-J)

**Unit** — Jaccard index

**Denominator** — J common selections between two size K lists under different refits. | J/(2K-J)

**Assumption** — duplicate one cluster and recompute support must hold

**Benchmark** — frozen prior release

**Falsifier** — A good ranking can still be miscalibrated. A high effective sample does not repair hidden selection.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M207 · Pairwise concordance

How does pairwise concordance vary within study fold?

Use comparable observed pairs and half credit for prediction ties. Do not impute missing options.

**Formula** — P((s_i-s_j)(y_i-y_j)>0)

**Unit** — share

**Denominator** — Use comparable observed pairs and half credit for prediction ties. Do not impute missing options. | P((s_i-s_j)(y_i-y_j)>0)

**Assumption** — duplicate one cluster and recompute support must hold

**Benchmark** — frozen prior release

**Falsifier** — A good ranking can still be miscalibrated. A high effective sample does not repair hidden selection.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M208 · Simulation precision

How does simulation precision vary within study fold?

Independent draws B. Adjust for autocorrelation or use batch means.

**Formula** — \sqrt{\hat p(1-\hat p)/B}

**Unit** — probability SE

**Denominator** — Independent draws B. Adjust for autocorrelation or use batch means. | \sqrt{\hat p(1-\hat p)/B}

**Assumption** — duplicate one cluster and recompute support must hold

**Benchmark** — frozen prior release

**Falsifier** — A good ranking can still be miscalibrated. A high effective sample does not repair hidden selection.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M257 · Treatment propensity

How does treatment propensity vary within eligible risk set?

Estimate using earlier risk sets with known sampling design.

**Formula** — P(A=1\mid X)

**Unit** — probability

**Denominator** — Estimate using earlier risk sets with known sampling design. | P(A=1\mid X)

**Assumption** — inspect pre-trends and remove nearest donor must hold

**Benchmark** — unadjusted difference

**Falsifier** — Do not clip unsupported observations into credibility. Preserve the target population after trimming. Inspect repeated donors.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors

## M258 · Donor odds

How does donor odds vary within eligible risk set?

Defined on overlap only.

**Formula** — e/(1-e)

**Unit** — ratio

**Denominator** — Defined on overlap only. | e/(1-e)

**Assumption** — inspect pre-trends and remove nearest donor must hold

**Benchmark** — unadjusted difference

**Falsifier** — Do not clip unsupported observations into credibility. Preserve the target population after trimming. Inspect repeated donors.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors

## M259 · Balance gap

How does balance gap vary within eligible risk set?

Use treated and reweighted donor means with fixed pooled scale.

**Formula** — (\bar X_1-\bar X_0)/s_{\mathrm{pool}}

**Unit** — standard deviations

**Denominator** — Use treated and reweighted donor means with fixed pooled scale. | (\bar X_1-\bar X_0)/s_{\mathrm{pool}}

**Assumption** — inspect pre-trends and remove nearest donor must hold

**Benchmark** — unadjusted difference

**Falsifier** — Do not clip unsupported observations into credibility. Preserve the target population after trimming. Inspect repeated donors.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors

## M260 · Treated residual

How does treated residual vary within eligible risk set?

Treated mean after untreated prediction.

**Formula** — \overline{D-m}_{1}

**Unit** — points per 100

**Denominator** — Treated mean after untreated prediction. | \overline{D-m}_{1}

**Assumption** — inspect pre-trends and remove nearest donor must hold

**Benchmark** — unadjusted difference

**Falsifier** — Do not clip unsupported observations into credibility. Preserve the target population after trimming. Inspect repeated donors.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors

## M261 · Donor residual

How does donor residual vary within eligible risk set?

Normalize controls separately, including design weights.

**Formula** — \sum_0 o(D-m)/\sum_0 o

**Unit** — points per 100

**Denominator** — Normalize controls separately, including design weights. | \sum_0 o(D-m)/\sum_0 o

**Assumption** — inspect pre-trends and remove nearest donor must hold

**Benchmark** — unadjusted difference

**Falsifier** — Do not clip unsupported observations into credibility. Preserve the target population after trimming. Inspect repeated donors.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors

## M262 · Adjusted treated effect

How does adjusted treated effect vary within eligible risk set?

Subtract preceding two residuals on supported risk sets.

**Formula** — R_1-R_0

**Unit** — points per 100

**Denominator** — Subtract preceding two residuals on supported risk sets. | R_1-R_0

**Assumption** — inspect pre-trends and remove nearest donor must hold

**Benchmark** — unadjusted difference

**Falsifier** — Do not clip unsupported observations into credibility. Preserve the target population after trimming. Inspect repeated donors.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors

## M263 · Pretreatment mismatch

How does pretreatment mismatch vary within eligible risk set?

Use reserved pre-event dates.

**Formula** — \sqrt{\sum_t(y_t-\hat y_t)^2/n}

**Unit** — rating RMSE

**Denominator** — Use reserved pre-event dates. | \sqrt{\sum_t(y_t-\hat y_t)^2/n}

**Assumption** — inspect pre-trends and remove nearest donor must hold

**Benchmark** — unadjusted difference

**Falsifier** — Do not clip unsupported observations into credibility. Preserve the target population after trimming. Inspect repeated donors.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors

## M264 · Sign reversal shock

How does sign reversal shock vary within eligible risk set?

Additive omitted untreated change that cancels the estimate.

**Formula** — \hat\tau

**Unit** — points per 100

**Denominator** — Additive omitted untreated change that cancels the estimate. | \hat\tau

**Assumption** — inspect pre-trends and remove nearest donor must hold

**Benchmark** — unadjusted difference

**Falsifier** — Do not clip unsupported observations into credibility. Preserve the target population after trimming. Inspect repeated donors.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors

## M273 · Observed surprise

How does observed surprise vary within closed simulation?

Fixed common baseline across contestants.

**Formula** — Y-B

**Unit** — points per 100

**Denominator** — Fixed common baseline across contestants. | Y-B

**Assumption** — train on earlier residuals only must hold

**Benchmark** — uncorrected simulator

**Falsifier** — A zero adjustment must give identical prediction. Reject in-sample base forecasts. Verify the squared-loss difference independently.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then held-out calibration by exposure

## M274 · Simulator error

How does simulator error vary within closed simulation?

Target of correction model at a later origin.

**Formula** — e=Y-S

**Unit** — points per 100

**Denominator** — Target of correction model at a later origin. | e=Y-S

**Assumption** — train on earlier residuals only must hold

**Benchmark** — uncorrected simulator

**Falsifier** — A zero adjustment must give identical prediction. Reject in-sample base forecasts. Verify the squared-loss difference independently.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then held-out calibration by exposure

## M275 · Predicted correction

How does predicted correction vary within closed simulation?

Output trained on earlier out-of-time errors.

**Formula** — g(X)

**Unit** — points per 100

**Denominator** — Output trained on earlier out-of-time errors. | g(X)

**Assumption** — train on earlier residuals only must hold

**Benchmark** — uncorrected simulator

**Falsifier** — A zero adjustment must give identical prediction. Reject in-sample base forecasts. Verify the squared-loss difference independently.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then held-out calibration by exposure

## M276 · Correction weight

How does correction weight vary within closed simulation?

Set zero when validation denominator vanishes.

**Formula** — \min(1,\max(0,\sum weg/\sum wg^2))

**Unit** — fraction

**Denominator** — Set zero when validation denominator vanishes. | \min(1,\max(0,\sum weg/\sum wg^2))

**Assumption** — train on earlier residuals only must hold

**Benchmark** — uncorrected simulator

**Falsifier** — A zero adjustment must give identical prediction. Reject in-sample base forecasts. Verify the squared-loss difference independently.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then held-out calibration by exposure

## M277 · Corrected prediction

How does corrected prediction vary within closed simulation?

Score only under the trained information set.

**Formula** — S+ag

**Unit** — points per 100

**Denominator** — Score only under the trained information set. | S+ag

**Assumption** — train on earlier residuals only must hold

**Benchmark** — uncorrected simulator

**Falsifier** — A zero adjustment must give identical prediction. Reject in-sample base forecasts. Verify the squared-loss difference independently.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then held-out calibration by exposure

## M278 · Remaining error

How does remaining error vary within closed simulation?

Retain sign to diagnose bias.

**Formula** — e-ag

**Unit** — points per 100

**Denominator** — Retain sign to diagnose bias. | e-ag

**Assumption** — train on earlier residuals only must hold

**Benchmark** — uncorrected simulator

**Falsifier** — A zero adjustment must give identical prediction. Reject in-sample base forecasts. Verify the squared-loss difference independently.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then held-out calibration by exposure

## M279 · Squared gain

How does squared gain vary within closed simulation?

Positive means improved loss.

**Formula** — 2aeg-a^2g^2

**Unit** — squared rating

**Denominator** — Positive means improved loss. | 2aeg-a^2g^2

**Assumption** — train on earlier residuals only must hold

**Benchmark** — uncorrected simulator

**Falsifier** — A zero adjustment must give identical prediction. Reject in-sample base forecasts. Verify the squared-loss difference independently.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then held-out calibration by exposure

## M280 · Correction alignment

How does correction alignment vary within closed simulation?

Undefined for zero norms. Diagnostic on paired errors.

**Formula** — \sum weg/\sqrt{\sum we^2\sum wg^2}

**Unit** — cosine

**Denominator** — Undefined for zero norms. Diagnostic on paired errors. | \sum weg/\sqrt{\sum we^2\sum wg^2}

**Assumption** — train on earlier residuals only must hold

**Benchmark** — uncorrected simulator

**Falsifier** — A zero adjustment must give identical prediction. Reject in-sample base forecasts. Verify the squared-loss difference independently.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then held-out calibration by exposure

## M297 · Stack prediction

How does stack prediction vary within locked comparison?

Combine only aligned continuous targets.

**Formula** — F^\top w

**Unit** — points per 100

**Denominator** — Combine only aligned continuous targets. | F^\top w

**Assumption** — force fallback and test component removal must hold

**Benchmark** — retained champion

**Falsifier** — Check convex bounds and reproduce component removals with complete downstream refits. No unsupported action is a revealed failure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M298 · Stack mass discrepancy

How does stack mass discrepancy vary within locked comparison?

Also test nonnegativity.

**Formula** — \left|1-\sum_j w_j\right|

**Unit** — absolute error

**Denominator** — Also test nonnegativity. | \left|1-\sum_j w_j\right|

**Assumption** — force fallback and test component removal must hold

**Benchmark** — retained champion

**Falsifier** — Check convex bounds and reproduce component removals with complete downstream refits. No unsupported action is a revealed failure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M299 · Component concentration

How does component concentration vary within locked comparison?

One for a single active component.

**Formula** — \sum_j w_j^2

**Unit** — fraction

**Denominator** — One for a single active component. | \sum_j w_j^2

**Assumption** — force fallback and test component removal must hold

**Benchmark** — retained champion

**Falsifier** — Check convex bounds and reproduce component removals with complete downstream refits. No unsupported action is a revealed failure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M300 · Fallback frequency

How does fallback frequency vary within locked comparison?

f denotes fallback in the deployed procedure.

**Formula** — \sum_i1[f_i]/n

**Unit** — fraction

**Denominator** — f denotes fallback in the deployed procedure. | \sum_i1[f_i]/n

**Assumption** — force fallback and test component removal must hold

**Benchmark** — retained champion

**Falsifier** — Check convex bounds and reproduce component removals with complete downstream refits. No unsupported action is a revealed failure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M301 · Family removal loss

How does family removal loss vary within locked comparison?

Repeat tuning without that family.

**Formula** — L_{\mathrm{removed}}-L_{\mathrm{full}}

**Unit** — loss units

**Denominator** — Repeat tuning without that family. | L_{\mathrm{removed}}-L_{\mathrm{full}}

**Assumption** — force fallback and test component removal must hold

**Benchmark** — retained champion

**Falsifier** — Check convex bounds and reproduce component removals with complete downstream refits. No unsupported action is a revealed failure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M302 · Calibration bias

How does calibration bias vary within locked comparison?

Positive indicates average overprediction.

**Formula** — \bar p-\bar Z

**Unit** — probability difference

**Denominator** — Positive indicates average overprediction. | \bar p-\bar Z

**Assumption** — force fallback and test component removal must hold

**Benchmark** — retained champion

**Falsifier** — Check convex bounds and reproduce component removals with complete downstream refits. No unsupported action is a revealed failure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M303 · Tail nesting violation

How does tail nesting violation vary within locked comparison?

All probabilities concern the same surprise variable.

**Formula** — \max(0,p_5-p_3,p_3-p_1)

**Unit** — probability difference

**Denominator** — All probabilities concern the same surprise variable. | \max(0,p_5-p_3,p_3-p_1)

**Assumption** — force fallback and test component removal must hold

**Benchmark** — retained champion

**Falsifier** — Check convex bounds and reproduce component removals with complete downstream refits. No unsupported action is a revealed failure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## M304 · Release improvement

How does release improvement vary within locked comparison?

Report absolute loss change if reference is zero.

**Formula** — 1-L_T/L_{\mathrm{base}}

**Unit** — fraction

**Denominator** — Report absolute loss change if reference is zero. | 1-L_T/L_{\mathrm{base}}

**Assumption** — force fallback and test component removal must hold

**Benchmark** — retained champion

**Falsifier** — Check convex bounds and reproduce component removals with complete downstream refits. No unsupported action is a revealed failure.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical predictions tie under first index

## X12 · Evidence reversal frequency

How often does a tactical conclusion reverse under a locked sensitivity?

Require identical target and report incomparable samples separately.

**Formula** — fraction with signed contrasts of opposite sign outside neutral bands

**Unit** — fraction

**Denominator** — paired admissible claims

**Assumption** — duplicate one cluster and recompute support must hold

**Benchmark** — frozen prior release

**Falsifier** — Require identical target and report incomparable samples separately.

**Blocker** — locked paired forecasts or defensible joint draws / independent labels and feasible set / verified synchronized tracks and complete visibility

**Next test** — First verify locked paired forecasts or defensible joint draws / independent labels and feasible set / verified synchronized tracks and complete visibility, then identical predictions tie under first index
