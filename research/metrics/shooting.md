# Shooting

[All families](catalog.md) · [Evidence guide](README.md)

Design records only. A metric's presence here does not establish validation or implementation.

## M009 · Field goal accuracy

How does field goal accuracy vary within shooter game?

Compute for team, player and opponent. Include recorded blocked attempts.

**Formula** — M/A

**Unit** — share

**Denominator** — Compute for team, player and opponent. Include recorded blocked attempts. | M/A

**Assumption** — separate penalty trips and heaves must hold

**Benchmark** — box eFG

**Falsifier** — Check P equals twice M plus T plus F after adjustments. Technical free throws require a declared inclusion policy.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M010 · Effective field goal accuracy

How does effective field goal accuracy vary within shooter game?

May exceed one. Gives credit for the extra point on made threes.

**Formula** — (M+0.5T)/A

**Unit** — fraction

**Denominator** — May exceed one. Gives credit for the extra point on made threes. | (M+0.5T)/A

**Assumption** — separate penalty trips and heaves must hold

**Benchmark** — box eFG

**Falsifier** — Check P equals twice M plus T plus F after adjustments. Technical free throws require a declared inclusion policy.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M011 · Conventional true shooting

How does conventional true shooting vary within shooter game?

The 0.44 multiplier is a convention. Do not infer possession counts from it when trips are known.

**Formula** — P/[2(A+0.44B)]

**Unit** — fraction

**Denominator** — The 0.44 multiplier is a convention. Do not infer possession counts from it when trips are known. | P/[2(A+0.44B)]

**Assumption** — separate penalty trips and heaves must hold

**Benchmark** — box eFG

**Falsifier** — Check P equals twice M plus T plus F after adjustments. Technical free throws require a declared inclusion policy.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M012 · Trip-based true shooting

How does trip-based true shooting vary within shooter game?

Count standalone shooting trips replacing a shot, excluding linked bonus attempts from J. P_s includes linked bonus points.

**Formula** — P_s/[2(A+J_s)]

**Unit** — fraction

**Denominator** — Count standalone shooting trips replacing a shot, excluding linked bonus attempts from J. P_s includes linked bonus points. | P_s/[2(A+J_s)]

**Assumption** — separate penalty trips and heaves must hold

**Benchmark** — box eFG

**Falsifier** — Check P equals twice M plus T plus F after adjustments. Technical free throws require a declared inclusion policy.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M013 · Two-point accuracy

How does two-point accuracy vary within shooter game?

Use only valid two-point attempts. Audit zero denominators.

**Formula** — (M-T)/(A-U)

**Unit** — share

**Denominator** — Use only valid two-point attempts. Audit zero denominators. | (M-T)/(A-U)

**Assumption** — separate penalty trips and heaves must hold

**Benchmark** — box eFG

**Falsifier** — Check P equals twice M plus T plus F after adjustments. Technical free throws require a declared inclusion policy.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M014 · Three-point accuracy

How does three-point accuracy vary within shooter game?

Publish empirical Bayes estimates alongside observed counts for small samples.

**Formula** — T/U

**Unit** — share

**Denominator** — Publish empirical Bayes estimates alongside observed counts for small samples. | T/U

**Assumption** — separate penalty trips and heaves must hold

**Benchmark** — box eFG

**Falsifier** — Check P equals twice M plus T plus F after adjustments. Technical free throws require a declared inclusion policy.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M015 · Free-throw accuracy

How does free-throw accuracy vary within shooter game?

Separate technical shooter selection from ordinary foul shooting.

**Formula** — F/B

**Unit** — share

**Denominator** — Separate technical shooter selection from ordinary foul shooting. | F/B

**Assumption** — separate penalty trips and heaves must hold

**Benchmark** — box eFG

**Falsifier** — Check P equals twice M plus T plus F after adjustments. Technical free throws require a declared inclusion policy.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M016 · Three-point attempt share

How does three-point attempt share vary within shooter game?

A relocation of attempts between twos and threes can move this without changing pace.

**Formula** — U/A

**Unit** — share

**Denominator** — A relocation of attempts between twos and threes can move this without changing pace. | U/A

**Assumption** — separate penalty trips and heaves must hold

**Benchmark** — box eFG

**Falsifier** — Check P equals twice M plus T plus F after adjustments. Technical free throws require a declared inclusion policy.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M017 · Rim share

How does rim share vary within shot?

Located twos strictly inside four feet. Report coordinate coverage.

**Formula** — A_{r<4,2}/A_L

**Unit** — share

**Denominator** — Located twos strictly inside four feet. Report coordinate coverage. | A_{r<4,2}/A_L

**Assumption** — reflect both baskets and vary radius must hold

**Benchmark** — league zone mix

**Falsifier** — Rim, short, midrange, corner and arc counts partition valid located shots. Deep and heave indicators overlap and must never be added to that partition.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M018 · Short paint proxy

How does short paint proxy vary within shot?

A distance band regardless of lane width. Do not describe as a paint touch.

**Formula** — A_{4\le r<10,2}/A_L

**Unit** — share

**Denominator** — A distance band regardless of lane width. Do not describe as a paint touch. | A_{4\le r<10,2}/A_L

**Assumption** — reflect both baskets and vary radius must hold

**Benchmark** — league zone mix

**Falsifier** — Rim, short, midrange, corner and arc counts partition valid located shots. Deep and heave indicators overlap and must never be added to that partition.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M019 · Midrange share

How does midrange share vary within shot?

All remaining located twos including long twos near the line.

**Formula** — A_{r\ge10,2}/A_L

**Unit** — share

**Denominator** — All remaining located twos including long twos near the line. | A_{r\ge10,2}/A_L

**Assumption** — reflect both baskets and vary radius must hold

**Benchmark** — league zone mix

**Falsifier** — Rim, short, midrange, corner and arc counts partition valid located shots. Deep and heave indicators overlap and must never be added to that partition.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M020 · Corner share

How does corner share vary within shot?

Keep separate left and right estimates with the same orientation.

**Formula** — A_{\mathrm{corner},3}/A_L

**Unit** — share

**Denominator** — Keep separate left and right estimates with the same orientation. | A_{\mathrm{corner},3}/A_L

**Assumption** — reflect both baskets and vary radius must hold

**Benchmark** — league zone mix

**Falsifier** — Rim, short, midrange, corner and arc counts partition valid located shots. Deep and heave indicators overlap and must never be added to that partition.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M021 · Arc share

How does arc share vary within shot?

Located threes outside the corner definition including deep attempts.

**Formula** — A_{\mathrm{noncorner},3}/A_L

**Unit** — share

**Denominator** — Located threes outside the corner definition including deep attempts. | A_{\mathrm{noncorner},3}/A_L

**Assumption** — reflect both baskets and vary radius must hold

**Benchmark** — league zone mix

**Falsifier** — Rim, short, midrange, corner and arc counts partition valid located shots. Deep and heave indicators overlap and must never be added to that partition.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M022 · Deep attempt pressure

How does deep attempt pressure vary within shot?

Flag heaves separately. Repeat at 28 and 30 feet.

**Formula** — 100 A_{r\ge27,3}/C_f

**Unit** — attempts per 100

**Denominator** — Flag heaves separately. Repeat at 28 and 30 feet. | 100 A_{r\ge27,3}/C_f

**Assumption** — reflect both baskets and vary radius must hold

**Benchmark** — league zone mix

**Falsifier** — Rim, short, midrange, corner and arc counts partition valid located shots. Deep and heave indicators overlap and must never be added to that partition.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M023 · Mean launch distance

How does mean launch distance vary within shot?

Inspect coordinate spikes and missing distances by season.

**Formula** — \sum_j r_j/A_L

**Unit** — feet

**Denominator** — Inspect coordinate spikes and missing distances by season. | \sum_j r_j/A_L

**Assumption** — reflect both baskets and vary radius must hold

**Benchmark** — league zone mix

**Falsifier** — Rim, short, midrange, corner and arc counts partition valid located shots. Deep and heave indicators overlap and must never be added to that partition.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M024 · Zone diversity

How does zone diversity vary within shot?

Use the five disjoint zone shares and zero contribution for empty bins.

**Formula** — -\sum_z f_z\log f_z

**Unit** — nats

**Denominator** — Use the five disjoint zone shares and zero contribution for empty bins. | -\sum_z f_z\log f_z

**Assumption** — reflect both baskets and vary radius must hold

**Benchmark** — league zone mix

**Falsifier** — Rim, short, midrange, corner and arc counts partition valid located shots. Deep and heave indicators overlap and must never be added to that partition.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M025 · Expected field points

How does expected field points vary within attempt?

Measures the quality of selected chances under the reference finisher.

**Formula** — \sum_j v_j p_j/A

**Unit** — points per attempt

**Denominator** — Measures the quality of selected chances under the reference finisher. | \sum_j v_j p_j/A

**Assumption** — hide shooter and entire game must hold

**Benchmark** — zone-only prior

**Falsifier** — Compare within location, clock and shooter-volume bands. A model can be well calibrated league-wide and biased for one role.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## M026 · Expected effective accuracy

How does expected effective accuracy vary within attempt?

Compare against realized effective accuracy on identical attempts.

**Formula** — \sum_j v_jp_j/(2A)

**Unit** — fraction

**Denominator** — Compare against realized effective accuracy on identical attempts. | \sum_j v_jp_j/(2A)

**Assumption** — hide shooter and entire game must hold

**Benchmark** — zone-only prior

**Falsifier** — Compare within location, clock and shooter-volume bands. A model can be well calibrated league-wide and biased for one role.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## M027 · Opportunity value

How does opportunity value vary within attempt?

Combines frequency and quality. Rebound paths remain observed.

**Formula** — 100\sum_j v_jp_j/C_f

**Unit** — points per 100

**Denominator** — Combines frequency and quality. Rebound paths remain observed. | 100\sum_j v_jp_j/C_f

**Assumption** — hide shooter and entire game must hold

**Benchmark** — zone-only prior

**Falsifier** — Compare within location, clock and shooter-volume bands. A model can be well calibrated league-wide and biased for one role.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## M028 · Finishing above context

How does finishing above context vary within attempt?

Observational residual includes unmeasured contest and execution.

**Formula** — 100\sum_j v_j(H_j-p_j)/C_f

**Unit** — points per 100

**Denominator** — Observational residual includes unmeasured contest and execution. | 100\sum_j v_j(H_j-p_j)/C_f

**Assumption** — hide shooter and entire game must hold

**Benchmark** — zone-only prior

**Falsifier** — Compare within location, clock and shooter-volume bands. A model can be well calibrated league-wide and biased for one role.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## M029 · Finishing above own prior

How does finishing above own prior vary within attempt?

Lagged shooter ability removes some predictable talent.

**Formula** — 100\sum_j v_j(H_j-q_j)/C_f

**Unit** — points per 100

**Denominator** — Lagged shooter ability removes some predictable talent. | 100\sum_j v_j(H_j-q_j)/C_f

**Assumption** — hide shooter and entire game must hold

**Benchmark** — zone-only prior

**Falsifier** — Compare within location, clock and shooter-volume bands. A model can be well calibrated league-wide and biased for one role.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## M030 · Role difficulty

How does role difficulty vary within attempt?

Difference between models at the same attempt mix. Diagnose shooter priors.

**Formula** — A^{-1}\sum_j(q_j-p_j)

**Unit** — probability difference

**Denominator** — Difference between models at the same attempt mix. Diagnose shooter priors. | A^{-1}\sum_j(q_j-p_j)

**Assumption** — hide shooter and entire game must hold

**Benchmark** — zone-only prior

**Falsifier** — Compare within location, clock and shooter-volume bands. A model can be well calibrated league-wide and biased for one role.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## M031 · Expected shot variance

How does expected shot variance vary within attempt?

Conditional independence benchmark. Add covariance for joint predictions.

**Formula** — \sum_j v_j^2q_j(1-q_j)

**Unit** — points squared

**Denominator** — Conditional independence benchmark. Add covariance for joint predictions. | \sum_j v_j^2q_j(1-q_j)

**Assumption** — hide shooter and entire game must hold

**Benchmark** — zone-only prior

**Falsifier** — Compare within location, clock and shooter-volume bands. A model can be well calibrated league-wide and biased for one role.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## M032 · Quality dispersion

How does quality dispersion vary within attempt?

Measures spread of assigned difficulty. Compare means separately.

**Formula** — A^{-1}\sum_j(p_j-\bar p)^2

**Unit** — probability squared

**Denominator** — Measures spread of assigned difficulty. Compare means separately. | A^{-1}\sum_j(p_j-\bar p)^2

**Assumption** — hide shooter and entire game must hold

**Benchmark** — zone-only prior

**Falsifier** — Compare within location, clock and shooter-volume bands. A model can be well calibrated league-wide and biased for one role.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## M033 · Expected game rate

How does expected game rate vary within player game?

Sum shot probabilities in each game and divide by positive attempt count.

**Formula** — e_g/n_g

**Unit** — share

**Denominator** — Sum shot probabilities in each game and divide by positive attempt count. | e_g/n_g

**Assumption** — shuffle order within games must hold

**Benchmark** — matched binomial

**Falsifier** — Fix actual attempts and season totals for the simple permutation baseline. Also fit the earlier continuation model to evaluate dependence of later attempts on prior results.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then clustered identical-law placebo

## M034 · Weighted dispersion

How does weighted dispersion vary within player game?

Evaluate relative to a fitted expectation with identical exposure.

**Formula** — \sum_g(m_g-e_g)^2/n_g

**Unit** — weighted sum

**Denominator** — Evaluate relative to a fitted expectation with identical exposure. | \sum_g(m_g-e_g)^2/n_g

**Assumption** — shuffle order within games must hold

**Benchmark** — matched binomial

**Falsifier** — Fix actual attempts and season totals for the simple permutation baseline. Also fit the earlier continuation model to evaluate dependence of later attempts on prior results.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then clustered identical-law placebo

## M035 · Binomial benchmark

How does binomial benchmark vary within player game?

Conditional variance of a game rate for A season attempts and fixed total makes, when A exceeds one.

**Formula** — p(1-p)(A-n_g)/(n_g(A-1))

**Unit** — rate squared

**Denominator** — Conditional variance of a game rate for A season attempts and fixed total makes, when A exceeds one. | p(1-p)(A-n_g)/(n_g(A-1))

**Assumption** — shuffle order within games must hold

**Benchmark** — matched binomial

**Falsifier** — Fix actual attempts and season totals for the simple permutation baseline. Also fit the earlier continuation model to evaluate dependence of later attempts on prior results.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then clustered identical-law placebo

## M036 · Excess variance

How does excess variance vary within player game?

V is the selected dispersion statistic. State equal-game or attempt weighting.

**Formula** — V/E_0[V]-1

**Unit** — relative excess

**Denominator** — V is the selected dispersion statistic. State equal-game or attempt weighting. | V/E_0[V]-1

**Assumption** — shuffle order within games must hold

**Benchmark** — matched binomial

**Falsifier** — Fix actual attempts and season totals for the simple permutation baseline. Also fit the earlier continuation model to evaluate dependence of later attempts on prior results.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then clustered identical-law placebo

## M037 · Upside exposure

How does upside exposure vary within player game?

Divide by its own null expectation for the upside index.

**Formula** — \sum_g[\max(m_g-e_g,0)/n_g]^2

**Unit** — squared rates

**Denominator** — Divide by its own null expectation for the upside index. | \sum_g[\max(m_g-e_g,0)/n_g]^2

**Assumption** — shuffle order within games must hold

**Benchmark** — matched binomial

**Falsifier** — Fix actual attempts and season totals for the simple permutation baseline. Also fit the earlier continuation model to evaluate dependence of later attempts on prior results.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then clustered identical-law placebo

## M038 · Downside exposure

How does downside exposure vary within player game?

Estimate independently. High risk can result from highly variable volume.

**Formula** — \sum_g[\max(e_g-m_g,0)/n_g]^2

**Unit** — squared rates

**Denominator** — Estimate independently. High risk can result from highly variable volume. | \sum_g[\max(e_g-m_g,0)/n_g]^2

**Assumption** — shuffle order within games must hold

**Benchmark** — matched binomial

**Falsifier** — Fix actual attempts and season totals for the simple permutation baseline. Also fit the earlier continuation model to evaluate dependence of later attempts on prior results.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then clustered identical-law placebo

## M039 · Cold-game residual

How does cold-game residual vary within player game?

Restrict to games with at least five threes and state G explicitly.

**Formula** — \sum_g(1_{m_g=0}-P_0(m_g=0))/G

**Unit** — rate difference

**Denominator** — Restrict to games with at least five threes and state G explicitly. | \sum_g(1_{m_g=0}-P_0(m_g=0))/G

**Assumption** — shuffle order within games must hold

**Benchmark** — matched binomial

**Falsifier** — Fix actual attempts and season totals for the simple permutation baseline. Also fit the earlier continuation model to evaluate dependence of later attempts on prior results.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then clustered identical-law placebo

## M040 · Early-attempt excess

How does early-attempt excess vary within player game?

Use k of 3, 5 and 7. Condition on reaching k and do not model a stop at the artificial cutoff.

**Formula** — V_{1:k}/E_0[V_{1:k}]-1

**Unit** — relative excess

**Denominator** — Use k of 3, 5 and 7. Condition on reaching k and do not model a stop at the artificial cutoff. | V_{1:k}/E_0[V_{1:k}]-1

**Assumption** — shuffle order within games must hold

**Benchmark** — matched binomial

**Falsifier** — Fix actual attempts and season totals for the simple permutation baseline. Also fit the earlier continuation model to evaluate dependence of later attempts on prior results.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then clustered identical-law placebo

## M097 · Quick release share

How does quick release share vary within touch to release?

Zero dribbles and touch under two seconds. A catch-and-shoot proxy.

**Formula** — A_{b=0,t<2}/A_{\mathrm{valid}}

**Unit** — share

**Denominator** — Zero dribbles and touch under two seconds. A catch-and-shoot proxy. | A_{b=0,t<2}/A_{\mathrm{valid}}

**Assumption** — vary clock alignment by a frame must hold

**Benchmark** — pull-up share

**Falsifier** — Compare continuous and bucketed models on identical rows. Releases may have overlapping vendor categories.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M098 · Pull-up share

How does pull-up share vary within touch to release?

Use a stable label source, version and eligible competition.

**Formula** — A_{\mathrm{pull}}/A_{\mathrm{tagged}}

**Unit** — share

**Denominator** — Use a stable label source, version and eligible competition. | A_{\mathrm{pull}}/A_{\mathrm{tagged}}

**Assumption** — vary clock alignment by a frame must hold

**Benchmark** — pull-up share

**Falsifier** — Compare continuous and bucketed models on identical rows. Releases may have overlapping vendor categories.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M099 · Step-back rate

How does step-back rate vary within touch to release?

Flag overlap with pull-up label before pooling.

**Formula** — 100A_{\mathrm{step}}/C

**Unit** — attempts per 100

**Denominator** — Flag overlap with pull-up label before pooling. | 100A_{\mathrm{step}}/C

**Assumption** — vary clock alignment by a frame must hold

**Benchmark** — pull-up share

**Falsifier** — Compare continuous and bucketed models on identical rows. Releases may have overlapping vendor categories.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M100 · Movement shot share

How does movement shot share vary within touch to release?

Pre-release speed threshold or vendor tag. Running labels are a narrower proxy.

**Formula** — A_{\mathrm{moving}}/A_{\mathrm{valid}}

**Unit** — share

**Denominator** — Pre-release speed threshold or vendor tag. Running labels are a narrower proxy. | A_{\mathrm{moving}}/A_{\mathrm{valid}}

**Assumption** — vary clock alignment by a frame must hold

**Benchmark** — pull-up share

**Falsifier** — Compare continuous and bucketed models on identical rows. Releases may have overlapping vendor categories.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M101 · Mean dribbles

How does mean dribbles vary within touch to release?

Count dribbles since last control transfer. Show zero share too.

**Formula** — E[b\mid shot]

**Unit** — dribbles

**Denominator** — Count dribbles since last control transfer. Show zero share too. | E[b\mid shot]

**Assumption** — vary clock alignment by a frame must hold

**Benchmark** — pull-up share

**Falsifier** — Compare continuous and bucketed models on identical rows. Releases may have overlapping vendor categories.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M102 · Mean touch duration

How does mean touch duration vary within touch to release?

Flag negative and impossible times rather than capping silently.

**Formula** — E[t\mid shot]

**Unit** — seconds

**Denominator** — Flag negative and impossible times rather than capping silently. | E[t\mid shot]

**Assumption** — vary clock alignment by a frame must hold

**Benchmark** — pull-up share

**Falsifier** — Compare continuous and bucketed models on identical rows. Releases may have overlapping vendor categories.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M103 · Late-clock share

How does late-clock share vary within touch to release?

Use actual shot clock. Remaining period time is a different quantity.

**Formula** — A_{clock\le4}/A_{\mathrm{valid}}

**Unit** — share

**Denominator** — Use actual shot clock. Remaining period time is a different quantity. | A_{clock\le4}/A_{\mathrm{valid}}

**Assumption** — vary clock alignment by a frame must hold

**Benchmark** — pull-up share

**Falsifier** — Compare continuous and bucketed models on identical rows. Releases may have overlapping vendor categories.

**Blocker** — independent labels and feasible set

**Next test** — First verify independent labels and feasible set, then blind timing and participant agreement

## M104 · Tight release share

How does tight release share vary within touch to release?

Nearest defender under four feet at release. Recheck under two feet.

**Formula** — A_{\mathrm{def}<4}/A_{\mathrm{valid}}

**Unit** — share

**Denominator** — Nearest defender under four feet at release. Recheck under two feet. | A_{\mathrm{def}<4}/A_{\mathrm{valid}}

**Assumption** — vary clock alignment by a frame must hold

**Benchmark** — pull-up share

**Falsifier** — Compare continuous and bucketed models on identical rows. Releases may have overlapping vendor categories.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## X04 · Replacement shot budget

Does volume offset lower shot value?

Hold reference mix constant. Remove terminal fouls.

**Formula** — sum (observed FGA - reference FGA) times reference points per FGA / games

**Unit** — points/game

**Denominator** — games with FGA and earlier values

**Assumption** — hide shooter and entire game must hold

**Benchmark** — zone-only prior

**Falsifier** — Hold reference mix constant. Remove terminal fouls.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## X07 · Post-screen release delay

How long until the first pass or shot after contact?

Require observed three seconds or estimate censor survival. Separate slips.

**Formula** — mean min(seconds to pass or shot,3)

**Unit** — seconds

**Denominator** — verified ball screens

**Assumption** — vary clock alignment by a frame must hold

**Benchmark** — pull-up share

**Falsifier** — Require observed three seconds or estimate censor survival. Separate slips.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement
