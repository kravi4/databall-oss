# Defense

[All families](catalog.md) · [Evidence guide](README.md)

Design records only. A metric's presence here does not establish validation or implementation.

## M121 · Opponent effective accuracy

How does opponent effective accuracy vary within defensive control?

Opponent makes and made threes over their attempts.

**Formula** — (M_a+0.5T_a)/A_a

**Unit** — fraction

**Denominator** — Opponent makes and made threes over their attempts. | (M_a+0.5T_a)/A_a

**Assumption** — restore fouls and offensive boards must hold

**Benchmark** — defensive rating

**Falsifier** — A smaller allowed value means better defense. Prevention values have the opposite sign. Never subtract a defense coefficient twice.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M122 · Opponent opportunity quality

How does opponent opportunity quality vary within defensive control?

Quality allowed excluding offensive shooting identity.

**Formula** — \sum_{j\in A_a}v_jp_j/A_a

**Unit** — points per shot

**Denominator** — Quality allowed excluding offensive shooting identity. | \sum_{j\in A_a}v_jp_j/A_a

**Assumption** — restore fouls and offensive boards must hold

**Benchmark** — defensive rating

**Falsifier** — A smaller allowed value means better defense. Prevention values have the opposite sign. Never subtract a defense coefficient twice.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M123 · Open three leakage

How does open three leakage vary within defensive control?

Verified wide-open releases. Do not infer from made baskets.

**Formula** — 100U_{a,def\ge6}/C_a

**Unit** — attempts per 100

**Denominator** — Verified wide-open releases. Do not infer from made baskets. | 100U_{a,def\ge6}/C_a

**Assumption** — restore fouls and offensive boards must hold

**Benchmark** — defensive rating

**Falsifier** — A smaller allowed value means better defense. Prevention values have the opposite sign. Never subtract a defense coefficient twice.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M124 · Forced turnover rate

How does forced turnover rate vary within defensive control?

Include an unforced or unknown subclass.

**Formula** — 100T_a/C_a

**Unit** — turnovers per 100

**Denominator** — Include an unforced or unknown subclass. | 100T_a/C_a

**Assumption** — restore fouls and offensive boards must hold

**Benchmark** — defensive rating

**Falsifier** — A smaller allowed value means better defense. Prevention values have the opposite sign. Never subtract a defense coefficient twice.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M125 · Shooting foul liability

How does shooting foul liability vary within defensive control?

Count fouls resulting in shooting trips once.

**Formula** — 100J_{a,\mathrm{shoot}}/C_a

**Unit** — trips per 100

**Denominator** — Count fouls resulting in shooting trips once. | 100J_{a,\mathrm{shoot}}/C_a

**Assumption** — restore fouls and offensive boards must hold

**Benchmark** — defensive rating

**Falsifier** — A smaller allowed value means better defense. Prevention values have the opposite sign. Never subtract a defense coefficient twice.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M126 · Penalty cost

How does penalty cost vary within defensive control?

All nonadministrative opponent free throw makes.

**Formula** — 100F_a/C_a

**Unit** — points per 100

**Denominator** — All nonadministrative opponent free throw makes. | 100F_a/C_a

**Assumption** — restore fouls and offensive boards must hold

**Benchmark** — defensive rating

**Falsifier** — A smaller allowed value means better defense. Prevention values have the opposite sign. Never subtract a defense coefficient twice.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M127 · Completed stops

How does completed stops vary within defensive control?

A missed shot followed by an offensive rebound is not a stop.

**Formula** — C_{a,0}/C_a

**Unit** — share

**Denominator** — A missed shot followed by an offensive rebound is not a stop. | C_{a,0}/C_a

**Assumption** — restore fouls and offensive boards must hold

**Benchmark** — defensive rating

**Falsifier** — A smaller allowed value means better defense. Prevention values have the opposite sign. Never subtract a defense coefficient twice.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M128 · Lineup defensive floor

How does lineup defensive floor vary within defensive control?

Exposure-weighted upper quantile of projected allowed rating over units.

**Formula** — Q_{.90}(D_l)

**Unit** — allowed per 100

**Denominator** — Exposure-weighted upper quantile of projected allowed rating over units. | Q_{.90}(D_l)

**Assumption** — restore fouls and offensive boards must hold

**Benchmark** — defensive rating

**Falsifier** — A smaller allowed value means better defense. Prevention values have the opposite sign. Never subtract a defense coefficient twice.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## C01 · Shot diet displacement

Does a team depart from its normal diet?

Common active support, prior offense and fixed prices where applicable

**Formula** — JS(pD,p0) over shooter and zone

**Unit** — nats

**Denominator** — opponent attempts

**Assumption** — Common active support, prior offense and fixed prices where applicable

**Benchmark** — offense prior

**Falsifier** — Split identical offenses into placebo defenses and estimate finite-sample bias.

**Blocker** — calibrate sparse conditional distributions

**Next test** — First verify calibrate sparse conditional distributions, then clustered identical-law placebo

## C02 · Shooter selection control

Who ends up shooting?

Common active support, prior offense and fixed prices where applicable

**Formula** — 100 sum over i of (p0i−pDi) μ0i

**Unit** — points saved/100 FGA

**Denominator** — opponent attempts

**Assumption** — Common active support, prior offense and fixed prices where applicable

**Benchmark** — prior usage

**Falsifier** — Fix shooter prior across defensive arms. Restrict to available players.

**Blocker** — freeze shooter prices on active support

**Next test** — First verify freeze shooter prices on active support, then clustered identical-law placebo

## C03 · Within-shooter relocation

Where did those attempts move?

Common active support, prior offense and fixed prices where applicable

**Formula** — 100 sum over i,z of pDi (p0z_given_i−pDz_given_i) μiz

**Unit** — points saved/100 FGA

**Denominator** — opponent attempts

**Assumption** — Common active support, prior offense and fixed prices where applicable

**Benchmark** — prior zones by shooter

**Falsifier** — C02 plus C03 equals C04. Reverse standardization order for sensitivity.

**Blocker** — hold shooter mix fixed and resolve zone uncertainty

**Next test** — First verify hold shooter mix fixed and resolve zone uncertainty, then clustered identical-law placebo

## C04 · Shot redistribution value

Does forcing a different shot mix help?

Common active support, prior offense and fixed prices where applicable

**Formula** — 100 sum over i,z of (p0iz−pDiz) μiz

**Unit** — points saved/100 FGA

**Denominator** — opponent attempts

**Assumption** — Common active support, prior offense and fixed prices where applicable

**Benchmark** — offense-only shot quality

**Falsifier** — Hold shot values fixed. Compare with actual makes and shuffled shooters.

**Blocker** — enforce decomposition and blind prices

**Next test** — First verify enforce decomposition and blind prices, then clustered identical-law placebo

## C05 · Rim frequency suppression

Does the offense reach close range less?

Common active support, prior offense and fixed prices where applicable

**Formula** — 100 difference in expected close attempts under reference minus observed defense

**Unit** — attempts saved/100

**Denominator** — defensive possessions

**Assumption** — Common active support, prior offense and fixed prices where applicable

**Benchmark** — opponent rim share

**Falsifier** — Count multiple attempts. Compare first shot only and include foul rate.

**Blocker** — measure repeat shots and threshold sensitivity

**Next test** — First verify measure repeat shots and threshold sensitivity, then clustered identical-law placebo

## C06 · Perimeter concession cost

What did that rim protection expose?

Common active support, prior offense and fixed prices where applicable

**Formula** — 100 difference in expected points from threes under defense minus reference

**Unit** — points allowed/100

**Denominator** — defensive possessions

**Assumption** — Common active support, prior offense and fixed prices where applicable

**Benchmark** — opponent three rate

**Falsifier** — Keep same possession denominator as C05. Isolate corner and arc.

**Blocker** — assign second chances and split arc vs corner

**Next test** — First verify assign second chances and split arc vs corner, then clustered identical-law placebo

## C07 · Identity disruption

Does the first terminal route change?

Common active support, prior offense and fixed prices where applicable

**Formula** — JS of first resolution laws including turnovers, trips, shot zones and expirations

**Unit** — nats

**Denominator** — defensive possessions

**Assumption** — Common active support, prior offense and fixed prices where applicable

**Benchmark** — prior first-event mix

**Falsifier** — Mass equals 1 even when no field goal occurs.

**Blocker** — order tied shots and free throws, retain unresolved category

**Next test** — First verify order tied shots and free throws, retain unresolved category, then clustered identical-law placebo

## C08 · Strategic concession value

Is helping better than staying home?

Include fouls, rebounds and open threes. Stress unobserved assignments.

**Formula** — Qdef(help) − Qdef(stay), averaged

**Unit** — points saved/trigger

**Denominator** — help triggers with both feasible

**Assumption** — split identical opponents and shuffle defenses must hold

**Benchmark** — offense-only prior

**Falsifier** — Include fouls, rebounds and open threes. Stress unobserved assignments.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws, then known-optimum toy and abstention

## C09 · Recovery efficiency

Can a helper close the opening?

Early shot before restoration is failure. Censor obscured frames.

**Formula** — fraction with assignments restored by 2 s before a high-value attempt

**Unit** — fraction

**Denominator** — help departures

**Assumption** — split identical opponents and shuffle defenses must hold

**Benchmark** — offense-only prior

**Falsifier** — Early shot before restoration is failure. Censor obscured frames.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## C10 · Extra attention

Which threats attract a second defender?

Separate shading from commitment and zone overlap.

**Formula** — duration with ≥2 committed defenders / total visible threat duration

**Unit** — fraction

**Denominator** — visible threat seconds

**Assumption** — split identical opponents and shuffle defenses must hold

**Benchmark** — offense-only prior

**Falsifier** — Separate shading from commitment and zone overlap.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## C11 · Possession denial value

Does defense suppress total production?

Common active support, prior offense and fixed prices where applicable

**Formula** — 100 times reference minus observed adjusted live scoring mean

**Unit** — points saved/100

**Denominator** — defensive possessions

**Assumption** — Common active support, prior offense and fixed prices where applicable

**Benchmark** — defensive rating

**Falsifier** — Reconcile with defensive rating after administrative points. Never add C04.

**Blocker** — isolate bonus and administrative scoring

**Next test** — First verify isolate bonus and administrative scoring, then clustered identical-law placebo

## C12 · Help discipline

Does a defender avoid unnecessary commitments?

Include correct stay-home decisions and alternate plausible schemes.

**Formula** — mean probability chosen response belongs to reviewer acceptable set

**Unit** — fraction

**Denominator** — blindly rated help opportunities

**Assumption** — split identical opponents and shuffle defenses must hold

**Benchmark** — offense-only prior

**Falsifier** — Include correct stay-home decisions and alternate plausible schemes.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement
