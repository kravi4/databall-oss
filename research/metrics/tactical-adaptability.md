# Tactical adaptability

[All families](catalog.md) · [Evidence guide](README.md)

Design records only. A metric's presence here does not establish validation or implementation.

## M081 · Transition share

How does transition share vary within linked controls?

Qualified fast episodes, counting no-shot turnovers.

**Formula** — C_t/C

**Unit** — share

**Denominator** — Qualified fast episodes, counting no-shot turnovers. | C_t/C

**Assumption** — vary elapsed cutoff and exclude breaks must hold

**Benchmark** — early-clock share

**Falsifier** — Test boundaries at five and nine seconds. Opponent transition after own turnover is a separate conditional denominator.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M082 · Transition yield

How does transition yield vary within linked controls?

Include all subsequent points in the classified episode.

**Formula** — P_t/C_t

**Unit** — points per possession

**Denominator** — Include all subsequent points in the classified episode. | P_t/C_t

**Assumption** — vary elapsed cutoff and exclude breaks must hold

**Benchmark** — early-clock share

**Falsifier** — Test boundaries at five and nine seconds. Opponent transition after own turnover is a separate conditional denominator.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M083 · Half-court yield

How does half-court yield vary within linked controls?

State definition. The complement proxy can include slow transition.

**Formula** — P_h/C_h

**Unit** — points per possession

**Denominator** — State definition. The complement proxy can include slow transition. | P_h/C_h

**Assumption** — vary elapsed cutoff and exclude breaks must hold

**Benchmark** — early-clock share

**Falsifier** — Test boundaries at five and nine seconds. Opponent transition after own turnover is a separate conditional denominator.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M084 · Early three share

How does early three share vary within linked controls?

First field goal is a three before the time limit.

**Formula** — U_{t,\mathrm{first}}/C_t

**Unit** — share

**Denominator** — First field goal is a three before the time limit. | U_{t,\mathrm{first}}/C_t

**Assumption** — vary elapsed cutoff and exclude breaks must hold

**Benchmark** — early-clock share

**Falsifier** — Test boundaries at five and nine seconds. Opponent transition after own turnover is a separate conditional denominator.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M085 · Transition rim access

How does transition rim access vary within linked controls?

Track second chances separately.

**Formula** — 100R_t/C_t

**Unit** — attempts per 100 transition

**Denominator** — Track second chances separately. | 100R_t/C_t

**Assumption** — vary elapsed cutoff and exclude breaks must hold

**Benchmark** — early-clock share

**Falsifier** — Test boundaries at five and nine seconds. Opponent transition after own turnover is a separate conditional denominator.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M086 · Opponent runout risk

How does opponent runout risk vary within linked controls?

Fast response after a live turnover with verified possession adjacency.

**Formula** — C_{\mathrm{opp},t\mid loss}/T_L

**Unit** — share

**Denominator** — Fast response after a live turnover with verified possession adjacency. | C_{\mathrm{opp},t\mid loss}/T_L

**Assumption** — vary elapsed cutoff and exclude breaks must hold

**Benchmark** — early-clock share

**Falsifier** — Test boundaries at five and nine seconds. Opponent transition after own turnover is a separate conditional denominator.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M087 · Recovery cost

How does recovery cost vary within linked controls?

Unconditional points allowed in classified transition.

**Formula** — 100P_{\mathrm{opp},t}/C_{\mathrm{opp}}

**Unit** — allowed per 100

**Denominator** — Unconditional points allowed in classified transition. | 100P_{\mathrm{opp},t}/C_{\mathrm{opp}}

**Assumption** — vary elapsed cutoff and exclude breaks must hold

**Benchmark** — early-clock share

**Falsifier** — Test boundaries at five and nine seconds. Opponent transition after own turnover is a separate conditional denominator.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M088 · Floor balance

How does floor balance vary within linked controls?

Tracking count of teammates goal-side of the ball at release under a fixed orientation.

**Formula** — E[N_{\mathrm{back}}\mid shot]

**Unit** — players

**Denominator** — Tracking count of teammates goal-side of the ball at release under a fixed orientation. | E[N_{\mathrm{back}}\mid shot]

**Assumption** — vary elapsed cutoff and exclude breaks must hold

**Benchmark** — early-clock share

**Falsifier** — Test boundaries at five and nine seconds. Opponent transition after own turnover is a separate conditional denominator.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## E01 · Strategic robustness

Does production survive different opponents?

Comparable prior style cells or repeated schedules, stable pregame role

**Formula** — mean standardized points per 100 minus λ times between-style SD

**Unit** — points/100

**Denominator** — player possessions by prior opponent style

**Assumption** — Comparable prior style cells or repeated schedules, stable pregame role

**Benchmark** — role scoring rate

**Falsifier** — Use equal style weights, λ=1, vary 0 to 2. Correct for sampling noise.

**Blocker** — three prior styles and noise-corrected dispersion

**Next test** — First verify three prior styles and noise-corrected dispersion, then reverse direction and remove singleton donors

## E02 · Style sensitivity

Which styles expose a player?

Comparable prior style cells or repeated schedules, stable pregame role

**Formula** — cell scoring rate minus common-style mean

**Unit** — points/100

**Denominator** — supported player and style cells

**Assumption** — Comparable prior style cells or repeated schedules, stable pregame role

**Benchmark** — pooled scoring rate

**Falsifier** — Centered deviations sum to zero. Hold out opponents.

**Blocker** — center comparable style cells and test omissions

**Next test** — First verify center comparable style cells and test omissions, then reverse direction and remove singleton donors

## E03 · Repeated encounter response

Does a team improve on rematches?

Comparable prior style cells or repeated schedules, stable pregame role

**Formula** — slope in adjusted net points per 100 on log2 encounter index

**Unit** — points/100 per doubling

**Denominator** — team-opponent meetings within season

**Assumption** — Comparable prior style cells or repeated schedules, stable pregame role

**Benchmark** — rest and home strength

**Falsifier** — Shuffle order within matchup. Control for home and rest.

**Blocker** — ensure comparable rematches and separate series selection

**Next test** — First verify ensure comparable rematches and separate series selection, then reverse direction and remove singleton donors

## E04 · Coverage adaptation

Do reads improve with repeated exposure?

Separate counter-adjustments, fatigue and changing difficulty.

**Formula** — negative slope of D06 on log2 exposure index

**Unit** — points/choice per doubling

**Denominator** — recognized repeated scheme encounters

**Assumption** — reverse cue order and match difficulty must hold

**Benchmark** — stationary response

**Falsifier** — Separate counter-adjustments, fatigue and changing difficulty.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws, then known-optimum toy and abstention

## E05 · Recognition accuracy

Does the observed response fit the coverage?

Hide result and next action during alternative generation.

**Formula** — mean reviewer probability response matches acceptable counter

**Unit** — fraction

**Denominator** — blind tactical cues

**Assumption** — reverse cue order and match difficulty must hold

**Benchmark** — stationary response

**Falsifier** — Hide result and next action during alternative generation.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## E06 · Anticipation lead

Does movement start before the trigger?

Report no-response frequency and false starts on non-triggers.

**Formula** — median trigger time minus relevant movement onset

**Unit** — seconds

**Denominator** — visible trigger-response pairs

**Assumption** — reverse cue order and match difficulty must hold

**Benchmark** — stationary response

**Falsifier** — Report no-response frequency and false starts on non-triggers.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## E07 · Net anticipation value

Does jumping early justify exposure?

Include backdoor cuts and failed gambles. Shift trigger time as placebo.

**Formula** — mean Qdef(early policy) − Qdef(wait policy)

**Unit** — points/window

**Denominator** — decision windows including false alarms

**Assumption** — reverse cue order and match difficulty must hold

**Benchmark** — stationary response

**Falsifier** — Include backdoor cuts and failed gambles. Shift trigger time as placebo.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws, then known-optimum toy and abstention

## E08 · Error correction

Does a player avoid repeating the same mistake?

Match initial difficulty and test regression to mean.

**Formula** — reference repeat probability minus observed next error rate

**Unit** — probability difference

**Denominator** — next comparable cue after a blind error

**Assumption** — reverse cue order and match difficulty must hold

**Benchmark** — stationary response

**Falsifier** — Match initial difficulty and test regression to mean.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## E09 · Role flexibility

Does decision quality persist under role change?

Match non-movers. Report selection into new role.

**Formula** — new-role D07 minus prior-role D07 standardized to common contexts

**Unit** — points/choice

**Denominator** — players observed in two annotated roles

**Assumption** — reverse cue order and match difficulty must hold

**Benchmark** — stationary response

**Falsifier** — Match non-movers. Report selection into new role.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws, then known-optimum toy and abstention

## E10 · Collective coordination

Do all responsibilities get covered?

Blind double coding and permutation of teammate timelines.

**Formula** — fraction with all required assignments covered within 1 s

**Unit** — fraction

**Denominator** — team defensive triggers

**Assumption** — reverse cue order and match difficulty must hold

**Benchmark** — stationary response

**Falsifier** — Blind double coding and permutation of teammate timelines.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## E11 · Strategic reversal

Does a unit change help policy by threat?

Define profiles from prior data and hold out the focal game.

**Formula** — adjusted help probability vs high facilitation threat minus high direct threat

**Unit** — probability difference

**Denominator** — comparable triggers under two threat profiles

**Assumption** — reverse cue order and match difficulty must hold

**Benchmark** — stationary response

**Falsifier** — Define profiles from prior data and hold out the focal game.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## E12 · Decision skill profile

Which observable skills repeat across contexts?

Check invariance by role and provider. Predict new blind items beyond exposure.

**Formula** — posterior domain scores θ with covariance, no overall grade

**Unit** — standard deviations

**Denominator** — independently labeled opportunities by domain

**Assumption** — reverse cue order and match difficulty must hold

**Benchmark** — stationary response

**Falsifier** — Check invariance by role and provider. Predict new blind items beyond exposure.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## X05 · Glass-to-runout trade

What follows a failed crash?

Account for rebound wins as well as exposed runouts.

**Formula** — mean net cycle value under crash minus retreat

**Unit** — points/chance

**Denominator** — aligned rebound chances with both policies

**Assumption** — vary elapsed cutoff and exclude breaks must hold

**Benchmark** — early-clock share

**Falsifier** — Account for rebound wins as well as exposed runouts.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws, then known-optimum toy and abstention

## X11 · Counter adjustment decay

How fast does an opening disappear after repeated use?

Match fatigue and game state. Include abandoned actions.

**Formula** — slope of expected points on repetition number conditional on personnel

**Unit** — points/repetition

**Denominator** — same action against same coverage

**Assumption** — reverse cue order and match difficulty must hold

**Benchmark** — stationary response

**Falsifier** — Match fatigue and game state. Include abandoned actions.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then reverse direction and remove singleton donors
