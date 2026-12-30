# Advantage

[All families](catalog.md) · [Evidence guide](README.md)

Design records only. A metric's presence here does not establish validation or implementation.

## M041 · Terminal usage

How does terminal usage vary within player control?

Count terminal shots, shooting trips and turnovers linked to the player. Declare team turnovers separately.

**Formula** — J_i/J_{\mathrm{team},\mathrm{on}}

**Unit** — share

**Denominator** — Count terminal shots, shooting trips and turnovers linked to the player. Declare team turnovers separately. | J_i/J_{\mathrm{team},\mathrm{on}}

**Assumption** — reconcile five shares on unique controls must hold

**Benchmark** — box usage

**Falsifier** — Sum primary shooter shares including the no-shot class. A player may finish multiple opportunities on a single possession.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M042 · First-shot share

How does first-shot share vary within player control?

One choice per possession. Include turnover-only outcomes in C.

**Formula** — C_{\mathrm{first}=i}/C

**Unit** — share

**Denominator** — One choice per possession. Include turnover-only outcomes in C. | C_{\mathrm{first}=i}/C

**Assumption** — reconcile five shares on unique controls must hold

**Benchmark** — box usage

**Falsifier** — Sum primary shooter shares including the no-shot class. A player may finish multiple opportunities on a single possession.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M043 · Attempt creation

How does attempt creation vary within player control?

An attempt rate independent of whether the shot was made.

**Formula** — 100 A_i/C

**Unit** — attempts per 100

**Denominator** — An attempt rate independent of whether the shot was made. | 100 A_i/C

**Assumption** — reconcile five shares on unique controls must hold

**Benchmark** — box usage

**Falsifier** — Sum primary shooter shares including the no-shot class. A player may finish multiple opportunities on a single possession.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M044 · Scoring load

How does scoring load vary within player control?

Use points from the same attribution clock as exposure.

**Formula** — 100 P_i/C

**Unit** — points per 100

**Denominator** — Use points from the same attribution clock as exposure. | 100 P_i/C

**Assumption** — reconcile five shares on unique controls must hold

**Benchmark** — box usage

**Falsifier** — Sum primary shooter shares including the no-shot class. A player may finish multiple opportunities on a single possession.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M045 · Unassisted makes

How does unassisted makes vary within player control?

A made-shot proxy. Cannot estimate self-created attempt frequency by itself.

**Formula** — 100 M_{\mathrm{unassisted},i}/C

**Unit** — makes per 100

**Denominator** — A made-shot proxy. Cannot estimate self-created attempt frequency by itself. | 100 M_{\mathrm{unassisted},i}/C

**Assumption** — reconcile five shares on unique controls must hold

**Benchmark** — box usage

**Falsifier** — Sum primary shooter shares including the no-shot class. A player may finish multiple opportunities on a single possession.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M046 · Assisted make share

How does assisted make share vary within player control?

Depends on scorekeeping conventions and teammate conversion.

**Formula** — M_{\mathrm{assisted},i}/M_i

**Unit** — share of makes

**Denominator** — Depends on scorekeeping conventions and teammate conversion. | M_{\mathrm{assisted},i}/M_i

**Assumption** — reconcile five shares on unique controls must hold

**Benchmark** — box usage

**Falsifier** — Sum primary shooter shares including the no-shot class. A player may finish multiple opportunities on a single possession.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M047 · Usage concentration

How does usage concentration vary within player control?

Use five normalized individual opportunity shares excluding unassigned team events.

**Formula** — \sum_{i=1}^5 u_i^2

**Unit** — index

**Denominator** — Use five normalized individual opportunity shares excluding unassigned team events. | \sum_{i=1}^5 u_i^2

**Assumption** — reconcile five shares on unique controls must hold

**Benchmark** — box usage

**Falsifier** — Sum primary shooter shares including the no-shot class. A player may finish multiple opportunities on a single possession.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M048 · Secondary creator gap

How does secondary creator gap vary within player control?

Top two projected creation shares in descending order. Measure replacement fragility.

**Formula** — u_{(1)}-u_{(2)}

**Unit** — share difference

**Denominator** — Top two projected creation shares in descending order. Measure replacement fragility. | u_{(1)}-u_{(2)}

**Assumption** — reconcile five shares on unique controls must hold

**Benchmark** — box usage

**Falsifier** — Sum primary shooter shares including the no-shot class. A player may finish multiple opportunities on a single possession.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M065 · Rim access

How does rim access vary within drive or foul trip?

Use shots inside four feet on located twos.

**Formula** — 100R/C

**Unit** — attempts per 100

**Denominator** — Use shots inside four feet on located twos. | 100R/C

**Assumption** — distinguish shooting and penalty must hold

**Benchmark** — free throws per FGA

**Falsifier** — Check for foul selection. A player can draw more fouls and show lower official rim-attempt frequency.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M066 · Rim conversion

How does rim conversion vary within drive or foul trip?

Separate dunks and layups where annotated.

**Formula** — M_R/R

**Unit** — share

**Denominator** — Separate dunks and layups where annotated. | M_R/R

**Assumption** — distinguish shooting and penalty must hold

**Benchmark** — free throws per FGA

**Falsifier** — Check for foul selection. A player can draw more fouls and show lower official rim-attempt frequency.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M067 · Rim point yield

How does rim point yield vary within drive or foul trip?

F_R counts linked rim-action free throws only.

**Formula** — 100(2M_R+F_R)/C

**Unit** — points per 100

**Denominator** — F_R counts linked rim-action free throws only. | 100(2M_R+F_R)/C

**Assumption** — distinguish shooting and penalty must hold

**Benchmark** — free throws per FGA

**Falsifier** — Check for foul selection. A player can draw more fouls and show lower official rim-attempt frequency.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M068 · Standalone shooting trips

How does standalone shooting trips vary within drive or foul trip?

Trips replacing an uncredited attempt, excluding and-ones.

**Formula** — 100 J_s/C

**Unit** — trips per 100

**Denominator** — Trips replacing an uncredited attempt, excluding and-ones. | 100 J_s/C

**Assumption** — distinguish shooting and penalty must hold

**Benchmark** — free throws per FGA

**Falsifier** — Check for foul selection. A player can draw more fouls and show lower official rim-attempt frequency.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M069 · Bonus continuation

How does bonus continuation vary within drive or foul trip?

Use qualifying made field goals, with parallel rim-only version.

**Formula** — J_{and1}/M

**Unit** — share of makes

**Denominator** — Use qualifying made field goals, with parallel rim-only version. | J_{and1}/M

**Assumption** — distinguish shooting and penalty must hold

**Benchmark** — free throws per FGA

**Falsifier** — Check for foul selection. A player can draw more fouls and show lower official rim-attempt frequency.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M070 · Free throw pressure

How does free throw pressure vary within drive or foul trip?

Separate ordinary attempts from technicals.

**Formula** — B/A

**Unit** — attempt ratio

**Denominator** — Separate ordinary attempts from technicals. | B/A

**Assumption** — distinguish shooting and penalty must hold

**Benchmark** — free throws per FGA

**Falsifier** — Check for foul selection. A player can draw more fouls and show lower official rim-attempt frequency.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M071 · Free throw return

How does free throw return vary within drive or foul trip?

Use same points ledger as net rating.

**Formula** — 100 F/C

**Unit** — points per 100

**Denominator** — Use same points ledger as net rating. | 100 F/C

**Assumption** — distinguish shooting and penalty must hold

**Benchmark** — free throws per FGA

**Falsifier** — Check for foul selection. A player can draw more fouls and show lower official rim-attempt frequency.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M072 · Fouls drawn

How does fouls drawn vary within drive or foul trip?

Include nonscoring fouls in the separate total. Code offensive fouls drawn on defense.

**Formula** — 100 FD/C

**Unit** — fouls per 100

**Denominator** — Include nonscoring fouls in the separate total. Code offensive fouls drawn on defense. | 100 FD/C

**Assumption** — distinguish shooting and penalty must hold

**Benchmark** — free throws per FGA

**Falsifier** — Check for foul selection. A player can draw more fouls and show lower official rim-attempt frequency.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## A01 · Effective creators on assisted makes

Do different teammates set up makes?

Identifiable passers and classified makes, conditional on conversion

**Formula** — exp H(passers by credited assists)

**Unit** — players

**Denominator** — lineup assisted makes

**Assumption** — Identifiable passers and classified makes, conditional on conversion

**Benchmark** — assist share

**Falsifier** — One passer gives 1. Equal five give 5. Unassisted possessions carry no passer.

**Blocker** — disambiguate passer aliases and sparse five-man units

**Next test** — First verify disambiguate passer aliases and sparse five-man units, then reconcile source totals

## A02 · Scoring connectivity

Does a unit finish through recorded passes?

Identifiable passers and classified makes, conditional on conversion

**Formula** — linked assisted makes / all classified makes

**Unit** — fraction

**Denominator** — lineup makes

**Assumption** — Identifiable passers and classified makes, conditional on conversion

**Benchmark** — team box AST per FGM

**Falsifier** — Reconcile team assists. Check whether the signal disappears after standardizing make probability.

**Blocker** — classify missing tags and reconcile box assists

**Next test** — First verify classify missing tags and reconcile box assists, then reconcile source totals

## A03 · Creation before the finish

Does the first pass move the shell before the assist?

Remove the terminal pass from credit. Shuffle chain order within length.

**Formula** — mean sum of δ on passes preceding final pass

**Unit** — points/chain

**Denominator** — chains with ≥2 completed passes

**Assumption** — mask terminal passer and restore misses must hold

**Benchmark** — assist share

**Falsifier** — Remove the terminal pass from credit. Shuffle chain order within length.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## A04 · Non-touch creation

Does a cut free the shooter without a catch?

Blind reviewers compare active cuts with stationary controls. Verify no hidden touches.

**Formula** — 100 mean sum of player credits φ

**Unit** — points/100

**Denominator** — offensive player possessions with no touch

**Assumption** — mask terminal passer and restore misses must hold

**Benchmark** — assist share

**Falsifier** — Blind reviewers compare active cuts with stationary controls. Verify no hidden touches.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws, then known-optimum toy and abstention

## A05 · Decoy value

Does a strong-side threat improve weak-side options?

Match initial help position. Reverse the weak-side label as placebo.

**Formula** — mean change in weak-side option value vs matched neutral movement

**Unit** — points/cue

**Denominator** — annotated decoy candidates including ignored ones

**Assumption** — mask terminal passer and restore misses must hold

**Benchmark** — assist share

**Falsifier** — Match initial help position. Reverse the weak-side label as placebo.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws, then known-optimum toy and abstention

## A06 · Screen chain value

Does screening again beat an isolated screen?

Anchor before first screen. Include early turnovers and never condition on reaching screen two.

**Formula** — standardized possession return under a second screen within 3 s minus single-screen policy

**Unit** — points/start

**Denominator** — first screen opportunities with both policies supported

**Assumption** — mask terminal passer and restore misses must hold

**Benchmark** — assist share

**Falsifier** — Anchor before first screen. Include early turnovers and never condition on reaching screen two.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws, then known-optimum toy and abstention

## A07 · Mismatch production

Can a screen create an exploitable switch?

Compare with blind assignment labels and vary margin from 0 to 0.10.

**Formula** — mean indicator of switch within 2 s and prior matchup gain ≥0.05 points

**Unit** — fraction

**Denominator** — on or off ball screens

**Assumption** — mask terminal passer and restore misses must hold

**Benchmark** — assist share

**Falsifier** — Compare with blind assignment labels and vary margin from 0 to 0.10.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## A08 · Defensive decision load

How many real choices did a sequence force?

Collapse repeated frames of one trigger. Include simple actions requiring no choice.

**Formula** — mean count of distinct defender and trigger pairs requiring ≥2 feasible responses

**Unit** — choices/window

**Denominator** — five second attacking windows

**Assumption** — mask terminal passer and restore misses must hold

**Benchmark** — assist share

**Falsifier** — Collapse repeated frames of one trigger. Include simple actions requiring no choice.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## A09 · Weak-side opening

Does ball-side pressure free a teammate away from the ball?

Count closed windows as zero option value. Compare with no pressure.

**Formula** — mean change in best weak-side catch value from onset to 2 s or end

**Unit** — points/start

**Denominator** — initiations with visible weak side

**Assumption** — mask terminal passer and restore misses must hold

**Benchmark** — assist share

**Falsifier** — Count closed windows as zero option value. Compare with no pressure.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## A10 · Effective advantage creators

How dispersed is positive credit including screeners?

Ignore negative credit only for this concentration statistic. Publish total negative mass.

**Formula** — exp H(normalized positive player credits pooled over plays)

**Unit** — players

**Denominator** — fixed lineup possessions

**Assumption** — mask terminal passer and restore misses must hold

**Benchmark** — assist share

**Falsifier** — Ignore negative credit only for this concentration statistic. Publish total negative mass.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws, then known-optimum toy and abstention

## A11 · Transfer of an advantage

Can a receiver preserve an opening?

Include dropped passes as zero on targeted throws. Vary reference state.

**Formula** — sum min(pre,post positive advantage) / sum pre advantage

**Unit** — fraction

**Denominator** — targeted passes with positive advantage at release

**Assumption** — mask terminal passer and restore misses must hold

**Benchmark** — assist share

**Falsifier** — Include dropped passes as zero on targeted throws. Vary reference state.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## A12 · Assisted chance supply

Can we estimate created chances beyond makes?

Check charted misses and disrupted passes against assist-only estimates.

**Formula** — 100 mean expected immediate shot points within 2 s of receipt, zero if no direct attempt

**Unit** — points/100 passes

**Denominator** — attempted passes including turnovers

**Assumption** — mask terminal passer and restore misses must hold

**Benchmark** — assist share

**Falsifier** — Check charted misses and disrupted passes against assist-only estimates.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## X08 · Unanswered rotation depth

How many distinct helpers move before recovery?

Require unique identities and a declared reset interval.

**Formula** — mean distinct additional responders before reset

**Unit** — defenders

**Denominator** — complete help chains

**Assumption** — mask terminal passer and restore misses must hold

**Benchmark** — assist share

**Falsifier** — Require unique identities and a declared reset interval.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement
