# Decision intelligence

[All families](catalog.md) · [Evidence guide](README.md)

Design records only. A metric's presence here does not establish validation or implementation.

## D01 · Turnover exposure

How often does the team forfeit the ball?

Loss class and control continuity with administrative events separated

**Formula** — 100 share ending in loss

**Unit** — losses/100

**Denominator** — offensive possessions

**Assumption** — Loss class and control continuity with administrative events separated

**Benchmark** — box turnover rate

**Falsifier** — Reconcile offensive fouls and team turnovers without double count.

**Blocker** — validate terminal classifier against offensive fouls and team losses

**Next test** — First verify validate terminal classifier against offensive fouls and team losses, then reconcile source totals

## D02 · Live loss premium

How costly is a live giveaway?

Loss class and control continuity with administrative events separated

**Formula** — standardized next opponent points after live minus dead loss

**Unit** — points/loss

**Denominator** — turnovers with defined next opponent possession

**Assumption** — Loss class and control continuity with administrative events separated

**Benchmark** — all subsequent returns

**Falsifier** — Separate end-of-period censoring and ambiguous steals.

**Blocker** — label live vs dead, remove period boundary censoring

**Next test** — First verify label live vs dead, remove period boundary censoring, then reverse direction and remove singleton donors

## D03 · Connected risk exchange

Do high-assist units offset giveaways?

Loss class and control continuity with administrative events separated

**Formula** — difference in net cycle points per 100 between prior top and bottom A02 terciles

**Unit** — points/100

**Denominator** — lineup game windows

**Assumption** — Loss class and control continuity with administrative events separated

**Benchmark** — unadjusted unit net cycle

**Falsifier** — Use prior games only and compare turnover and shot components.

**Blocker** — freeze prior terciles and allocation across substitutions

**Next test** — First verify freeze prior terciles and allocation across substitutions, then reverse direction and remove singleton donors

## D04 · Productive risk value

Did aggression pay relative to safety?

Safe action chosen by turnover model alone. Compare calibrated transition costs.

**Formula** — mean Q(chosen) − Q(safe)

**Unit** — points/choice

**Denominator** — choices with a supported safer action

**Assumption** — hold action constant and change execution must hold

**Benchmark** — matched role policy

**Falsifier** — Safe action chosen by turnover model alone. Compare calibrated transition costs.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws, then known-optimum toy and abstention

## D05 · Conservatism cost

Which safe plays leave value unused?

Use independent value evaluation to reduce maximization bias.

**Formula** — mean positive part of best riskier Q minus safe Q

**Unit** — points/choice

**Denominator** — choices taking safe option

**Assumption** — hold action constant and change execution must hold

**Benchmark** — matched role policy

**Falsifier** — Use independent value evaluation to reduce maximization bias.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws, then known-optimum toy and abstention

## D06 · Decision regret

How far from the best available play?

Estimate oracle noise on equal actions. Show tie-aware intervals.

**Formula** — mean max Q minus chosen Q

**Unit** — points/choice

**Denominator** — decisions with ≥2 supported options

**Assumption** — hold action constant and change execution must hold

**Benchmark** — matched role policy

**Falsifier** — Estimate oracle noise on equal actions. Show tie-aware intervals.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws, then known-optimum toy and abstention

## D07 · Decision surplus

How does a decision compare with peers?

Use same role and state. Repeat with standardized execution.

**Formula** — mean Q(chosen) minus peer-policy weighted Q

**Unit** — points/choice

**Denominator** — rated decisions with peer overlap

**Assumption** — hold action constant and change execution must hold

**Benchmark** — matched role policy

**Falsifier** — Use same role and state. Repeat with standardized execution.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws, then known-optimum toy and abstention

## D08 · Processing latency

How long until a useful response?

Time out expired opportunities without action. Check frame jitter.

**Formula** — restricted mean time to action through 1.5 s

**Unit** — seconds

**Denominator** — visible viable windows

**Assumption** — hold action constant and change execution must hold

**Benchmark** — matched role policy

**Falsifier** — Time out expired opportunities without action. Check frame jitter.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## D09 · Window capture

Did a player exploit short openings?

Competing better choices count separately. Do not equate passing with correctness.

**Formula** — fraction acted on before closure

**Unit** — fraction

**Denominator** — viable windows with verified possession

**Assumption** — hold action constant and change execution must hold

**Benchmark** — matched role policy

**Falsifier** — Competing better choices count separately. Do not equate passing with correctness.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## D10 · Execution residual

Did the skill execution beat expectation?

Separate pass accuracy or finishing labels from downstream teammate luck.

**Formula** — mean realized cycle points minus Q(chosen)

**Unit** — points/action

**Denominator** — chosen actions

**Assumption** — hold action constant and change execution must hold

**Benchmark** — matched role policy

**Falsifier** — Separate pass accuracy or finishing labels from downstream teammate luck.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## D11 · Risk calibration

Are risky actions overrepresented relative to role?

Check reliability by predicted risk decile. Never infer subjective confidence.

**Formula** — mean chosen turnover probability minus peer weighted probability

**Unit** — probability difference

**Denominator** — supported decisions

**Assumption** — hold action constant and change execution must hold

**Benchmark** — matched role policy

**Falsifier** — Check reliability by predicted risk decile. Never infer subjective confidence.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## D12 · Timing cost

Would a quicker response improve the same action?

Include losses while waiting and deliberate delay controls.

**Formula** — mean Q(early policy) minus Q(wait policy) from common onset

**Unit** — points/window

**Denominator** — same action feasible early and late

**Assumption** — hold action constant and change execution must hold

**Benchmark** — matched role policy

**Falsifier** — Include losses while waiting and deliberate delay controls.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws, then known-optimum toy and abstention
