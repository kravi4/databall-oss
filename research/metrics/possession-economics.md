# Possession economics

[All families](catalog.md) · [Evidence guide](README.md)

Design records only. A metric's presence here does not establish validation or implementation.

## M001 · Offensive rating

How does offensive rating vary within team game?

Live offensive points over offensive possessions. Keep administrative points separate.

**Formula** — 100 P_f/C_f

**Unit** — points per 100

**Denominator** — Live offensive points over offensive possessions. Keep administrative points separate. | 100 P_f/C_f

**Assumption** — swap sides and remove technicals must hold

**Benchmark** — unadjusted box pace

**Falsifier** — The opponent view reverses the net sign. For stints shorter than a possession keep minutes and suppress rates.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M002 · Defensive rating

How does defensive rating vary within team game?

Opposing live points over their possessions. Lower is better.

**Formula** — 100 P_a/C_a

**Unit** — allowed per 100

**Denominator** — Opposing live points over their possessions. Lower is better. | 100 P_a/C_a

**Assumption** — swap sides and remove technicals must hold

**Benchmark** — unadjusted box pace

**Falsifier** — The opponent view reverses the net sign. For stints shorter than a possession keep minutes and suppress rates.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M003 · Net rating

How does net rating vary within team game?

Subtract allowed from scored rating after independent pooling.

**Formula** — O-D

**Unit** — points per 100

**Denominator** — Subtract allowed from scored rating after independent pooling. | O-D

**Assumption** — swap sides and remove technicals must hold

**Benchmark** — unadjusted box pace

**Falsifier** — The opponent view reverses the net sign. For stints shorter than a possession keep minutes and suppress rates.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M004 · Pace

How does pace vary within team game?

Use elapsed team minutes m including overtime. A mirrored row is redundant.

**Formula** — 48(C_f+C_a)/(2m)

**Unit** — possessions per 48

**Denominator** — Use elapsed team minutes m including overtime. A mirrored row is redundant. | 48(C_f+C_a)/(2m)

**Assumption** — swap sides and remove technicals must hold

**Benchmark** — unadjusted box pace

**Falsifier** — The opponent view reverses the net sign. For stints shorter than a possession keep minutes and suppress rates.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M005 · Points per play

How does points per play vary within team game?

J counts terminal play opportunities including offensive rebound continuations as new plays.

**Formula** — P_f/J

**Unit** — points per play

**Denominator** — J counts terminal play opportunities including offensive rebound continuations as new plays. | P_f/J

**Assumption** — swap sides and remove technicals must hold

**Benchmark** — unadjusted box pace

**Falsifier** — The opponent view reverses the net sign. For stints shorter than a possession keep minutes and suppress rates.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M006 · Duration

How does duration vary within team game?

Sum possession live seconds L. Isolate clock anomalies and deliberate holds.

**Formula** — L/C_f

**Unit** — seconds

**Denominator** — Sum possession live seconds L. Isolate clock anomalies and deliberate holds. | L/C_f

**Assumption** — swap sides and remove technicals must hold

**Benchmark** — unadjusted box pace

**Falsifier** — The opponent view reverses the net sign. For stints shorter than a possession keep minutes and suppress rates.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M007 · Empty trips

How does empty trips vary within team game?

Count possessions with zero live points including turnovers and empty holds.

**Formula** — C_0/C_f

**Unit** — share

**Denominator** — Count possessions with zero live points including turnovers and empty holds. | C_0/C_f

**Assumption** — swap sides and remove technicals must hold

**Benchmark** — unadjusted box pace

**Falsifier** — The opponent view reverses the net sign. For stints shorter than a possession keep minutes and suppress rates.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M008 · High-yield trips

How does high-yield trips vary within team game?

Count three or more points once per possession even after multiple rebounds.

**Formula** — C_{\ge3}/C_f

**Unit** — share

**Denominator** — Count three or more points once per possession even after multiple rebounds. | C_{\ge3}/C_f

**Assumption** — swap sides and remove technicals must hold

**Benchmark** — unadjusted box pace

**Falsifier** — The opponent view reverses the net sign. For stints shorter than a possession keep minutes and suppress rates.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M073 · Offensive rebound rate

How does offensive rebound rate vary within rebound chance?

Use matching live rebound opportunities for both teams.

**Formula** — ORB/(ORB+DRB_{\mathrm{opp}})

**Unit** — share

**Denominator** — Use matching live rebound opportunities for both teams. | ORB/(ORB+DRB_{\mathrm{opp}})

**Assumption** — drop non-live and team rebounds must hold

**Benchmark** — box rebound rate

**Falsifier** — For every available miss, check offensive and defensive control are mutually exclusive. Record dead-ball team rebounds separately.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M074 · Defensive rebound rate

How does defensive rebound rate vary within rebound chance?

Complement of the opponent's offensive rebound rate on the same chances.

**Formula** — DRB/(DRB+ORB_{\mathrm{opp}})

**Unit** — share

**Denominator** — Complement of the opponent's offensive rebound rate on the same chances. | DRB/(DRB+ORB_{\mathrm{opp}})

**Assumption** — drop non-live and team rebounds must hold

**Benchmark** — box rebound rate

**Falsifier** — For every available miss, check offensive and defensive control are mutually exclusive. Record dead-ball team rebounds separately.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M075 · Individual offensive share

How does individual offensive share vary within rebound chance?

Eligible team offensive rebound chances during the player's exposure.

**Formula** — ORB_i/R_{\mathrm{off},\mathrm{on}}

**Unit** — share

**Denominator** — Eligible team offensive rebound chances during the player's exposure. | ORB_i/R_{\mathrm{off},\mathrm{on}}

**Assumption** — drop non-live and team rebounds must hold

**Benchmark** — box rebound rate

**Falsifier** — For every available miss, check offensive and defensive control are mutually exclusive. Record dead-ball team rebounds separately.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M076 · Individual defensive share

How does individual defensive share vary within rebound chance?

Credit credited recoveries only, without inferring a box-out.

**Formula** — DRB_i/R_{\mathrm{def},\mathrm{on}}

**Unit** — share

**Denominator** — Credit credited recoveries only, without inferring a box-out. | DRB_i/R_{\mathrm{def},\mathrm{on}}

**Assumption** — drop non-live and team rebounds must hold

**Benchmark** — box rebound rate

**Falsifier** — For every available miss, check offensive and defensive control are mutually exclusive. Record dead-ball team rebounds separately.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M077 · Second-chance scoring

How does second-chance scoring vary within rebound chance?

Count points after the first offensive board once per episode.

**Formula** — 100P_{afterORB}/C

**Unit** — points per 100

**Denominator** — Count points after the first offensive board once per episode. | 100P_{afterORB}/C

**Assumption** — drop non-live and team rebounds must hold

**Benchmark** — box rebound rate

**Falsifier** — For every available miss, check offensive and defensive control are mutually exclusive. Record dead-ball team rebounds separately.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M078 · Putback efficiency

How does putback efficiency vary within rebound chance?

Require a tagged putback or specify a two-second same-rebounder proxy.

**Formula** — P_{\mathrm{putback}}/J_{\mathrm{putback}}

**Unit** — points per action

**Denominator** — Require a tagged putback or specify a two-second same-rebounder proxy. | P_{\mathrm{putback}}/J_{\mathrm{putback}}

**Assumption** — drop non-live and team rebounds must hold

**Benchmark** — box rebound rate

**Falsifier** — For every available miss, check offensive and defensive control are mutually exclusive. Record dead-ball team rebounds separately.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M079 · Contested recovery

How does contested recovery vary within rebound chance?

Requires contest opportunity data including losses.

**Formula** — R_{\mathrm{won},\mathrm{contest}}/R_{\mathrm{chance},\mathrm{contest}}

**Unit** — share

**Denominator** — Requires contest opportunity data including losses. | R_{\mathrm{won},\mathrm{contest}}/R_{\mathrm{chance},\mathrm{contest}}

**Assumption** — drop non-live and team rebounds must hold

**Benchmark** — box rebound rate

**Falsifier** — For every available miss, check offensive and defensive control are mutually exclusive. Record dead-ball team rebounds separately.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M080 · Box-out conversion

How does box-out conversion vary within rebound chance?

Use unique tagged box-out occasions with associated team recovery.

**Formula** — R_{\mathrm{team},\mathrm{box}}/J_{\mathrm{box}}

**Unit** — share

**Denominator** — Use unique tagged box-out occasions with associated team recovery. | R_{\mathrm{team},\mathrm{box}}/J_{\mathrm{box}}

**Assumption** — drop non-live and team rebounds must hold

**Benchmark** — box rebound rate

**Falsifier** — For every available miss, check offensive and defensive control are mutually exclusive. Record dead-ball team rebounds separately.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## X01 · Attempt margin per game

Who actually takes more shots?

Swap sides. Extra possessions and free throws break a naive rebound identity.

**Formula** — (sum FGA for - sum FGA against)/games

**Unit** — attempts/game

**Denominator** — paired team games

**Assumption** — swap sides and remove technicals must hold

**Benchmark** — unadjusted box pace

**Falsifier** — Swap sides. Extra possessions and free throws break a naive rebound identity.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## X02 · Repeat attempt yield

How many extra attempts follow the first?

Include possessions without shots. Keep every putback on the original control.

**Formula** — 100 sum max(FGA per control - 1,0)/controls

**Unit** — attempts/100

**Denominator** — live offensive controls

**Assumption** — swap sides and remove technicals must hold

**Benchmark** — unadjusted box pace

**Falsifier** — Include possessions without shots. Keep every putback on the original control.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## X03 · Empty-attempt burden

How often is no field attempt recorded?

Separate productive foul trips from turnovers. Zero shots can still score.

**Formula** — 100 count(FGA=0)/controls

**Unit** — controls/100

**Denominator** — live controls

**Assumption** — swap sides and remove technicals must hold

**Benchmark** — unadjusted box pace

**Falsifier** — Separate productive foul trips from turnovers. Zero shots can still score.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals
