# Facilitation

[All families](catalog.md) · [Evidence guide](README.md)

Design records only. A metric's presence here does not establish validation or implementation.

## M154 · Rim pressure lift

How does rim pressure lift vary within ordered recipient?

Decompose into assisted chances and drives where possible.

**Formula** — 100\Delta(R_j/C)

**Unit** — attempts per 100

**Denominator** — Decompose into assisted chances and drives where possible. | 100\Delta(R_j/C)

**Assumption** — reverse the directed pair and hold role fixed must hold

**Benchmark** — recipient raw on/off

**Falsifier** — Test reverse edges independently. Positive influence on the recipient may come at another teammate's expense.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M155 · Shot quality lift

How does shot quality lift vary within ordered recipient?

Probability-weighted value of shots selected by j.

**Formula** — \Delta E[v p\mid j]

**Unit** — points per attempt

**Denominator** — Probability-weighted value of shots selected by j. | \Delta E[v p\mid j]

**Assumption** — reverse the directed pair and hold role fixed must hold

**Benchmark** — recipient raw on/off

**Falsifier** — Test reverse edges independently. Positive influence on the recipient may come at another teammate's expense.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M156 · Scoring lift

How does scoring lift vary within ordered recipient?

Reconcile all individual points to the team ledger.

**Formula** — 100\Delta(P_j/C)

**Unit** — points per 100

**Denominator** — Reconcile all individual points to the team ledger. | 100\Delta(P_j/C)

**Assumption** — reverse the directed pair and hold role fixed must hold

**Benchmark** — recipient raw on/off

**Falsifier** — Test reverse edges independently. Positive influence on the recipient may come at another teammate's expense.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M158 · Workload relief

How does workload relief vary within ordered recipient?

Time freed for an off-ball role. Does not imply benefit alone.

**Formula** — -\Delta E[t_{\mathrm{ball},j}/C]

**Unit** — seconds per possession

**Denominator** — Time freed for an off-ball role. Does not imply benefit alone. | -\Delta E[t_{\mathrm{ball},j}/C]

**Assumption** — reverse the directed pair and hold role fixed must hold

**Benchmark** — recipient raw on/off

**Falsifier** — Test reverse edges independently. Positive influence on the recipient may come at another teammate's expense.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M159 · Edge asymmetry

How does edge asymmetry vary within ordered recipient?

Compare like endpoints only. Preserve distinct eligible populations.

**Formula** — I_{i\to j}-I_{j\to i}

**Unit** — common units

**Denominator** — Compare like endpoints only. Preserve distinct eligible populations. | I_{i\to j}-I_{j\to i}

**Assumption** — reverse the directed pair and hold role fixed must hold

**Benchmark** — recipient raw on/off

**Falsifier** — Test reverse edges independently. Positive influence on the recipient may come at another teammate's expense.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M160 · Facilitation breadth

How does facilitation breadth vary within ordered recipient?

Weight by a frozen recipient mix. Report uncertainty in the common model.

**Formula** — \sum_j w_j P(I_{i\to j}>0)

**Unit** — fraction

**Denominator** — Weight by a frozen recipient mix. Report uncertainty in the common model. | \sum_j w_j P(I_{i\to j}>0)

**Assumption** — reverse the directed pair and hold role fixed must hold

**Benchmark** — recipient raw on/off

**Falsifier** — Test reverse edges independently. Positive influence on the recipient may come at another teammate's expense.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M241 · Recipient opportunity change

How does recipient opportunity change vary within incumbent horizon?

Apply to retained incumbents only.

**Formula** — q_1-q_0

**Unit** — attempts

**Denominator** — Apply to retained incumbents only. | q_1-q_0

**Assumption** — conserve opportunities across all teammates must hold

**Benchmark** — unchanged incumbent use

**Falsifier** — Both scoring components must add to total change. Do not add them to the same simulated score again. Evaluate exposure support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## M242 · Recipient efficiency change

How does recipient efficiency change vary within incumbent horizon?

Condition on comparable opportunity definitions.

**Formula** — v_1-v_0

**Unit** — points per attempt

**Denominator** — Condition on comparable opportunity definitions. | v_1-v_0

**Assumption** — conserve opportunities across all teammates must hold

**Benchmark** — unchanged incumbent use

**Falsifier** — Both scoring components must add to total change. Do not add them to the same simulated score again. Evaluate exposure support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## M243 · Volume component

How does volume component vary within incumbent horizon?

Symmetric allocation of interaction.

**Formula** — (q_1-q_0)(v_1+v_0)/2

**Unit** — points

**Denominator** — Symmetric allocation of interaction. | (q_1-q_0)(v_1+v_0)/2

**Assumption** — conserve opportunities across all teammates must hold

**Benchmark** — unchanged incumbent use

**Falsifier** — Both scoring components must add to total change. Do not add them to the same simulated score again. Evaluate exposure support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## M244 · Efficiency component

How does efficiency component vary within incumbent horizon?

Complementary component.

**Formula** — (v_1-v_0)(q_1+q_0)/2

**Unit** — points

**Denominator** — Complementary component. | (v_1-v_0)(q_1+q_0)/2

**Assumption** — conserve opportunities across all teammates must hold

**Benchmark** — unchanged incumbent use

**Falsifier** — Both scoring components must add to total change. Do not add them to the same simulated score again. Evaluate exposure support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## M245 · Recipient total

How does recipient total vary within incumbent horizon?

Difference of aggregate expected contributions.

**Formula** — q_1v_1-q_0v_0

**Unit** — points

**Denominator** — Difference of aggregate expected contributions. | q_1v_1-q_0v_0

**Assumption** — conserve opportunities across all teammates must hold

**Benchmark** — unchanged incumbent use

**Falsifier** — Both scoring components must add to total change. Do not add them to the same simulated score again. Evaluate exposure support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## M246 · Incumbent gain breadth

How does incumbent gain breadth vary within incumbent horizon?

Equal weight over preidentified incumbents.

**Formula** — \sum_j1[\Delta_j>0]/J

**Unit** — fraction

**Denominator** — Equal weight over preidentified incumbents. | \sum_j1[\Delta_j>0]/J

**Assumption** — conserve opportunities across all teammates must hold

**Benchmark** — unchanged incumbent use

**Falsifier** — Both scoring components must add to total change. Do not add them to the same simulated score again. Evaluate exposure support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## M247 · Net opportunity balance

How does net opportunity balance vary within incumbent horizon?

Include all departures and newcomers relative to total Q.

**Formula** — \Delta Q-\sum_j\Delta q_j

**Unit** — attempts

**Denominator** — Include all departures and newcomers relative to total Q. | \Delta Q-\sum_j\Delta q_j

**Assumption** — conserve opportunities across all teammates must hold

**Benchmark** — unchanged incumbent use

**Falsifier** — Both scoring components must add to total change. Do not add them to the same simulated score again. Evaluate exposure support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## M248 · Partner overlap

How does partner overlap vary within incumbent horizon?

Forecast shared minutes over incumbent minutes. Undefined when denominator vanishes.

**Formula** — E[m_{\mathrm{ij}}]/E[m_j]

**Unit** — fraction

**Denominator** — Forecast shared minutes over incumbent minutes. Undefined when denominator vanishes. | E[m_{\mathrm{ij}}]/E[m_j]

**Assumption** — conserve opportunities across all teammates must hold

**Benchmark** — unchanged incumbent use

**Falsifier** — Both scoring components must add to total change. Do not add them to the same simulated score again. Evaluate exposure support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## B01 · Teammate scoring lift

Does j score more alongside i?

Comparable substitutes, both arms, pre-exposure role and common context

**Formula** — Δij of j live points ×100

**Unit** — points/100

**Denominator** — j offensive possessions

**Assumption** — Comparable substitutes, both arms, pre-exposure role and common context

**Benchmark** — additive RAPM

**Falsifier** — Compare against raw paired on-off and prior teammate quality.

**Blocker** — map administrative FT and unassigned scores to recipients or abstain

**Next test** — First verify map administrative FT and unassigned scores to recipients or abstain, then reverse direction and remove singleton donors

## B02 · Teammate shot access

Does j get more shots?

Comparable substitutes, both arms, pre-exposure role and common context

**Formula** — Δij of j FGA ×100

**Unit** — attempts/100

**Denominator** — j offensive possessions

**Assumption** — Comparable substitutes, both arms, pre-exposure role and common context

**Benchmark** — usage and role

**Falsifier** — Check attempts against box totals and relief minutes.

**Blocker** — verify attempt exposure including misses

**Next test** — First verify attempt exposure including misses, then reverse direction and remove singleton donors

## B03 · Teammate shot quality

Does j receive better attempts?

Comparable substitutes, both arms, pre-exposure role and common context

**Formula** — Δij of prior expected shot points

**Unit** — points/FGA

**Denominator** — j attempts

**Assumption** — Comparable substitutes, both arms, pre-exposure role and common context

**Benchmark** — role shot value

**Falsifier** — Exclude shooter skill then restore it. Test survivor bias against B02.

**Blocker** — fit past prices and require actual attempts in both arms

**Next test** — First verify fit past prices and require actual attempts in both arms, then reverse direction and remove singleton donors

## B04 · Teammate rim access

Does j reach the basket?

Comparable substitutes, both arms, pre-exposure role and common context

**Formula** — Δij of j close attempts ×100

**Unit** — attempts/100

**Denominator** — j offensive possessions

**Assumption** — Comparable substitutes, both arms, pre-exposure role and common context

**Benchmark** — close share

**Falsifier** — Vary close radius and include foul trips as separate outcome.

**Blocker** — verify four-foot radius and foul sensitivity

**Next test** — First verify four-foot radius and foul sensitivity, then reverse direction and remove singleton donors

## B05 · Ball security relief

Does j lose fewer possessions?

Comparable substitutes, both arms, pre-exposure role and common context

**Formula** — −100 Δij of j turnovers

**Unit** — losses saved/100

**Denominator** — j offensive possessions

**Assumption** — Comparable substitutes, both arms, pre-exposure role and common context

**Benchmark** — individual TOV per 100

**Falsifier** — Report terminal usage alongside. Lower workload alone can lower turnovers.

**Blocker** — separate team and player losses and audit usage

**Next test** — First verify separate team and player losses and audit usage, then reverse direction and remove singleton donors

## B06 · Creation burden relief

Can j stop taking difficult attempts?

Comparable substitutes, both arms, pre-exposure role and common context

**Formula** — −100 Δij of j attempts below prior role quality quartile

**Unit** — hard attempts saved/100

**Denominator** — j offensive possessions

**Assumption** — Comparable substitutes, both arms, pre-exposure role and common context

**Benchmark** — role difficulty

**Falsifier** — Hold quartile fixed. Check lost volume and points.

**Blocker** — lock earlier role quartile and count lost volume

**Next test** — First verify lock earlier role quartile and count lost volume, then reverse direction and remove singleton donors

## B07 · Dependence share

How much of j’s output accompanies i?

Comparable substitutes, both arms, pre-exposure role and common context

**Formula** — B01 / adjusted scoring rate with i

**Unit** — ratio

**Denominator** — j offensive possessions

**Assumption** — Comparable substitutes, both arms, pre-exposure role and common context

**Benchmark** — raw paired on-off

**Falsifier** — Suppress when with-rate ≤1 per 100. Publish numerator.

**Blocker** — with-rate above 1 per 100 and interval on denominator

**Next test** — First verify with-rate above 1 per 100 and interval on denominator, then reverse direction and remove singleton donors

## B08 · Asymmetry

Which teammate benefits more?

Comparable substitutes, both arms, pre-exposure role and common context

**Formula** — B01(i→j) − B01(j→i)

**Unit** — points/100

**Denominator** — pairs supported in both directions

**Assumption** — Comparable substitutes, both arms, pre-exposure role and common context

**Benchmark** — symmetric pair model

**Falsifier** — Swap players and recover exact negative. Require common game context.

**Blocker** — intersect both directions in common contexts

**Next test** — First verify intersect both directions in common contexts, then reverse direction and remove singleton donors

## B09 · Facilitation breadth

How many partners benefit reliably?

Comparable substitutes, both arms, pre-exposure role and common context

**Formula** — mean posterior probability B01 > 1 across partners

**Unit** — fraction

**Denominator** — eligible partners of i

**Assumption** — Comparable substitutes, both arms, pre-exposure role and common context

**Benchmark** — unpooled positive partner share

**Falsifier** — Require ≥3 partners. Show exposure-weighted sensitivity and shrinkage.

**Blocker** — three partners minimum and posterior calibration

**Next test** — First verify three partners minimum and posterior calibration, then reverse direction and remove singleton donors

## B10 · Defensive protection

Does i rescue j after containment fails?

Compare severity before help and unconditional failure frequency.

**Formula** — negative Δij of opponent remaining points

**Unit** — points/breakdown saved

**Denominator** — annotated j breakdowns

**Assumption** — compare reversed roles and identical substitutes must hold

**Benchmark** — simple paired contrast

**Falsifier** — Compare severity before help and unconditional failure frequency.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## B11 · Independent creation resilience

Can j operate if i draws no help?

Compare similar assignments and exclude unobserved help states.

**Formula** — standardized j-led team return under single coverage of i minus extra attention

**Unit** — points/start

**Denominator** — initiations by j with i on court

**Assumption** — compare reversed roles and identical substitutes must hold

**Benchmark** — simple paired contrast

**Falsifier** — Compare similar assignments and exclude unobserved help states.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## B12 · Gravity neutralization

Can a defense suppress a star’s external benefits?

Comparable substitutes, both arms, pre-exposure role and common context

**Formula** — mean reference B01 minus defense-specific B01 for the same partners

**Unit** — points/100 per partner

**Denominator** — common supported teammates and possessions

**Assumption** — Comparable substitutes, both arms, pre-exposure role and common context

**Benchmark** — pooled partner lift

**Falsifier** — Partial pool by opponent. Verify attention separately before invoking gravity.

**Blocker** — two arms per defense and leave-defense-out partner support

**Next test** — First verify two arms per defense and leave-defense-out partner support, then reverse direction and remove singleton donors

## X09 · Star isolation offset

Are fewer teammate chances worth more star production?

Hold star minutes and roster fixed. Test components separately.

**Formula** — 100 times sum of star and rest expected-point contrasts per control

**Unit** — points/100

**Denominator** — matched possessions with star on court

**Assumption** — compare reversed roles and identical substitutes must hold

**Benchmark** — simple paired contrast

**Falsifier** — Hold star minutes and roster fixed. Test components separately.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors
