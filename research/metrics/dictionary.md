# Metric dictionary · draft 1

Generated from [definitions.psv](definitions.psv). Read the [units and evidence rules](README.md) and [model definitions](models.md) before use. Tests refer to the [validation protocol](validation.md). All definitions remain untested.

## A · Distributed creation

### A01 · Effective creators on assisted makes

Do different teammates set up makes?

- **Opportunity** — lineup assisted makes.
- **Calculation** — exp H(passers by credited assists).
- **Scale** — players. Direction is context.
- **Evidence** — E · related definition M050 · validation R.
- **Challenge** — One passer gives 1. Equal five give 5. Unassisted possessions carry no passer.

### A02 · Scoring connectivity

Does a unit finish through recorded passes?

- **Opportunity** — lineup makes.
- **Calculation** — linked assisted makes / all classified makes.
- **Scale** — fraction. Direction is context.
- **Evidence** — E · related definition M046 · validation R.
- **Challenge** — Reconcile team assists. Check whether the signal disappears after standardizing make probability.

### A03 · Creation before the finish

Does the first pass move the shell before the assist?

- **Opportunity** — chains with ≥2 completed passes.
- **Calculation** — mean sum of δ on passes preceding final pass.
- **Scale** — points/chain. Direction is higher.
- **Evidence** — O · related definition M054 · validation V.
- **Challenge** — Remove the terminal pass from credit. Shuffle chain order within length.

### A04 · Non-touch creation

Does a cut free the shooter without a catch?

- **Opportunity** — offensive player possessions with no touch.
- **Calculation** — 100 mean sum of player credits φ.
- **Scale** — points/100. Direction is higher.
- **Evidence** — S · related definition M096 · validation V.
- **Challenge** — Blind reviewers compare active cuts with stationary controls. Verify no hidden touches.

### A05 · Decoy value

Does a strong-side threat improve weak-side options?

- **Opportunity** — annotated decoy candidates including ignored ones.
- **Calculation** — mean change in weak-side option value vs matched neutral movement.
- **Scale** — points/cue. Direction is higher.
- **Evidence** — S · related definition M094 · validation V.
- **Challenge** — Match initial help position. Reverse the weak-side label as placebo.

### A06 · Screen chain value

Does screening again beat an isolated screen?

- **Opportunity** — first screen opportunities with both policies supported.
- **Calculation** — standardized possession return under a second screen within 3 s minus single-screen policy.
- **Scale** — points/start. Direction is higher.
- **Evidence** — S · related definition M106 · validation V.
- **Challenge** — Anchor before first screen. Include early turnovers and never condition on reaching screen two.

### A07 · Mismatch production

Can a screen create an exploitable switch?

- **Opportunity** — on or off ball screens.
- **Calculation** — mean indicator of switch within 2 s and prior matchup gain ≥0.05 points.
- **Scale** — fraction. Direction is higher.
- **Evidence** — O · related definition M107 · validation F.
- **Challenge** — Compare with blind assignment labels and vary margin from 0 to 0.10.

### A08 · Defensive decision load

How many real choices did a sequence force?

- **Opportunity** — five second attacking windows.
- **Calculation** — mean count of distinct defender and trigger pairs requiring ≥2 feasible responses.
- **Scale** — choices/window. Direction is context.
- **Evidence** — H · related definition M118 · validation F.
- **Challenge** — Collapse repeated frames of one trigger. Include simple actions requiring no choice.

### A09 · Weak-side opening

Does ball-side pressure free a teammate away from the ball?

- **Opportunity** — initiations with visible weak side.
- **Calculation** — mean change in best weak-side catch value from onset to 2 s or end.
- **Scale** — points/start. Direction is higher.
- **Evidence** — O · related definition M096 · validation V.
- **Challenge** — Count closed windows as zero option value. Compare with no pressure.

### A10 · Effective advantage creators

How dispersed is positive credit including screeners?

- **Opportunity** — fixed lineup possessions.
- **Calculation** — exp H(normalized positive player credits pooled over plays).
- **Scale** — players. Direction is context.
- **Evidence** — S · related definition M047 · validation R.
- **Challenge** — Ignore negative credit only for this concentration statistic. Publish total negative mass.

### A11 · Transfer of an advantage

Can a receiver preserve an opening?

- **Opportunity** — targeted passes with positive advantage at release.
- **Calculation** — sum min(pre,post positive advantage) / sum pre advantage.
- **Scale** — fraction. Direction is higher.
- **Evidence** — O · related definition M051 · validation V.
- **Challenge** — Include dropped passes as zero on targeted throws. Vary reference state.

### A12 · Assisted chance supply

Can we estimate created chances beyond makes?

- **Opportunity** — attempted passes including turnovers.
- **Calculation** — 100 mean expected immediate shot points within 2 s of receipt, zero if no direct attempt.
- **Scale** — points/100 passes. Direction is higher.
- **Evidence** — O · related definition M053 · validation V.
- **Challenge** — Check charted misses and disrupted passes against assist-only estimates.

## B · Directional impact

### B01 · Teammate scoring lift

Does j score more alongside i?

- **Opportunity** — j offensive possessions.
- **Calculation** — Δij of j live points ×100.
- **Scale** — points/100. Direction is higher.
- **Evidence** — L · related definition M156 · validation P.
- **Challenge** — Compare against raw paired on-off and prior teammate quality.

### B02 · Teammate shot access

Does j get more shots?

- **Opportunity** — j offensive possessions.
- **Calculation** — Δij of j FGA ×100.
- **Scale** — attempts/100. Direction is context.
- **Evidence** — L · related definition M153 · validation P.
- **Challenge** — Check attempts against box totals and relief minutes.

### B03 · Teammate shot quality

Does j receive better attempts?

- **Opportunity** — j attempts.
- **Calculation** — Δij of prior expected shot points.
- **Scale** — points/FGA. Direction is higher.
- **Evidence** — L · related definition M155 · validation P.
- **Challenge** — Exclude shooter skill then restore it. Test survivor bias against B02.

### B04 · Teammate rim access

Does j reach the basket?

- **Opportunity** — j offensive possessions.
- **Calculation** — Δij of j close attempts ×100.
- **Scale** — attempts/100. Direction is higher.
- **Evidence** — L · related definition M154 · validation P.
- **Challenge** — Vary close radius and include foul trips as separate outcome.

### B05 · Ball security relief

Does j lose fewer possessions?

- **Opportunity** — j offensive possessions.
- **Calculation** — −100 Δij of j turnovers.
- **Scale** — losses saved/100. Direction is higher.
- **Evidence** — L · related definition M157 · validation P.
- **Challenge** — Report terminal usage alongside. Lower workload alone can lower turnovers.

### B06 · Creation burden relief

Can j stop taking difficult attempts?

- **Opportunity** — j offensive possessions.
- **Calculation** — −100 Δij of j attempts below prior role quality quartile.
- **Scale** — hard attempts saved/100. Direction is context.
- **Evidence** — L · related definition M158 · validation P.
- **Challenge** — Hold quartile fixed. Check lost volume and points.

### B07 · Dependence share

How much of j’s output accompanies i?

- **Opportunity** — j offensive possessions.
- **Calculation** — B01 / adjusted scoring rate with i.
- **Scale** — ratio. Direction is context.
- **Evidence** — L · related definition M156 · validation P.
- **Challenge** — Suppress when with-rate ≤1 per 100. Publish numerator.

### B08 · Asymmetry

Which teammate benefits more?

- **Opportunity** — pairs supported in both directions.
- **Calculation** — B01(i→j) − B01(j→i).
- **Scale** — points/100. Direction is context.
- **Evidence** — L · related definition M159 · validation P.
- **Challenge** — Swap players and recover exact negative. Require common game context.

### B09 · Facilitation breadth

How many partners benefit reliably?

- **Opportunity** — eligible partners of i.
- **Calculation** — mean posterior probability B01 > 1 across partners.
- **Scale** — fraction. Direction is higher.
- **Evidence** — L · related definition M160 · validation P.
- **Challenge** — Require ≥3 partners. Show exposure-weighted sensitivity and shrinkage.

### B10 · Defensive protection

Does i rescue j after containment fails?

- **Opportunity** — annotated j breakdowns.
- **Calculation** — negative Δij of opponent remaining points.
- **Scale** — points/breakdown saved. Direction is higher.
- **Evidence** — O · related definition M119 · validation F.
- **Challenge** — Compare severity before help and unconditional failure frequency.

### B11 · Independent creation resilience

Can j operate if i draws no help?

- **Opportunity** — initiations by j with i on court.
- **Calculation** — standardized j-led team return under single coverage of i minus extra attention.
- **Scale** — points/start. Direction is higher.
- **Evidence** — O · related definition M094 · validation P.
- **Challenge** — Compare similar assignments and exclude unobserved help states.

### B12 · Gravity neutralization

Can a defense suppress a star’s external benefits?

- **Opportunity** — common supported teammates and possessions.
- **Calculation** — mean reference B01 minus defense-specific B01 for the same partners.
- **Scale** — points/100 per partner. Direction is higher for defense.
- **Evidence** — L · related definition M160 · validation P.
- **Challenge** — Partial pool by opponent. Verify attention separately before invoking gravity.

## C · Defensive control

### C01 · Shot diet displacement

Does a team depart from its normal diet?

- **Opportunity** — opponent attempts.
- **Calculation** — JS(pD,p0) over shooter and zone.
- **Scale** — nats. Direction is context.
- **Evidence** — E · related definition M024 · validation D.
- **Challenge** — Split identical offenses into placebo defenses and estimate finite-sample bias.

### C02 · Shooter selection control

Who ends up shooting?

- **Opportunity** — opponent attempts.
- **Calculation** — 100 sum over i of (p0i−pDi) μ0i.
- **Scale** — points saved/100 FGA. Direction is higher.
- **Evidence** — E · related definition M041 · validation D.
- **Challenge** — Fix shooter prior across defensive arms. Restrict to available players.

### C03 · Within-shooter relocation

Where did those attempts move?

- **Opportunity** — opponent attempts.
- **Calculation** — 100 sum over i,z of pDi (p0z_given_i−pDz_given_i) μiz.
- **Scale** — points saved/100 FGA. Direction is higher.
- **Evidence** — E · related definition M017 · validation D.
- **Challenge** — C02 plus C03 equals C04. Reverse standardization order for sensitivity.

### C04 · Shot redistribution value

Does forcing a different shot mix help?

- **Opportunity** — opponent attempts.
- **Calculation** — 100 sum over i,z of (p0iz−pDiz) μiz.
- **Scale** — points saved/100 FGA. Direction is higher.
- **Evidence** — E · related definition M122 · validation D.
- **Challenge** — Hold shot values fixed. Compare with actual makes and shuffled shooters.

### C05 · Rim frequency suppression

Does the offense reach close range less?

- **Opportunity** — defensive possessions.
- **Calculation** — 100 difference in expected close attempts under reference minus observed defense.
- **Scale** — attempts saved/100. Direction is higher.
- **Evidence** — E · related definition M114 · validation D.
- **Challenge** — Count multiple attempts. Compare first shot only and include foul rate.

### C06 · Perimeter concession cost

What did that rim protection expose?

- **Opportunity** — defensive possessions.
- **Calculation** — 100 difference in expected points from threes under defense minus reference.
- **Scale** — points allowed/100. Direction is lower.
- **Evidence** — E · related definition M123 · validation D.
- **Challenge** — Keep same possession denominator as C05. Isolate corner and arc.

### C07 · Identity disruption

Does the first terminal route change?

- **Opportunity** — defensive possessions.
- **Calculation** — JS of first resolution laws including turnovers, trips, shot zones and expirations.
- **Scale** — nats. Direction is context.
- **Evidence** — E · related definition M121 · validation D.
- **Challenge** — Mass equals 1 even when no field goal occurs.

### C08 · Strategic concession value

Is helping better than staying home?

- **Opportunity** — help triggers with both feasible.
- **Calculation** — Qdef(help) − Qdef(stay), averaged.
- **Scale** — points saved/trigger. Direction is higher.
- **Evidence** — S · related definition M118 · validation V.
- **Challenge** — Include fouls, rebounds and open threes. Stress unobserved assignments.

### C09 · Recovery efficiency

Can a helper close the opening?

- **Opportunity** — help departures.
- **Calculation** — fraction with assignments restored by 2 s before a high-value attempt.
- **Scale** — fraction. Direction is higher.
- **Evidence** — O · related definition M112 · validation F.
- **Challenge** — Early shot before restoration is failure. Censor obscured frames.

### C10 · Extra attention

Which threats attract a second defender?

- **Opportunity** — visible threat seconds.
- **Calculation** — duration with ≥2 committed defenders / total visible threat duration.
- **Scale** — fraction. Direction is context.
- **Evidence** — O · related definition M094 · validation F.
- **Challenge** — Separate shading from commitment and zone overlap.

### C11 · Possession denial value

Does defense suppress total production?

- **Opportunity** — defensive possessions.
- **Calculation** — 100 times reference minus observed adjusted live scoring mean.
- **Scale** — points saved/100. Direction is higher.
- **Evidence** — E · related definition M002 · validation D.
- **Challenge** — Reconcile with defensive rating after administrative points. Never add C04.

### C12 · Help discipline

Does a defender avoid unnecessary commitments?

- **Opportunity** — blindly rated help opportunities.
- **Calculation** — mean probability chosen response belongs to reviewer acceptable set.
- **Scale** — fraction. Direction is higher.
- **Evidence** — H · related definition M118 · validation F.
- **Challenge** — Include correct stay-home decisions and alternate plausible schemes.

## D · Risk and decisions

### D01 · Turnover exposure

How often does the team forfeit the ball?

- **Opportunity** — offensive possessions.
- **Calculation** — 100 share ending in loss.
- **Scale** — losses/100. Direction is lower in isolation.
- **Evidence** — E · related definition M057 · validation R.
- **Challenge** — Reconcile offensive fouls and team turnovers without double count.

### D02 · Live loss premium

How costly is a live giveaway?

- **Opportunity** — turnovers with defined next opponent possession.
- **Calculation** — standardized next opponent points after live minus dead loss.
- **Scale** — points/loss. Direction is lower.
- **Evidence** — E · related definition M086 · validation D.
- **Challenge** — Separate end-of-period censoring and ambiguous steals.

### D03 · Connected risk exchange

Do high-assist units offset giveaways?

- **Opportunity** — lineup game windows.
- **Calculation** — difference in net cycle points per 100 between prior top and bottom A02 terciles.
- **Scale** — points/100. Direction is context.
- **Evidence** — L · related definition M064 · validation D.
- **Challenge** — Use prior games only and compare turnover and shot components.

### D04 · Productive risk value

Did aggression pay relative to safety?

- **Opportunity** — choices with a supported safer action.
- **Calculation** — mean Q(chosen) − Q(safe).
- **Scale** — points/choice. Direction is higher.
- **Evidence** — S · related definition M063 · validation V.
- **Challenge** — Safe action chosen by turnover model alone. Compare calibrated transition costs.

### D05 · Conservatism cost

Which safe plays leave value unused?

- **Opportunity** — choices taking safe option.
- **Calculation** — mean positive part of best riskier Q minus safe Q.
- **Scale** — points/choice. Direction is lower.
- **Evidence** — S · related definition M063 · validation V.
- **Challenge** — Use independent value evaluation to reduce maximization bias.

### D06 · Decision regret

How far from the best available play?

- **Opportunity** — decisions with ≥2 supported options.
- **Calculation** — mean max Q minus chosen Q.
- **Scale** — points/choice. Direction is lower.
- **Evidence** — S · related definition M027 · validation V.
- **Challenge** — Estimate oracle noise on equal actions. Show tie-aware intervals.

### D07 · Decision surplus

How does a decision compare with peers?

- **Opportunity** — rated decisions with peer overlap.
- **Calculation** — mean Q(chosen) minus peer-policy weighted Q.
- **Scale** — points/choice. Direction is higher.
- **Evidence** — S · related definition M030 · validation V.
- **Challenge** — Use same role and state. Repeat with standardized execution.

### D08 · Processing latency

How long until a useful response?

- **Opportunity** — visible viable windows.
- **Calculation** — restricted mean time to action through 1.5 s.
- **Scale** — seconds. Direction is context.
- **Evidence** — H · related definition M102 · validation F.
- **Challenge** — Time out expired opportunities without action. Check frame jitter.

### D09 · Window capture

Did a player exploit short openings?

- **Opportunity** — viable windows with verified possession.
- **Calculation** — fraction acted on before closure.
- **Scale** — fraction. Direction is context.
- **Evidence** — H · related definition M097 · validation F.
- **Challenge** — Competing better choices count separately. Do not equate passing with correctness.

### D10 · Execution residual

Did the skill execution beat expectation?

- **Opportunity** — chosen actions.
- **Calculation** — mean realized cycle points minus Q(chosen).
- **Scale** — points/action. Direction is context.
- **Evidence** — O · related definition M028 · validation R.
- **Challenge** — Separate pass accuracy or finishing labels from downstream teammate luck.

### D11 · Risk calibration

Are risky actions overrepresented relative to role?

- **Opportunity** — supported decisions.
- **Calculation** — mean chosen turnover probability minus peer weighted probability.
- **Scale** — probability difference. Direction is context.
- **Evidence** — O · related definition M061 · validation V.
- **Challenge** — Check reliability by predicted risk decile. Never infer subjective confidence.

### D12 · Timing cost

Would a quicker response improve the same action?

- **Opportunity** — same action feasible early and late.
- **Calculation** — mean Q(early policy) minus Q(wait policy) from common onset.
- **Scale** — points/window. Direction is lower.
- **Evidence** — S · related definition M103 · validation V.
- **Challenge** — Include losses while waiting and deliberate delay controls.

## E · Adaptation and intelligence

### E01 · Strategic robustness

Does production survive different opponents?

- **Opportunity** — player possessions by prior opponent style.
- **Calculation** — mean standardized points per 100 minus λ times between-style SD.
- **Scale** — points/100. Direction is higher.
- **Evidence** — L · related definition M128 · validation T.
- **Challenge** — Use equal style weights, λ=1, vary 0 to 2. Correct for sampling noise.

### E02 · Style sensitivity

Which styles expose a player?

- **Opportunity** — supported player and style cells.
- **Calculation** — cell scoring rate minus common-style mean.
- **Scale** — points/100. Direction is context.
- **Evidence** — L · related definition M150 · validation T.
- **Challenge** — Centered deviations sum to zero. Hold out opponents.

### E03 · Repeated encounter response

Does a team improve on rematches?

- **Opportunity** — team-opponent meetings within season.
- **Calculation** — slope in adjusted net points per 100 on log2 encounter index.
- **Scale** — points/100 per doubling. Direction is higher.
- **Evidence** — E · related definition M001 · validation T.
- **Challenge** — Shuffle order within matchup. Control for home and rest.

### E04 · Coverage adaptation

Do reads improve with repeated exposure?

- **Opportunity** — recognized repeated scheme encounters.
- **Calculation** — negative slope of D06 on log2 exposure index.
- **Scale** — points/choice per doubling. Direction is higher.
- **Evidence** — S · related definition M107 · validation T.
- **Challenge** — Separate counter-adjustments, fatigue and changing difficulty.

### E05 · Recognition accuracy

Does the observed response fit the coverage?

- **Opportunity** — blind tactical cues.
- **Calculation** — mean reviewer probability response matches acceptable counter.
- **Scale** — fraction. Direction is higher.
- **Evidence** — H · related definition M106 · validation F.
- **Challenge** — Hide result and next action during alternative generation.

### E06 · Anticipation lead

Does movement start before the trigger?

- **Opportunity** — visible trigger-response pairs.
- **Calculation** — median trigger time minus relevant movement onset.
- **Scale** — seconds. Direction is context.
- **Evidence** — H · related definition M118 · validation F.
- **Challenge** — Report no-response frequency and false starts on non-triggers.

### E07 · Net anticipation value

Does jumping early justify exposure?

- **Opportunity** — decision windows including false alarms.
- **Calculation** — mean Qdef(early policy) − Qdef(wait policy).
- **Scale** — points/window. Direction is higher.
- **Evidence** — S · related definition M110 · validation V.
- **Challenge** — Include backdoor cuts and failed gambles. Shift trigger time as placebo.

### E08 · Error correction

Does a player avoid repeating the same mistake?

- **Opportunity** — next comparable cue after a blind error.
- **Calculation** — reference repeat probability minus observed next error rate.
- **Scale** — probability difference. Direction is higher.
- **Evidence** — H · related definition M105 · validation T.
- **Challenge** — Match initial difficulty and test regression to mean.

### E09 · Role flexibility

Does decision quality persist under role change?

- **Opportunity** — players observed in two annotated roles.
- **Calculation** — new-role D07 minus prior-role D07 standardized to common contexts.
- **Scale** — points/choice. Direction is higher.
- **Evidence** — S · related definition M158 · validation T.
- **Challenge** — Match non-movers. Report selection into new role.

### E10 · Collective coordination

Do all responsibilities get covered?

- **Opportunity** — team defensive triggers.
- **Calculation** — fraction with all required assignments covered within 1 s.
- **Scale** — fraction. Direction is higher.
- **Evidence** — H · related definition M119 · validation F.
- **Challenge** — Blind double coding and permutation of teammate timelines.

### E11 · Strategic reversal

Does a unit change help policy by threat?

- **Opportunity** — comparable triggers under two threat profiles.
- **Calculation** — adjusted help probability vs high facilitation threat minus high direct threat.
- **Scale** — probability difference. Direction is context.
- **Evidence** — O · related definition M118 · validation T.
- **Challenge** — Define profiles from prior data and hold out the focal game.

### E12 · Decision skill profile

Which observable skills repeat across contexts?

- **Opportunity** — independently labeled opportunities by domain.
- **Calculation** — posterior domain scores θ with covariance, no overall grade.
- **Scale** — standard deviations. Direction is higher by domain.
- **Evidence** — H · related definition M201 · validation I.
- **Challenge** — Check invariance by role and provider. Predict new blind items beyond exposure.
