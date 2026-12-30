# Roster fit

[All families](catalog.md) · [Evidence guide](README.md)

Design records only. A metric's presence here does not establish validation or implementation.

## M169 · Signed deficit

How does signed deficit vary within roster draw?

Positive indicates a shortfall relative to the benchmark.

**Formula** — s_k(\mu_k^*-R_k)

**Unit** — channel units

**Denominator** — Positive indicates a shortfall relative to the benchmark. | s_k(\mu_k^*-R_k)

**Assumption** — force original minutes and isolate reallocation must hold

**Benchmark** — unchanged rotation

**Falsifier** — A decomposition must sum to the complete transaction delta. Check minutes on both sides and the total mass of every role allocation.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M170 · Deficit credibility

How does deficit credibility vary within roster draw?

Tolerance is fixed before comparing candidates.

**Formula** — P(g_k>\epsilon_k)

**Unit** — probability

**Denominator** — Tolerance is fixed before comparing candidates. | P(g_k>\epsilon_k)

**Assumption** — force original minutes and isolate reallocation must hold

**Benchmark** — unchanged rotation

**Falsifier** — A decomposition must sum to the complete transaction delta. Check minutes on both sides and the total mass of every role allocation.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M171 · Feasible skill slope

How does feasible skill slope vary within roster draw?

Use supported substitution bundles. Other changing attributes prevent isolated causal interpretation.

**Formula** — \Delta V/\Delta x_k

**Unit** — rating per skill unit

**Denominator** — Use supported substitution bundles. Other changing attributes prevent isolated causal interpretation. | \Delta V/\Delta x_k

**Assumption** — force original minutes and isolate reallocation must hold

**Benchmark** — unchanged rotation

**Falsifier** — A decomposition must sum to the complete transaction delta. Check minutes on both sides and the total mass of every role allocation.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M172 · Minutes displaced

How does minutes displaced vary within roster draw?

Both policies cover identical time. Equals minutes gained elsewhere.

**Formula** — \sum_i\max(m_i^0-m_i^1,0)

**Unit** — player minutes

**Denominator** — Both policies cover identical time. Equals minutes gained elsewhere. | \sum_i\max(m_i^0-m_i^1,0)

**Assumption** — force original minutes and isolate reallocation must hold

**Benchmark** — unchanged rotation

**Falsifier** — A decomposition must sum to the complete transaction delta. Check minutes on both sides and the total mass of every role allocation.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M173 · Fixed-policy gain

How does fixed-policy gain vary within roster draw?

Fill the incoming role with a named mechanical replacement policy.

**Formula** — V(a_1,\pi_f)-V(a_0,\pi_0)

**Unit** — points per 100

**Denominator** — Fill the incoming role with a named mechanical replacement policy. | V(a_1,\pi_f)-V(a_0,\pi_0)

**Assumption** — force original minutes and isolate reallocation must hold

**Benchmark** — unchanged rotation

**Falsifier** — A decomposition must sum to the complete transaction delta. Check minutes on both sides and the total mass of every role allocation.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M174 · Reallocation gain

How does reallocation gain vary within roster draw?

Value of changing the acquired roster's rotation.

**Formula** — V(a_1,\pi_1)-V(a_1,\pi_f)

**Unit** — points per 100

**Denominator** — Value of changing the acquired roster's rotation. | V(a_1,\pi_1)-V(a_1,\pi_f)

**Assumption** — force original minutes and isolate reallocation must hold

**Benchmark** — unchanged rotation

**Falsifier** — A decomposition must sum to the complete transaction delta. Check minutes on both sides and the total mass of every role allocation.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M175 · Bench resilience

How does bench resilience vary within roster draw?

Use scheduled star-off exposures with projected replacements.

**Formula** — E[N\mid star\ off]

**Unit** — points per 100

**Denominator** — Use scheduled star-off exposures with projected replacements. | E[N\mid star\ off]

**Assumption** — force original minutes and isolate reallocation must hold

**Benchmark** — unchanged rotation

**Falsifier** — A decomposition must sum to the complete transaction delta. Check minutes on both sides and the total mass of every role allocation.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M176 · Closing improvement

How does closing improvement vary within roster draw?

Use a frozen entry-state definition and opponent mixture.

**Formula** — \Delta E[N\mid close]

**Unit** — points per 100

**Denominator** — Use a frozen entry-state definition and opponent mixture. | \Delta E[N\mid close]

**Assumption** — force original minutes and isolate reallocation must hold

**Benchmark** — unchanged rotation

**Falsifier** — A decomposition must sum to the complete transaction delta. Check minutes on both sides and the total mass of every role allocation.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M177 · Expected net gain

How does expected net gain vary within paired draw?

Report with median and the baseline interval.

**Formula** — E[\Delta_h]

**Unit** — points per 100

**Denominator** — Report with median and the baseline interval. | E[\Delta_h]

**Assumption** — use common random numbers and reverse contrasts must hold

**Benchmark** — no-move draws

**Falsifier** — The negative share plus nonnegative share must equal one. Tail probabilities cannot increase as thresholds rise.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M178 · Offensive gain

How does offensive gain vary within paired draw?

Rate contributions must use each policy's own possession totals.

**Formula** — E[O_1-O_0]

**Unit** — points per 100

**Denominator** — Rate contributions must use each policy's own possession totals. | E[O_1-O_0]

**Assumption** — use common random numbers and reverse contrasts must hold

**Benchmark** — no-move draws

**Falsifier** — The negative share plus nonnegative share must equal one. Tail probabilities cannot increase as thresholds rise.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M179 · Prevention gain

How does prevention gain vary within paired draw?

Positive for lower expected points allowed.

**Formula** — E[D_0-D_1]

**Unit** — points per 100

**Denominator** — Positive for lower expected points allowed. | E[D_0-D_1]

**Assumption** — use common random numbers and reverse contrasts must hold

**Benchmark** — no-move draws

**Falsifier** — The negative share plus nonnegative share must equal one. Tail probabilities cannot increase as thresholds rise.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M180 · Loss probability

How does loss probability vary within paired draw?

Strict inequality and a separate exact-zero tie rate.

**Formula** — P(\Delta_h<0)

**Unit** — probability

**Denominator** — Strict inequality and a separate exact-zero tie rate. | P(\Delta_h<0)

**Assumption** — use common random numbers and reverse contrasts must hold

**Benchmark** — no-move draws

**Falsifier** — The negative share plus nonnegative share must equal one. Tail probabilities cannot increase as thresholds rise.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M181 · Large improvement

How does large improvement vary within paired draw?

Primary structural threshold under declared assumptions.

**Formula** — P(\Delta_h\ge3)

**Unit** — probability

**Denominator** — Primary structural threshold under declared assumptions. | P(\Delta_h\ge3)

**Assumption** — use common random numbers and reverse contrasts must hold

**Benchmark** — no-move draws

**Falsifier** — The negative share plus nonnegative share must equal one. Tail probabilities cannot increase as thresholds rise.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M182 · Transformative improvement

How does transformative improvement vary within paired draw?

Also publish the complete threshold curve.

**Formula** — P(\Delta_h\ge5)

**Unit** — probability

**Denominator** — Also publish the complete threshold curve. | P(\Delta_h\ge5)

**Assumption** — use common random numbers and reverse contrasts must hold

**Benchmark** — no-move draws

**Falsifier** — The negative share plus nonnegative share must equal one. Tail probabilities cannot increase as thresholds rise.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M183 · Lower-tail gain

How does lower-tail gain vary within paired draw?

Fifth percentile across joint draws.

**Formula** — Q_{.05}(\Delta_h)

**Unit** — points per 100

**Denominator** — Fifth percentile across joint draws. | Q_{.05}(\Delta_h)

**Assumption** — use common random numbers and reverse contrasts must hold

**Benchmark** — no-move draws

**Falsifier** — The negative share plus nonnegative share must equal one. Tail probabilities cannot increase as thresholds rise.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M184 · Expected shortfall

How does expected shortfall vary within paired draw?

Worst decile mean with fractional tie handling.

**Formula** — 10\int_{.90}^1Q_u(-\Delta_h)\,du

**Unit** — loss units

**Denominator** — Worst decile mean with fractional tie handling. | 10\int_{.90}^1Q_u(-\Delta_h)\,du

**Assumption** — use common random numbers and reverse contrasts must hold

**Benchmark** — no-move draws

**Falsifier** — The negative share plus nonnegative share must equal one. Tail probabilities cannot increase as thresholds rise.

**Blocker** — locked paired forecasts or defensible joint draws

**Next test** — First verify locked paired forecasts or defensible joint draws, then identical rosters give zero delta

## M185 · Expected wins added

How does expected wins added vary within season draw?

Same schedule. Avoid extrapolating a partial horizon without a label.

**Formula** — \sum_g[P_1(W_g)-P_0(W_g)]

**Unit** — wins

**Denominator** — Same schedule. Avoid extrapolating a partial horizon without a label. | \sum_g[P_1(W_g)-P_0(W_g)]

**Assumption** — vary bracket and cap scenarios together must hold

**Benchmark** — frozen schedule

**Falsifier** — No currency division when net cost is nonpositive. Missing prices suppress definitive market conclusions.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees, then identical rosters give zero delta

## M186 · Five-win probability

How does five-win probability vary within season draw?

Depends on paired outcome coupling. State the horizon.

**Formula** — P(W_1-W_0\ge5)

**Unit** — probability

**Denominator** — Depends on paired outcome coupling. State the horizon. | P(W_1-W_0\ge5)

**Assumption** — vary bracket and cap scenarios together must hold

**Benchmark** — frozen schedule

**Falsifier** — No currency division when net cost is nonpositive. Missing prices suppress definitive market conclusions.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees, then identical rosters give zero delta

## M187 · Playoff entry lift

How does playoff entry lift vary within season draw?

Integrate standings and competition-specific qualification.

**Formula** — P_1(entry)-P_0(entry)

**Unit** — probability difference

**Denominator** — Integrate standings and competition-specific qualification. | P_1(entry)-P_0(entry)

**Assumption** — vary bracket and cap scenarios together must hold

**Benchmark** — frozen schedule

**Falsifier** — No currency division when net cost is nonpositive. Missing prices suppress definitive market conclusions.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees, then identical rosters give zero delta

## M188 · Series lift

How does series lift vary within season draw?

Condition on a named opponent and home-court rule.

**Formula** — P_1(series)-P_0(series)

**Unit** — probability difference

**Denominator** — Condition on a named opponent and home-court rule. | P_1(series)-P_0(series)

**Assumption** — vary bracket and cap scenarios together must hold

**Benchmark** — frozen schedule

**Falsifier** — No currency division when net cost is nonpositive. Missing prices suppress definitive market conclusions.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees, then identical rosters give zero delta

## M189 · Title lift

How does title lift vary within season draw?

Report simulation uncertainty for rare events.

**Formula** — P_1(title)-P_0(title)

**Unit** — probability difference

**Denominator** — Report simulation uncertainty for rare events. | P_1(title)-P_0(title)

**Assumption** — vary bracket and cap scenarios together must hold

**Benchmark** — frozen schedule

**Falsifier** — No currency division when net cost is nonpositive. Missing prices suppress definitive market conclusions.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees, then identical rosters give zero delta

## M190 · Marginal efficiency

How does marginal efficiency vary within season draw?

Positive incremental cost in millions only.

**Formula** — \Delta W/\Delta C

**Unit** — wins per million

**Denominator** — Positive incremental cost in millions only. | \Delta W/\Delta C

**Assumption** — vary bracket and cap scenarios together must hold

**Benchmark** — frozen schedule

**Falsifier** — No currency division when net cost is nonpositive. Missing prices suppress definitive market conclusions.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees, then identical rosters give zero delta

## M191 · Net present value

How does net present value vary within season draw?

Cash-equivalent benefits and costs. No double counting lost court value.

**Formula** — \sum_t (B_t-C_t)/(1+r)^t

**Unit** — currency

**Denominator** — Cash-equivalent benefits and costs. No double counting lost court value. | \sum_t (B_t-C_t)/(1+r)^t

**Assumption** — vary bracket and cap scenarios together must hold

**Benchmark** — frozen schedule

**Falsifier** — No currency division when net cost is nonpositive. Missing prices suppress definitive market conclusions.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees, then identical rosters give zero delta

## M192 · Regret

How does regret vary within season draw?

Oracle upper benchmark. A practical comparison uses the best feasible prior policy.

**Formula** — E[\max_a U(a)-U(\hat a)]

**Unit** — utility units

**Denominator** — Oracle upper benchmark. A practical comparison uses the best feasible prior policy. | E[\max_a U(a)-U(\hat a)]

**Assumption** — vary bracket and cap scenarios together must hold

**Benchmark** — frozen schedule

**Falsifier** — No currency division when net cost is nonpositive. Missing prices suppress definitive market conclusions.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees, then identical rosters give zero delta

## M209 · Prior NBA eligibility

How does prior nba eligibility vary within movement leg?

Official regular-season seconds strictly before decision. Unknown remains missing.

**Formula** — 1[s_{\mathrm{prior}}>0]

**Unit** — flag

**Denominator** — Official regular-season seconds strictly before decision. Unknown remains missing. | 1[s_{\mathrm{prior}}>0]

**Assumption** — split repeated trade IDs by date must hold

**Benchmark** — published movement ledger

**Falsifier** — A three-party package receiving veterans on two sides must have weights summing to one. Reconcile unresolved, immature and complete states separately.

**Blocker** — dated leg identity and opportunity set

**Next test** — First verify dated leg identity and opportunity set, then reconcile source totals

## M210 · Destination weight

How does destination weight vary within movement leg?

Divide equally among eligible destinations of root k.

**Formula** — 1/D_k

**Unit** — mass

**Denominator** — Divide equally among eligible destinations of root k. | 1/D_k

**Assumption** — split repeated trade IDs by date must hold

**Benchmark** — published movement ledger

**Falsifier** — A three-party package receiving veterans on two sides must have weights summing to one. Reconcile unresolved, immature and complete states separately.

**Blocker** — dated leg identity and opportunity set

**Next test** — First verify dated leg identity and opportunity set, then reconcile source totals

## M211 · Source agreement

How does source agreement vary within movement leg?

Unique canonical events independently present in both extracts over union.

**Formula** — J_{\mathrm{matched}}/J_{\mathrm{union}}

**Unit** — fraction

**Denominator** — Unique canonical events independently present in both extracts over union. | J_{\mathrm{matched}}/J_{\mathrm{union}}

**Assumption** — split repeated trade IDs by date must hold

**Benchmark** — published movement ledger

**Falsifier** — A three-party package receiving veterans on two sides must have weights summing to one. Reconcile unresolved, immature and complete states separately.

**Blocker** — dated leg identity and opportunity set

**Next test** — First verify dated leg identity and opportunity set, then reconcile source totals

## M212 · Execution coverage

How does execution coverage vary within movement leg?

Verified moves with a reliable completion cutoff.

**Formula** — J_{\mathrm{clock}}/J_{\mathrm{verified}}

**Unit** — fraction

**Denominator** — Verified moves with a reliable completion cutoff. | J_{\mathrm{clock}}/J_{\mathrm{verified}}

**Assumption** — split repeated trade IDs by date must hold

**Benchmark** — published movement ledger

**Falsifier** — A three-party package receiving veterans on two sides must have weights summing to one. Reconcile unresolved, immature and complete states separately.

**Blocker** — dated leg identity and opportunity set

**Next test** — First verify dated leg identity and opportunity set, then reconcile source totals

## M213 · Maturity coverage

How does maturity coverage vary within movement leg?

Observed full endpoints among forecasted destinations.

**Formula** — \sum wR/\sum w

**Unit** — fraction

**Denominator** — Observed full endpoints among forecasted destinations. | \sum wR/\sum w

**Assumption** — split repeated trade IDs by date must hold

**Benchmark** — published movement ledger

**Falsifier** — A three-party package receiving veterans on two sides must have weights summing to one. Reconcile unresolved, immature and complete states separately.

**Blocker** — dated leg identity and opportunity set

**Next test** — First verify dated leg identity and opportunity set, then reconcile source totals

## M214 · No-show rate

How does no-show rate vary within movement leg?

Zero linked NBA minutes across the complete team horizon.

**Formula** — \sum wR1[m=0]/\sum wR

**Unit** — fraction

**Denominator** — Zero linked NBA minutes across the complete team horizon. | \sum wR1[m=0]/\sum wR

**Assumption** — split repeated trade IDs by date must hold

**Benchmark** — published movement ledger

**Falsifier** — A three-party package receiving veterans on two sides must have weights summing to one. Reconcile unresolved, immature and complete states separately.

**Blocker** — dated leg identity and opportunity set

**Next test** — First verify dated leg identity and opportunity set, then reconcile source totals

## M215 · Mechanism success

How does mechanism success vary within movement leg?

Group by canonical mechanism and horizon with fixed surprise threshold.

**Formula** — \sum wRZ/\sum wR

**Unit** — fraction

**Denominator** — Group by canonical mechanism and horizon with fixed surprise threshold. | \sum wRZ/\sum wR

**Assumption** — split repeated trade IDs by date must hold

**Benchmark** — published movement ledger

**Falsifier** — A three-party package receiving veterans on two sides must have weights summing to one. Reconcile unresolved, immature and complete states separately.

**Blocker** — dated leg identity and opportunity set

**Next test** — First verify dated leg identity and opportunity set, then reconcile source totals

## M216 · Mechanism uncertainty width

How does mechanism uncertainty width vary within movement leg?

Difference between assigning every missing mature success one and zero.

**Formula** — W_{\mathrm{unresolved}}/W_{\mathrm{mature}}

**Unit** — fraction

**Denominator** — Difference between assigning every missing mature success one and zero. | W_{\mathrm{unresolved}}/W_{\mathrm{mature}}

**Assumption** — split repeated trade IDs by date must hold

**Benchmark** — published movement ledger

**Falsifier** — A three-party package receiving veterans on two sides must have weights summing to one. Reconcile unresolved, immature and complete states separately.

**Blocker** — dated leg identity and opportunity set

**Next test** — First verify dated leg identity and opportunity set, then reconcile source totals

## M225 · Workload shift

How does workload shift vary within player horizon?

Include zeros over all team dates.

**Formula** — E[m_1-m_0]

**Unit** — minutes per game

**Denominator** — Include zeros over all team dates. | E[m_1-m_0]

**Assumption** — freeze forecast minutes before arrival must hold

**Benchmark** — previous role

**Falsifier** — Changing one share must alter others or change the opportunity total. Check bounded action mass before rounding.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M226 · Usage shift

How does usage shift vary within player horizon?

Compute only for supported roles.

**Formula** — 100E[u_1-u_0]

**Unit** — percentage points

**Denominator** — Compute only for supported roles. | 100E[u_1-u_0]

**Assumption** — freeze forecast minutes before arrival must hold

**Benchmark** — previous role

**Falsifier** — Changing one share must alter others or change the opportunity total. Check bounded action mass before rounding.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M227 · Start likelihood

How does start likelihood vary within player horizon?

Marginalize active status. Healthy inactive games are nonstarts.

**Formula** — P(start)

**Unit** — probability

**Denominator** — Marginalize active status. Healthy inactive games are nonstarts. | P(start)

**Assumption** — freeze forecast minutes before arrival must hold

**Benchmark** — previous role

**Falsifier** — Changing one share must alter others or change the opportunity total. Check bounded action mass before rounding.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M228 · Attempt projection

How does attempt projection vary within player horizon?

Use opportunity-specific shooter share.

**Formula** — \sum_{\ell} E[q_\ell p_{i\ell}]/G

**Unit** — attempts per game

**Denominator** — Use opportunity-specific shooter share. | \sum_{\ell} E[q_\ell p_{i\ell}]/G

**Assumption** — freeze forecast minutes before arrival must hold

**Benchmark** — previous role

**Falsifier** — Changing one share must alter others or change the opportunity total. Check bounded action mass before rounding.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M229 · Terminal normalization error

How does terminal normalization error vary within player horizon?

Evaluate each conditional opportunity including no shot.

**Formula** — \left|1-\sum_a p_a\right|

**Unit** — absolute error

**Denominator** — Evaluate each conditional opportunity including no shot. | \left|1-\sum_a p_a\right|

**Assumption** — freeze forecast minutes before arrival must hold

**Benchmark** — previous role

**Falsifier** — Changing one share must alter others or change the opportunity total. Check bounded action mass before rounding.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M230 · Usage response

How does usage response vary within player horizon?

Local symmetric change of efficiency v within observed support.

**Formula** — [v(u+d)-v(u-d)]/(2d)

**Unit** — rate per share

**Denominator** — Local symmetric change of efficiency v within observed support. | [v(u+d)-v(u-d)]/(2d)

**Assumption** — freeze forecast minutes before arrival must hold

**Benchmark** — previous role

**Falsifier** — Changing one share must alter others or change the opportunity total. Check bounded action mass before rounding.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M231 · Role extrapolation

How does role extrapolation vary within player horizon?

Use training-defined feasible role region.

**Formula** — P(r_1\notin\mathcal R)

**Unit** — probability

**Denominator** — Use training-defined feasible role region. | P(r_1\notin\mathcal R)

**Assumption** — freeze forecast minutes before arrival must hold

**Benchmark** — previous role

**Falsifier** — Changing one share must alter others or change the opportunity total. Check bounded action mass before rounding.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M232 · Minutes error contribution

How does minutes error contribution vary within player horizon?

Replace projected minutes only in a diagnostic replay.

**Formula** — L_{\mathrm{forecast}}-L_{\mathrm{oracle}}

**Unit** — loss units

**Denominator** — Replace projected minutes only in a diagnostic replay. | L_{\mathrm{forecast}}-L_{\mathrm{oracle}}

**Assumption** — freeze forecast minutes before arrival must hold

**Benchmark** — previous role

**Falsifier** — Changing one share must alter others or change the opportunity total. Check bounded action mass before rounding.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M233 · Initial shortfall

How does initial shortfall vary within team decision?

Target-specific deficit before transaction.

**Formula** — (q-z)_+

**Unit** — standard deviations

**Denominator** — Target-specific deficit before transaction. | (q-z)_+

**Assumption** — perturb one channel holding weights fixed must hold

**Benchmark** — best feasible replacement

**Falsifier** — Zero need gives zero direct repair. Damage is still charged. Hold out later games before defining the priority channels.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## M234 · Replacement capability

How does replacement capability vary within team decision?

Use the same peer center and scale for both worlds.

**Formula** — b=z_1-z_0

**Unit** — standard deviations

**Denominator** — Use the same peer center and scale for both worlds. | b=z_1-z_0

**Assumption** — perturb one channel holding weights fixed must hold

**Benchmark** — best feasible replacement

**Falsifier** — Zero need gives zero direct repair. Damage is still charged. Hold out later games before defining the priority channels.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## M235 · Capped repair

How does capped repair vary within team decision?

Direct improvement up to the target.

**Formula** — \min(D,b_+)

**Unit** — standard deviations

**Denominator** — Direct improvement up to the target. | \min(D,b_+)

**Assumption** — perturb one channel holding weights fixed must hold

**Benchmark** — best feasible replacement

**Falsifier** — Zero need gives zero direct repair. Damage is still charged. Hold out later games before defining the priority channels.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## M236 · Residual deficit

How does residual deficit vary within team decision?

Measured from initial clipped deficit. For above-target teams recompute from z for actual shortfall.

**Formula** — (D-b)_+

**Unit** — standard deviations

**Denominator** — Measured from initial clipped deficit. For above-target teams recompute from z for actual shortfall. | (D-b)_+

**Assumption** — perturb one channel holding weights fixed must hold

**Benchmark** — best feasible replacement

**Falsifier** — Zero need gives zero direct repair. Damage is still charged. Hold out later games before defining the priority channels.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## M237 · Channel harm

How does channel harm vary within team decision?

Absolute adverse change, irrespective of target.

**Formula** — (-b)_+

**Unit** — standard deviations

**Denominator** — Absolute adverse change, irrespective of target. | (-b)_+

**Assumption** — perturb one channel holding weights fixed must hold

**Benchmark** — best feasible replacement

**Falsifier** — Zero need gives zero direct repair. Damage is still charged. Hold out later games before defining the priority channels.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## M238 · Excess gain

How does excess gain vary within team decision?

Improvement beyond full repair.

**Formula** — (b-D)_+

**Unit** — standard deviations

**Denominator** — Improvement beyond full repair. | (b-D)_+

**Assumption** — perturb one channel holding weights fixed must hold

**Benchmark** — best feasible replacement

**Falsifier** — Zero need gives zero direct repair. Damage is still charged. Hold out later games before defining the priority channels.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## M239 · Weighted repair

How does weighted repair vary within team decision?

Learn weights on earlier outcomes with correlated channels regularized.

**Formula** — \sum_k w_k\min(D_k,b_{k+})

**Unit** — score

**Denominator** — Learn weights on earlier outcomes with correlated channels regularized. | \sum_k w_k\min(D_k,b_{k+})

**Assumption** — perturb one channel holding weights fixed must hold

**Benchmark** — best feasible replacement

**Falsifier** — Zero need gives zero direct repair. Damage is still charged. Hold out later games before defining the priority channels.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## M240 · Need interaction

How does need interaction vary within team decision?

Include both component main effects in comparisons.

**Formula** — D_k b_k

**Unit** — product

**Denominator** — Include both component main effects in comparisons. | D_k b_k

**Assumption** — perturb one channel holding weights fixed must hold

**Benchmark** — best feasible replacement

**Falsifier** — Zero need gives zero direct repair. Damage is still charged. Hold out later games before defining the priority channels.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then identical rosters give zero delta

## M265 · Shared block evidence

How does shared block evidence vary within historical precedent?

m indicates a block known for both observations.

**Formula** — \sum_b\omega_bm_b/\sum_b\omega_b

**Unit** — fraction

**Denominator** — m indicates a block known for both observations. | \sum_b\omega_bm_b/\sum_b\omega_b

**Assumption** — leave closest donor out must hold

**Benchmark** — league cohort mean

**Falsifier** — Exclude the query and all linked parties in its package. Duplicate leg rows cannot increase effective support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M266 · Local weight

How does local weight vary within historical precedent?

Normalize across supported neighbors at positive bandwidth b.

**Formula** — \exp(-d_i/b)/\sum_j\exp(-d_j/b)

**Unit** — mass

**Denominator** — Normalize across supported neighbors at positive bandwidth b. | \exp(-d_i/b)/\sum_j\exp(-d_j/b)

**Assumption** — leave closest donor out must hold

**Benchmark** — league cohort mean

**Falsifier** — Exclude the query and all linked parties in its package. Duplicate leg rows cannot increase effective support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M267 · Nearest distance

How does nearest distance vary within historical precedent?

Compare with historical leave-out distances.

**Formula** — \min_j d_j

**Unit** — distance

**Denominator** — Compare with historical leave-out distances. | \min_j d_j

**Assumption** — leave closest donor out must hold

**Benchmark** — league cohort mean

**Falsifier** — Exclude the query and all linked parties in its package. Duplicate leg rows cannot increase effective support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M268 · Effective precedents

How does effective precedents vary within historical precedent?

Collapse shared package weight before squaring.

**Formula** — 1/\sum_k a_k^2

**Unit** — roots

**Denominator** — Collapse shared package weight before squaring. | 1/\sum_k a_k^2

**Assumption** — leave closest donor out must hold

**Benchmark** — league cohort mean

**Falsifier** — Exclude the query and all linked parties in its package. Duplicate leg rows cannot increase effective support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M269 · Local bias

How does local bias vary within historical precedent?

Use root-level outcomes or matching within-root weights.

**Formula** — \sum_j a_j(Z_j-p_j)

**Unit** — probability difference

**Denominator** — Use root-level outcomes or matching within-root weights. | \sum_j a_j(Z_j-p_j)

**Assumption** — leave closest donor out must hold

**Benchmark** — league cohort mean

**Falsifier** — Exclude the query and all linked parties in its package. Duplicate leg rows cannot increase effective support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M270 · Local trust

How does local trust vary within historical precedent?

Shrink by a prior count estimated within earlier folds.

**Formula** — n/(n+\kappa)

**Unit** — fraction

**Denominator** — Shrink by a prior count estimated within earlier folds. | n/(n+\kappa)

**Assumption** — leave closest donor out must hold

**Benchmark** — league cohort mean

**Falsifier** — Exclude the query and all linked parties in its package. Duplicate leg rows cannot increase effective support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M271 · Analogue correction

How does analogue correction vary within historical precedent?

Add to the base estimate before bounded calibration.

**Formula** — n\sum_j a_j(Z_j-p_j)/(n+\kappa)

**Unit** — probability difference

**Denominator** — Add to the base estimate before bounded calibration. | n\sum_j a_j(Z_j-p_j)/(n+\kappa)

**Assumption** — leave closest donor out must hold

**Benchmark** — league cohort mean

**Falsifier** — Exclude the query and all linked parties in its package. Duplicate leg rows cannot increase effective support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M272 · Dominant precedent

How does dominant precedent vary within historical precedent?

Report concentration alongside neighbor count.

**Formula** — \max_k a_k

**Unit** — fraction

**Denominator** — Report concentration alongside neighbor count. | \max_k a_k

**Assumption** — leave closest donor out must hold

**Benchmark** — league cohort mean

**Falsifier** — Exclude the query and all linked parties in its package. Duplicate leg rows cannot increase effective support.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M281 · Any appearance

How does any appearance vary within contract horizon?

NBA court time only.

**Formula** — 1[M>0]

**Unit** — flag

**Denominator** — NBA court time only. | 1[M>0]

**Assumption** — restore all zero-minute cases must hold

**Benchmark** — appearance-only estimate

**Falsifier** — A renewal stays attached and a later unrelated return does not. A healthy inactive game contributes zero minutes.

**Blocker** — dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify dated terms and guarantees / dated leg identity and opportunity set, then held-out calibration by exposure

## M282 · Usable rotation

How does usable rotation vary within contract horizon?

Primary 25-game delivery endpoint.

**Formula** — 1[M\ge250]

**Unit** — flag

**Denominator** — Primary 25-game delivery endpoint. | 1[M\ge250]

**Assumption** — restore all zero-minute cases must hold

**Benchmark** — appearance-only estimate

**Falsifier** — A renewal stays attached and a later unrelated return does not. A healthy inactive game contributes zero minutes.

**Blocker** — dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify dated terms and guarantees / dated leg identity and opportunity set, then held-out calibration by exposure

## M283 · Delivery rate

How does delivery rate vary within contract horizon?

Divide by destination games including missed games.

**Formula** — M/G

**Unit** — minutes per game

**Denominator** — Divide by destination games including missed games. | M/G

**Assumption** — restore all zero-minute cases must hold

**Benchmark** — appearance-only estimate

**Falsifier** — A renewal stays attached and a later unrelated return does not. A healthy inactive game contributes zero minutes.

**Blocker** — dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify dated terms and guarantees / dated leg identity and opportunity set, then held-out calibration by exposure

## M284 · Roster persistence

How does roster persistence vary within contract horizon?

Days with a linked contract measured at game times.

**Formula** — \sum_g1[\mathrm{\mathrm{held}}_g]/G

**Unit** — fraction

**Denominator** — Days with a linked contract measured at game times. | \sum_g1[\mathrm{\mathrm{held}}_g]/G

**Assumption** — restore all zero-minute cases must hold

**Benchmark** — appearance-only estimate

**Falsifier** — A renewal stays attached and a later unrelated return does not. A healthy inactive game contributes zero minutes.

**Blocker** — dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify dated terms and guarantees / dated leg identity and opportunity set, then held-out calibration by exposure

## M285 · Conditional use

How does conditional use vary within contract horizon?

Among paths with positive minutes.

**Formula** — P(M\ge250\mid M>0)

**Unit** — probability

**Denominator** — Among paths with positive minutes. | P(M\ge250\mid M>0)

**Assumption** — restore all zero-minute cases must hold

**Benchmark** — appearance-only estimate

**Falsifier** — A renewal stays attached and a later unrelated return does not. A healthy inactive game contributes zero minutes.

**Blocker** — dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify dated terms and guarantees / dated leg identity and opportunity set, then held-out calibration by exposure

## M286 · Joint delivery forecast

How does joint delivery forecast vary within contract horizon?

Zero when no appearance is possible.

**Formula** — P(M>0)P(M\ge250\mid M>0)

**Unit** — probability

**Denominator** — Zero when no appearance is possible. | P(M>0)P(M\ge250\mid M>0)

**Assumption** — restore all zero-minute cases must hold

**Benchmark** — appearance-only estimate

**Falsifier** — A renewal stays attached and a later unrelated return does not. A healthy inactive game contributes zero minutes.

**Blocker** — dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify dated terms and guarantees / dated leg identity and opportunity set, then held-out calibration by exposure

## M287 · Commitment intensity

How does commitment intensity vary within contract horizon?

Undefined for no minutes. Report lost cash separately.

**Formula** — C/M

**Unit** — currency per minute

**Denominator** — Undefined for no minutes. Report lost cash separately. | C/M

**Assumption** — restore all zero-minute cases must hold

**Benchmark** — appearance-only estimate

**Falsifier** — A renewal stays attached and a later unrelated return does not. A healthy inactive game contributes zero minutes.

**Blocker** — dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify dated terms and guarantees / dated leg identity and opportunity set, then held-out calibration by exposure

## M288 · Zero-delivery cost

How does zero-delivery cost vary within contract horizon?

Full specified cash horizon for a nonappearance.

**Formula** — C1[M=0]

**Unit** — currency

**Denominator** — Full specified cash horizon for a nonappearance. | C1[M=0]

**Assumption** — restore all zero-minute cases must hold

**Benchmark** — appearance-only estimate

**Falsifier** — A renewal stays attached and a later unrelated return does not. A healthy inactive game contributes zero minutes.

**Blocker** — dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify dated terms and guarantees / dated leg identity and opportunity set, then held-out calibration by exposure

## M289 · Normalized guarantee

How does normalized guarantee vary within package year?

One contract year using that year's cap scenario.

**Formula** — C_s/L_s

**Unit** — cap share

**Denominator** — One contract year using that year's cap scenario. | C_s/L_s

**Assumption** — bound unknown guarantees and vary discount must hold

**Benchmark** — salary share

**Falsifier** — Use common units for costs and benefits. Unknown terms remain intervals. No future prospect outcomes may enter.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set, then identical rosters give zero delta

## M290 · Discount factor

How does discount factor vary within package year?

Time zero has unit weight.

**Formula** — (1+d)^{-s}

**Unit** — multiplier

**Denominator** — Time zero has unit weight. | (1+d)^{-s}

**Assumption** — bound unknown guarantees and vary discount must hold

**Benchmark** — salary share

**Falsifier** — Use common units for costs and benefits. Unknown terms remain intervals. No future prospect outcomes may enter.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set, then identical rosters give zero delta

## M291 · Discounted commitment

How does discounted commitment vary within package year?

Preserve year-specific guarantees.

**Formula** — \sum_s C_s/(L_s(1+d)^s)

**Unit** — cap share

**Denominator** — Preserve year-specific guarantees. | \sum_s C_s/(L_s(1+d)^s)

**Assumption** — bound unknown guarantees and vary discount must hold

**Benchmark** — salary share

**Falsifier** — Use common units for costs and benefits. Unknown terms remain intervals. No future prospect outcomes may enter.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set, then identical rosters give zero delta

## M292 · Basketball value

How does basketball value vary within package year?

Shadow value calibrated before the choice.

**Formula** — \sum_s v_s E[W_s]/(1+d)^s

**Unit** — cap share

**Denominator** — Shadow value calibrated before the choice. | \sum_s v_s E[W_s]/(1+d)^s

**Assumption** — bound unknown guarantees and vary discount must hold

**Benchmark** — salary share

**Falsifier** — Use common units for costs and benefits. Unknown terms remain intervals. No future prospect outcomes may enter.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set, then identical rosters give zero delta

## M293 · Package surplus

How does package surplus vary within package year?

Deduct each incremental cost exactly once.

**Formula** — V-C^*-K

**Unit** — cap share

**Denominator** — Deduct each incremental cost exactly once. | V-C^*-K

**Assumption** — bound unknown guarantees and vary discount must hold

**Benchmark** — salary share

**Falsifier** — Use common units for costs and benefits. Unknown terms remain intervals. No future prospect outcomes may enter.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set, then identical rosters give zero delta

## M294 · Break-even commitment

How does break-even commitment vary within package year?

Maximum discounted salary at zero surplus.

**Formula** — V-K

**Unit** — cap share

**Denominator** — Maximum discounted salary at zero surplus. | V-K

**Assumption** — bound unknown guarantees and vary discount must hold

**Benchmark** — salary share

**Falsifier** — Use common units for costs and benefits. Unknown terms remain intervals. No future prospect outcomes may enter.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set, then identical rosters give zero delta

## M295 · Market price error

How does market price error vary within package year?

Observed terms minus a prior market estimate.

**Formula** — C^*-\hat C^*

**Unit** — cap share

**Denominator** — Observed terms minus a prior market estimate. | C^*-\hat C^*

**Assumption** — bound unknown guarantees and vary discount must hold

**Benchmark** — salary share

**Falsifier** — Use common units for costs and benefits. Unknown terms remain intervals. No future prospect outcomes may enter.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set, then identical rosters give zero delta

## M296 · Robust surplus

How does robust surplus vary within package year?

Minimum over explicitly reported supported scenarios.

**Formula** — \min_{u\in\mathcal U}SV(u)

**Unit** — cap share

**Denominator** — Minimum over explicitly reported supported scenarios. | \min_{u\in\mathcal U}SV(u)

**Assumption** — bound unknown guarantees and vary discount must hold

**Benchmark** — salary share

**Falsifier** — Use common units for costs and benefits. Unknown terms remain intervals. No future prospect outcomes may enter.

**Blocker** — locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated terms and guarantees / dated leg identity and opportunity set, then identical rosters give zero delta

## X06 · Tail probability gain

Does the scoring gamble change upset chances?

Condition on opponent. Change cross-shot correlations.

**Formula** — mean I(net points > 0 under policy) - mean I(net points > 0 under reference)

**Unit** — probability difference

**Denominator** — paired underdog scenarios

**Assumption** — use common random numbers and reverse contrasts must hold

**Benchmark** — no-move draws

**Falsifier** — Condition on opponent. Change cross-shot correlations.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set / locked paired forecasts or defensible joint draws, then identical rosters give zero delta
