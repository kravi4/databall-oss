# Development

[All families](catalog.md) · [Evidence guide](README.md)

Design records only. A metric's presence here does not establish validation or implementation.

## M129 · Availability

How does availability vary within player day?

Use a dated availability classification and disclose unknown games.

**Formula** — G_{\mathrm{available}}/G_{\mathrm{eligible}}

**Unit** — share

**Denominator** — Use a dated availability classification and disclose unknown games. | G_{\mathrm{available}}/G_{\mathrm{eligible}}

**Assumption** — separate coach DNP from reported injury must hold

**Benchmark** — prior appearance rate

**Falsifier** — Backtest availability by forecast horizon. Physical measurements are versioned attributes with source reliability.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## M130 · Appearance rate

How does appearance rate vary within player day?

Contains coaching choice. Do not label every nonappearance an injury.

**Formula** — G_{\mathrm{played}}/G_{\mathrm{eligible}}

**Unit** — share

**Denominator** — Contains coaching choice. Do not label every nonappearance an injury. | G_{\mathrm{played}}/G_{\mathrm{eligible}}

**Assumption** — separate coach DNP from reported injury must hold

**Benchmark** — prior appearance rate

**Falsifier** — Backtest availability by forecast horizon. Physical measurements are versioned attributes with source reliability.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## M131 · Expected minutes

How does expected minutes vary within player day?

Integrate conditional role and rotation restrictions.

**Formula** — P(active)E[m\mid active]

**Unit** — minutes per game

**Denominator** — Integrate conditional role and rotation restrictions. | P(active)E[m\mid active]

**Assumption** — separate coach DNP from reported injury must hold

**Benchmark** — prior appearance rate

**Falsifier** — Backtest availability by forecast horizon. Physical measurements are versioned attributes with source reliability.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## M132 · Recent burden

How does recent burden vary within player day?

Look back seven complete days excluding the current game.

**Formula** — \sum_{g\in7d}m_g

**Unit** — minutes

**Denominator** — Look back seven complete days excluding the current game. | \sum_{g\in7d}m_g

**Assumption** — separate coach DNP from reported injury must hold

**Benchmark** — prior appearance rate

**Falsifier** — Backtest availability by forecast horizon. Physical measurements are versioned attributes with source reliability.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## M133 · Recovery interval

How does recovery interval vary within player day?

Use actual completion times for past games in UTC.

**Formula** — t_{\mathrm{tip}}-t_{lastEnd}

**Unit** — hours

**Denominator** — Use actual completion times for past games in UTC. | t_{\mathrm{tip}}-t_{lastEnd}

**Assumption** — separate coach DNP from reported injury must hold

**Benchmark** — prior appearance rate

**Falsifier** — Backtest availability by forecast horizon. Physical measurements are versioned attributes with source reliability.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## M134 · Availability hazard

How does availability hazard vary within player day?

Estimate with lagged information and competing status types.

**Formula** — P(out_{t+1}\mid active_t,X)

**Unit** — probability

**Denominator** — Estimate with lagged information and competing status types. | P(out_{t+1}\mid active_t,X)

**Assumption** — separate coach DNP from reported injury must hold

**Benchmark** — prior appearance rate

**Falsifier** — Backtest availability by forecast horizon. Physical measurements are versioned attributes with source reliability.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## M135 · Size mismatch

How does size mismatch vary within player day?

Assignment weights sum to one. Repeat with reach and mass, separately.

**Formula** — h_i-\sum_j w_{\mathrm{ij}}h_j

**Unit** — inches

**Denominator** — Assignment weights sum to one. Repeat with reach and mass, separately. | h_i-\sum_j w_{\mathrm{ij}}h_j

**Assumption** — separate coach DNP from reported injury must hold

**Benchmark** — prior appearance rate

**Falsifier** — Backtest availability by forecast horizon. Physical measurements are versioned attributes with source reliability.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M136 · Movement workload

How does movement workload vary within player day?

Sum valid tracking displacements after resampling and quality filtering.

**Formula** — \sum_f d_{\mathrm{if}}/m_i

**Unit** — feet per minute

**Denominator** — Sum valid tracking displacements after resampling and quality filtering. | \sum_f d_{\mathrm{if}}/m_i

**Assumption** — separate coach DNP from reported injury must hold

**Benchmark** — prior appearance rate

**Falsifier** — Backtest availability by forecast horizon. Physical measurements are versioned attributes with source reliability.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then held-out calibration by exposure

## M217 · Persistence slope

How does persistence slope vary within player relocation?

Partial slope of future on prior latent skill at reference context.

**Formula** — \rho_k

**Unit** — link slope

**Denominator** — Partial slope of future on prior latent skill at reference context. | \rho_k

**Assumption** — hold out player and both adjacent spells must hold

**Benchmark** — last source spell

**Falsifier** — Compare like denominators. Refit after deleting future features. A zero-attempt player contributes to exposure forecasts but has no conditional shooting loss.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M218 · Age drift

How does age drift vary within player relocation?

Pass age and elapsed time in identical units.

**Formula** — f_k(a+h)-f_k(a)

**Unit** — link change

**Denominator** — Pass age and elapsed time in identical units. | f_k(a+h)-f_k(a)

**Assumption** — hold out player and both adjacent spells must hold

**Benchmark** — last source spell

**Falsifier** — Compare like denominators. Refit after deleting future features. A zero-attempt player contributes to exposure forecasts but has no conditional shooting loss.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M219 · Environment shift

How does environment shift vary within player relocation?

Difference in projected teammate mix excluding focal player.

**Formula** — d_k^\top(c_1-c_0)

**Unit** — link change

**Denominator** — Difference in projected teammate mix excluding focal player. | d_k^\top(c_1-c_0)

**Assumption** — hold out player and both adjacent spells must hold

**Benchmark** — last source spell

**Falsifier** — Compare like denominators. Refit after deleting future features. A zero-attempt player contributes to exposure forecasts but has no conditional shooting loss.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M220 · Role translation

How does role translation vary within player relocation?

Projected duties under the two contexts.

**Formula** — b_k^\top(r_1-r_0)

**Unit** — link change

**Denominator** — Projected duties under the two contexts. | b_k^\top(r_1-r_0)

**Assumption** — hold out player and both adjacent spells must hold

**Benchmark** — last source spell

**Falsifier** — Compare like denominators. Refit after deleting future features. A zero-attempt player contributes to exposure forecasts but has no conditional shooting loss.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M221 · Latent portability error

How does latent portability error vary within player relocation?

Evaluate through a held-out measurement model with uncertainty.

**Formula** — x_1-\hat x_1

**Unit** — rate

**Denominator** — Evaluate through a held-out measurement model with uncertainty. | x_1-\hat x_1

**Assumption** — hold out player and both adjacent spells must hold

**Benchmark** — last source spell

**Falsifier** — Compare like denominators. Refit after deleting future features. A zero-attempt player contributes to exposure forecasts but has no conditional shooting loss.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M222 · Mover shot loss

How does mover shot loss vary within player relocation?

Score each shot then average per mover.

**Formula** — -\sum[y\log p+(1-y)\log(1-p)]/n

**Unit** — nats

**Denominator** — Score each shot then average per mover. | -\sum[y\log p+(1-y)\log(1-p)]/n

**Assumption** — hold out player and both adjacent spells must hold

**Benchmark** — last source spell

**Falsifier** — Compare like denominators. Refit after deleting future features. A zero-attempt player contributes to exposure forecasts but has no conditional shooting loss.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M223 · Expected delivery

How does expected delivery vary within player relocation?

Jointly forecast opportunity count and success probability.

**Formula** — E[nx]/G

**Unit** — makes per game

**Denominator** — Jointly forecast opportunity count and success probability. | E[nx]/G

**Assumption** — hold out player and both adjacent spells must hold

**Benchmark** — last source spell

**Falsifier** — Compare like denominators. Refit after deleting future features. A zero-attempt player contributes to exposure forecasts but has no conditional shooting loss.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure

## M224 · Translation gain

How does translation gain vary within player relocation?

Paired improvement on identical future exposures.

**Formula** — L_{\mathrm{persist}}-L_{\mathrm{shift}}

**Unit** — loss units

**Denominator** — Paired improvement on identical future exposures. | L_{\mathrm{persist}}-L_{\mathrm{shift}}

**Assumption** — hold out player and both adjacent spells must hold

**Benchmark** — last source spell

**Falsifier** — Compare like denominators. Refit after deleting future features. A zero-attempt player contributes to exposure forecasts but has no conditional shooting loss.

**Blocker** — locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then held-out calibration by exposure
