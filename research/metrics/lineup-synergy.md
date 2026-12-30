# Lineup synergy

[All families](catalog.md) · [Evidence guide](README.md)

Design records only. A metric's presence here does not establish validation or implementation.

## M137 · Raw offensive lift

How does raw offensive lift vary within player stint?

Both populations share a roster-eligibility window.

**Formula** — O_{\mathrm{on}}-O_{\mathrm{off}}

**Unit** — points per 100

**Denominator** — Both populations share a roster-eligibility window. | O_{\mathrm{on}}-O_{\mathrm{off}}

**Assumption** — permute names within stable rotation blocks must hold

**Benchmark** — raw on/off

**Falsifier** — Disclose centering convention and disconnected components. Observed exposure, model support and posterior confidence are distinct.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M138 · Raw prevention lift

How does raw prevention lift vary within player stint?

Positive means fewer points allowed with the player.

**Formula** — D_{\mathrm{off}}-D_{\mathrm{on}}

**Unit** — points per 100

**Denominator** — Positive means fewer points allowed with the player. | D_{\mathrm{off}}-D_{\mathrm{on}}

**Assumption** — permute names within stable rotation blocks must hold

**Benchmark** — raw on/off

**Falsifier** — Disclose centering convention and disconnected components. Observed exposure, model support and posterior confidence are distinct.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M139 · Raw net lift

How does raw net lift vary within player stint?

Check equality to the sum of the previous two entries.

**Formula** — N_{\mathrm{on}}-N_{\mathrm{off}}

**Unit** — points per 100

**Denominator** — Check equality to the sum of the previous two entries. | N_{\mathrm{on}}-N_{\mathrm{off}}

**Assumption** — permute names within stable rotation blocks must hold

**Benchmark** — raw on/off

**Falsifier** — Disclose centering convention and disconnected components. Observed exposure, model support and posterior confidence are distinct.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M140 · Adjusted offense

How does adjusted offense vary within player stint?

Reference-centered additive effect from the offensive design.

**Formula** — 100\hat\beta_i

**Unit** — points per 100

**Denominator** — Reference-centered additive effect from the offensive design. | 100\hat\beta_i

**Assumption** — permute names within stable rotation blocks must hold

**Benchmark** — raw on/off

**Falsifier** — Disclose centering convention and disconnected components. Observed exposure, model support and posterior confidence are distinct.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M141 · Adjusted prevention

How does adjusted prevention vary within player stint?

Sign-correct the defensive design before reporting.

**Formula** — 100\hat\delta_i

**Unit** — points per 100

**Denominator** — Sign-correct the defensive design before reporting. | 100\hat\delta_i

**Assumption** — permute names within stable rotation blocks must hold

**Benchmark** — raw on/off

**Falsifier** — Disclose centering convention and disconnected components. Observed exposure, model support and posterior confidence are distinct.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M142 · Adjusted total

How does adjusted total vary within player stint?

Propagate covariance from joint draws.

**Formula** — 100(\hat\beta_i+\hat\delta_i)

**Unit** — points per 100

**Denominator** — Propagate covariance from joint draws. | 100(\hat\beta_i+\hat\delta_i)

**Assumption** — permute names within stable rotation blocks must hold

**Benchmark** — raw on/off

**Falsifier** — Disclose centering convention and disconnected components. Observed exposure, model support and posterior confidence are distinct.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M143 · Prior weight

How does prior weight vary within player stint?

Scalar normal approximation only. Larger values mean stronger shrinkage toward prior.

**Formula** — v_i/(\tau^2+v_i)

**Unit** — fraction

**Denominator** — Scalar normal approximation only. Larger values mean stronger shrinkage toward prior. | v_i/(\tau^2+v_i)

**Assumption** — permute names within stable rotation blocks must hold

**Benchmark** — raw on/off

**Falsifier** — Disclose centering convention and disconnected components. Observed exposure, model support and posterior confidence are distinct.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M144 · Context sensitivity

How does context sensitivity vary within player stint?

Range over declared context variants at a common unit.

**Formula** — \max_k\hat b_{\mathrm{ik}}-\min_k\hat b_{\mathrm{ik}}

**Unit** — points per 100

**Denominator** — Range over declared context variants at a common unit. | \max_k\hat b_{\mathrm{ik}}-\min_k\hat b_{\mathrm{ik}}

**Assumption** — permute names within stable rotation blocks must hold

**Benchmark** — raw on/off

**Falsifier** — Disclose centering convention and disconnected components. Observed exposure, model support and posterior confidence are distinct.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M145 · Observed interaction

How does observed interaction vary within pair stint?

Raw descriptive difference in differences.

**Formula** — R_{11}-R_{10}-R_{01}+R_{00}

**Unit** — outcome units

**Denominator** — Raw descriptive difference in differences. | R_{11}-R_{10}-R_{01}+R_{00}

**Assumption** — remove each exposure cell in turn must hold

**Benchmark** — sum of main effects

**Falsifier** — Check cancellation under additive synthetic states. Never fill missing ratings with zero. A supported prediction can coexist with an unidentified contrast.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M146 · Joint lift

How does joint lift vary within pair stint?

Total contrast including both individual effects.

**Formula** — R_{11}-R_{00}

**Unit** — outcome units

**Denominator** — Total contrast including both individual effects. | R_{11}-R_{00}

**Assumption** — remove each exposure cell in turn must hold

**Benchmark** — sum of main effects

**Falsifier** — Check cancellation under additive synthetic states. Never fill missing ratings with zero. A supported prediction can coexist with an unidentified contrast.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M147 · Additive prediction

How does additive prediction vary within pair stint?

Counterpart to observed interaction. Preserve the same exposure weights.

**Formula** — R_{10}+R_{01}-R_{00}

**Unit** — outcome units

**Denominator** — Counterpart to observed interaction. Preserve the same exposure weights. | R_{10}+R_{01}-R_{00}

**Assumption** — remove each exposure cell in turn must hold

**Benchmark** — sum of main effects

**Falsifier** — Check cancellation under additive synthetic states. Never fill missing ratings with zero. A supported prediction can coexist with an unidentified contrast.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M148 · Residual offensive pair

How does residual offensive pair vary within pair stint?

Read under the fitted identification convention.

**Formula** — 100\theta^O_{\mathrm{ij}}

**Unit** — points per 100

**Denominator** — Read under the fitted identification convention. | 100\theta^O_{\mathrm{ij}}

**Assumption** — remove each exposure cell in turn must hold

**Benchmark** — sum of main effects

**Falsifier** — Check cancellation under additive synthetic states. Never fill missing ratings with zero. A supported prediction can coexist with an unidentified contrast.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M149 · Residual defensive pair

How does residual defensive pair vary within pair stint?

Prevention sign. Opponent scoring coefficients need inversion.

**Formula** — 100\theta^D_{\mathrm{ij}}

**Unit** — points per 100

**Denominator** — Prevention sign. Opponent scoring coefficients need inversion. | 100\theta^D_{\mathrm{ij}}

**Assumption** — remove each exposure cell in turn must hold

**Benchmark** — sum of main effects

**Falsifier** — Check cancellation under additive synthetic states. Never fill missing ratings with zero. A supported prediction can coexist with an unidentified contrast.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M150 · Pair surplus

How does pair surplus vary within pair stint?

Same-weight reference summary. Simulate actual rotation weights separately.

**Formula** — 100(\theta^O_{\mathrm{ij}}+\theta^D_{\mathrm{ij}})

**Unit** — points per 100

**Denominator** — Same-weight reference summary. Simulate actual rotation weights separately. | 100(\theta^O_{\mathrm{ij}}+\theta^D_{\mathrm{ij}})

**Assumption** — remove each exposure cell in turn must hold

**Benchmark** — sum of main effects

**Falsifier** — Check cancellation under additive synthetic states. Never fill missing ratings with zero. A supported prediction can coexist with an unidentified contrast.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M151 · Weakest cell

How does weakest cell vary within pair stint?

Smallest joint-eligibility state. Also store distinct games.

**Formula** — \min_{a,b}C_{\mathrm{ab}}

**Unit** — possessions

**Denominator** — Smallest joint-eligibility state. Also store distinct games. | \min_{a,b}C_{\mathrm{ab}}

**Assumption** — remove each exposure cell in turn must hold

**Benchmark** — sum of main effects

**Falsifier** — Check cancellation under additive synthetic states. Never fill missing ratings with zero. A supported prediction can coexist with an unidentified contrast.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M152 · Interaction support

How does interaction support vary within pair stint?

Harmonic cell exposure. Return zero on missing exposure.

**Formula** — 4/\sum_{a,b}C_{\mathrm{ab}}^{-1}

**Unit** — possessions

**Denominator** — Harmonic cell exposure. Return zero on missing exposure. | 4/\sum_{a,b}C_{\mathrm{ab}}^{-1}

**Assumption** — remove each exposure cell in turn must hold

**Benchmark** — sum of main effects

**Falsifier** — Check cancellation under additive synthetic states. Never fill missing ratings with zero. A supported prediction can coexist with an unidentified contrast.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M161 · Pure triple

How does pure triple vary within five vs five?

Require eight observed states or a model-dependent warning.

**Formula** — R_{111}-R_{110}-R_{101}-R_{011}+R_{100}+R_{010}+R_{001}-R_{000}

**Unit** — rating units

**Denominator** — Require eight observed states or a model-dependent warning. | R_{111}-R_{110}-R_{101}-R_{011}+R_{100}+R_{010}+R_{001}-R_{000}

**Assumption** — replace with a role-feasible player must hold

**Benchmark** — additive RAPM

**Falsifier** — Check every compared lineup has the same number of players. Identify the incumbent and report unsupported substitution mass.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M162 · Pure four

How does pure four vary within five vs five?

Use the 16-cell alternating sum defined in the methods.

**Formula** — I(U_4)

**Unit** — rating units

**Denominator** — Use the 16-cell alternating sum defined in the methods. | I(U_4)

**Assumption** — replace with a role-feasible player must hold

**Benchmark** — additive RAPM

**Falsifier** — Check every compared lineup has the same number of players. Identify the incumbent and report unsupported substitution mass.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M163 · Pure five

How does pure five vary within five vs five?

Use the 32-cell alternating sum only with a feasible replacement definition.

**Formula** — I(U_5)

**Unit** — rating units

**Denominator** — Use the 32-cell alternating sum only with a feasible replacement definition. | I(U_5)

**Assumption** — replace with a role-feasible player must hold

**Benchmark** — additive RAPM

**Falsifier** — Check every compared lineup has the same number of players. Identify the incumbent and report unsupported substitution mass.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M164 · Core replacement

How does core replacement vary within five vs five?

Fifth player j instead of incumbent k.

**Formula** — V_{Bj}-V_{Bk}

**Unit** — points per 100

**Denominator** — Fifth player j instead of incumbent k. | V_{Bj}-V_{Bk}

**Assumption** — replace with a role-feasible player must hold

**Benchmark** — additive RAPM

**Falsifier** — Check every compared lineup has the same number of players. Identify the incumbent and report unsupported substitution mass.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M165 · Opposition interaction

How does opposition interaction vary within five vs five?

Conditional co-presence effect favoring the offense.

**Formula** — 100\psi_{\mathrm{ij}}

**Unit** — points per 100

**Denominator** — Conditional co-presence effect favoring the offense. | 100\psi_{\mathrm{ij}}

**Assumption** — replace with a role-feasible player must hold

**Benchmark** — additive RAPM

**Falsifier** — Check every compared lineup has the same number of players. Identify the incumbent and report unsupported substitution mass.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M166 · Weak-link exposure

How does weak-link exposure vary within five vs five?

Projected time below a prespecified skill floor c.

**Formula** — \sum_l w_l1_{s_{\mathrm{min},l}<c}

**Unit** — fraction

**Denominator** — Projected time below a prespecified skill floor c. | \sum_l w_l1_{s_{\mathrm{min},l}<c}

**Assumption** — replace with a role-feasible player must hold

**Benchmark** — additive RAPM

**Falsifier** — Check every compared lineup has the same number of players. Identify the incumbent and report unsupported substitution mass.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M167 · Lineup concentration

How does lineup concentration vary within five vs five?

Weights sum to one over team lineup minutes. Invert for effective count.

**Formula** — \sum_l w_l^2

**Unit** — index

**Denominator** — Weights sum to one over team lineup minutes. Invert for effective count. | \sum_l w_l^2

**Assumption** — replace with a role-feasible player must hold

**Benchmark** — additive RAPM

**Falsifier** — Check every compared lineup has the same number of players. Identify the incumbent and report unsupported substitution mass.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors

## M168 · Unfamiliar exposure

How does unfamiliar exposure vary within five vs five?

Report separately for new exact fives and new partnerships.

**Formula** — \sum_l w_l1_{\mathrm{new},l}

**Unit** — fraction

**Denominator** — Report separately for new exact fives and new partnerships. | \sum_l w_l1_{\mathrm{new},l}

**Assumption** — replace with a role-feasible player must hold

**Benchmark** — additive RAPM

**Falsifier** — Check every compared lineup has the same number of players. Identify the incumbent and report unsupported substitution mass.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reverse direction and remove singleton donors
