# Positioning

[All families](catalog.md) · [Evidence guide](README.md)

Design records only. A metric's presence here does not establish validation or implementation.

## M105 · Containment failure

How does containment failure vary within matchup interval?

Initial defender loses the driving angle under a reviewed tag.

**Formula** — J_{\mathrm{beaten}}/J_{\mathrm{attack}}

**Unit** — share

**Denominator** — Initial defender loses the driving angle under a reviewed tag. | J_{\mathrm{beaten}}/J_{\mathrm{attack}}

**Assumption** — swap defender identities in a screen must hold

**Benchmark** — closest defender

**Falsifier** — Report assignment coverage, switching uncertainty and help rotation. Hardest assignments are not randomly distributed.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M106 · Screen navigation

How does screen navigation vary within matchup interval?

Reestablish assignment within two seconds after a qualifying contact.

**Formula** — J_{\mathrm{recover}}/J_{\mathrm{screened}}

**Unit** — share

**Denominator** — Reestablish assignment within two seconds after a qualifying contact. | J_{\mathrm{recover}}/J_{\mathrm{screened}}

**Assumption** — swap defender identities in a screen must hold

**Benchmark** — closest defender

**Falsifier** — Report assignment coverage, switching uncertainty and help rotation. Hardest assignments are not randomly distributed.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M107 · Switch frequency

How does switch frequency vary within matchup interval?

Sustained reassignment after a screen. A temporary show is separate.

**Formula** — J_{\mathrm{switch}}/J_{\mathrm{screen}}

**Unit** — share

**Denominator** — Sustained reassignment after a screen. A temporary show is separate. | J_{\mathrm{switch}}/J_{\mathrm{screen}}

**Assumption** — swap defender identities in a screen must hold

**Benchmark** — closest defender

**Falsifier** — Report assignment coverage, switching uncertainty and help rotation. Hardest assignments are not randomly distributed.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M108 · Point-of-attack burden

How does point-of-attack burden vary within matchup interval?

Time assigned to primary creation threats from lagged usage tiers.

**Formula** — L_{\mathrm{primary}}/L_{\mathrm{def}}

**Unit** — share of seconds

**Denominator** — Time assigned to primary creation threats from lagged usage tiers. | L_{\mathrm{primary}}/L_{\mathrm{def}}

**Assumption** — swap defender identities in a screen must hold

**Benchmark** — closest defender

**Falsifier** — Report assignment coverage, switching uncertainty and help rotation. Hardest assignments are not randomly distributed.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M109 · Matchup difficulty

How does matchup difficulty vary within matchup interval?

Average prior attacking quality q weighted by matchup seconds w.

**Formula** — \sum_j w_{\mathrm{ij}}q_j/\sum_j w_{\mathrm{ij}}

**Unit** — expected points

**Denominator** — Average prior attacking quality q weighted by matchup seconds w. | \sum_j w_{\mathrm{ij}}q_j/\sum_j w_{\mathrm{ij}}

**Assumption** — swap defender identities in a screen must hold

**Benchmark** — closest defender

**Falsifier** — Report assignment coverage, switching uncertainty and help rotation. Hardest assignments are not randomly distributed.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M110 · Deflection rate

How does deflection rate vary within matchup interval?

Use credited live deflections. Multiple events can occur per possession.

**Formula** — 100J_{\mathrm{deflect}}/C_{\mathrm{opp}}

**Unit** — events per 100

**Denominator** — Use credited live deflections. Multiple events can occur per possession. | 100J_{\mathrm{deflect}}/C_{\mathrm{opp}}

**Assumption** — swap defender identities in a screen must hold

**Benchmark** — closest defender

**Falsifier** — Report assignment coverage, switching uncertainty and help rotation. Hardest assignments are not randomly distributed.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement

## M111 · Steal rate

How does steal rate vary within matchup interval?

Verify each credited steal has an opposing turnover.

**Formula** — 100STL/C_{\mathrm{opp}}

**Unit** — events per 100

**Denominator** — Verify each credited steal has an opposing turnover. | 100STL/C_{\mathrm{opp}}

**Assumption** — swap defender identities in a screen must hold

**Benchmark** — closest defender

**Falsifier** — Report assignment coverage, switching uncertainty and help rotation. Hardest assignments are not randomly distributed.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M112 · Closeout speed

How does closeout speed vary within matchup interval?

Rate of decrease in defender-to-shooter distance before release.

**Formula** — E[-\dot d\mid closeout]

**Unit** — feet per second

**Denominator** — Rate of decrease in defender-to-shooter distance before release. | E[-\dot d\mid closeout]

**Assumption** — swap defender identities in a screen must hold

**Benchmark** — closest defender

**Falsifier** — Report assignment coverage, switching uncertainty and help rotation. Hardest assignments are not randomly distributed.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M113 · Rim attempts allowed

How does rim attempts allowed vary within paint attack?

Opponent attempts inside four feet per defensive possession.

**Formula** — 100R_a/C_a

**Unit** — allowed per 100

**Denominator** — Opponent attempts inside four feet per defensive possession. | 100R_a/C_a

**Assumption** — include deterred drives and late help must hold

**Benchmark** — rim makes allowed

**Falsifier** — Verify the sign on prevented points using a planted defensive improvement. Direct responsibility requires tracked or adjudicated assignments.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M114 · Rim deterrence

How does rim deterrence vary within paint attack?

Reference rate adjusts for attacking style and entry state.

**Formula** — 100(\hat R_a-R_a)/C_a

**Unit** — attempts prevented

**Denominator** — Reference rate adjusts for attacking style and entry state. | 100(\hat R_a-R_a)/C_a

**Assumption** — include deterred drives and late help must hold

**Benchmark** — rim makes allowed

**Falsifier** — Verify the sign on prevented points using a planted defensive improvement. Direct responsibility requires tracked or adjudicated assignments.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M115 · Rim accuracy allowed

How does rim accuracy allowed vary within paint attack?

Report uncertainty for low attempts and shot mix.

**Formula** — M_{Ra}/R_a

**Unit** — share

**Denominator** — Report uncertainty for low attempts and shot mix. | M_{Ra}/R_a

**Assumption** — include deterred drives and late help must hold

**Benchmark** — rim makes allowed

**Falsifier** — Verify the sign on prevented points using a planted defensive improvement. Direct responsibility requires tracked or adjudicated assignments.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M116 · Rim finishing suppression

How does rim finishing suppression vary within paint attack?

Conditional on shots actually taken. Excludes frequency effects.

**Formula** — 100\sum_{j\in R_a}2(p_j-H_j)/C_a

**Unit** — points prevented

**Denominator** — Conditional on shots actually taken. Excludes frequency effects. | 100\sum_{j\in R_a}2(p_j-H_j)/C_a

**Assumption** — include deterred drives and late help must hold

**Benchmark** — rim makes allowed

**Falsifier** — Verify the sign on prevented points using a planted defensive improvement. Direct responsibility requires tracked or adjudicated assignments.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M117 · Block incidence

How does block incidence vary within paint attack?

Use two-point blocks in numerator for this definition.

**Formula** — BLK/A_{2a}

**Unit** — share

**Denominator** — Use two-point blocks in numerator for this definition. | BLK/A_{2a}

**Assumption** — include deterred drives and late help must hold

**Benchmark** — rim makes allowed

**Falsifier** — Verify the sign on prevented points using a planted defensive improvement. Direct responsibility requires tracked or adjudicated assignments.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M118 · Help rotation rate

How does help rotation rate vary within paint attack?

Secondary responder leaves original coverage in an eligible threat.

**Formula** — J_{\mathrm{help}}/J_{\mathrm{threat}}

**Unit** — share

**Denominator** — Secondary responder leaves original coverage in an eligible threat. | J_{\mathrm{help}}/J_{\mathrm{threat}}

**Assumption** — include deterred drives and late help must hold

**Benchmark** — rim makes allowed

**Falsifier** — Verify the sign on prevented points using a planted defensive improvement. Direct responsibility requires tracked or adjudicated assignments.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M119 · Help success

How does help success vary within paint attack?

No immediate rim shot, shooting foul or open kickout within the tagged window.

**Formula** — J_{\mathrm{resolved}}/J_{\mathrm{help}}

**Unit** — share

**Denominator** — No immediate rim shot, shooting foul or open kickout within the tagged window. | J_{\mathrm{resolved}}/J_{\mathrm{help}}

**Assumption** — include deterred drives and late help must hold

**Benchmark** — rim makes allowed

**Falsifier** — Verify the sign on prevented points using a planted defensive improvement. Direct responsibility requires tracked or adjudicated assignments.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M120 · Vertical contest discipline

How does vertical contest discipline vary within paint attack?

Tagged vertical contests with no foul. Avoid assigning unobserved contests.

**Formula** — J_{\mathrm{clean}}/J_{\mathrm{vertical}}

**Unit** — share

**Denominator** — Tagged vertical contests with no foul. Avoid assigning unobserved contests. | J_{\mathrm{clean}}/J_{\mathrm{vertical}}

**Assumption** — include deterred drives and late help must hold

**Benchmark** — rim makes allowed

**Falsifier** — Verify the sign on prevented points using a planted defensive improvement. Direct responsibility requires tracked or adjudicated assignments.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement
