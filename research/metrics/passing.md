# Passing

[All families](catalog.md) · [Evidence guide](README.md)

Design records only. A metric's presence here does not establish validation or implementation.

## M049 · Assist production

How does assist production vary within passer opportunity?

Can be derived from credited event actors with no optical feed.

**Formula** — 100 AST_i/C

**Unit** — assists per 100

**Denominator** — Can be derived from credited event actors with no optical feed. | 100 AST_i/C

**Assumption** — restore missed and unassisted opportunities must hold

**Benchmark** — assists per minute

**Falsifier** — Sample passes leading to misses as well as makes. A join on assisted makes would bias every downstream conversion rate.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M050 · Assist share

How does assist share vary within passer opportunity?

Denominator excludes the passer's own field goals.

**Formula** — AST_i/(M_{\mathrm{on}}-M_i)

**Unit** — share

**Denominator** — Denominator excludes the passer's own field goals. | AST_i/(M_{\mathrm{on}}-M_i)

**Assumption** — restore missed and unassisted opportunities must hold

**Benchmark** — assists per minute

**Falsifier** — Sample passes leading to misses as well as makes. A join on assisted makes would bias every downstream conversion rate.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M051 · Potential assist rate

How does potential assist rate vary within passer opportunity?

Receiver attempt opportunities including misses from observed passes.

**Formula** — 100 PA_i/C

**Unit** — chances per 100

**Denominator** — Receiver attempt opportunities including misses from observed passes. | 100 PA_i/C

**Assumption** — restore missed and unassisted opportunities must hold

**Benchmark** — assists per minute

**Falsifier** — Sample passes leading to misses as well as makes. A join on assisted makes would bias every downstream conversion rate.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M052 · Potential conversion

How does potential conversion vary within passer opportunity?

Restrict numerator to qualifying passes under the same tagging definition.

**Formula** — AST_i/PA_i

**Unit** — share

**Denominator** — Restrict numerator to qualifying passes under the same tagging definition. | AST_i/PA_i

**Assumption** — restore missed and unassisted opportunities must hold

**Benchmark** — assists per minute

**Falsifier** — Sample passes leading to misses as well as makes. A join on assisted makes would bias every downstream conversion rate.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M053 · Expected assisted points

How does expected assisted points vary within passer opportunity?

Context-only chance value separates teammate shot making.

**Formula** — 100\sum_{j\in PA_i}v_jp_j/C

**Unit** — points per 100

**Denominator** — Context-only chance value separates teammate shot making. | 100\sum_{j\in PA_i}v_jp_j/C

**Assumption** — restore missed and unassisted opportunities must hold

**Benchmark** — assists per minute

**Falsifier** — Sample passes leading to misses as well as makes. A join on assisted makes would bias every downstream conversion rate.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M054 · Secondary creation

How does secondary creation vary within passer opportunity?

A linked pass to the assister meeting the documented time rule.

**Formula** — 100 SA_i/C

**Unit** — secondary assists per 100

**Denominator** — A linked pass to the assister meeting the documented time rule. | 100 SA_i/C

**Assumption** — restore missed and unassisted opportunities must hold

**Benchmark** — assists per minute

**Falsifier** — Sample passes leading to misses as well as makes. A join on assisted makes would bias every downstream conversion rate.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M055 · Pass volume

How does pass volume vary within passer opportunity?

Count completed transfers. Deflections alone do not count.

**Formula** — 100 L_i/C

**Unit** — passes per 100

**Denominator** — Count completed transfers. Deflections alone do not count. | 100 L_i/C

**Assumption** — restore missed and unassisted opportunities must hold

**Benchmark** — assists per minute

**Falsifier** — Sample passes leading to misses as well as makes. A join on assisted makes would bias every downstream conversion rate.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M056 · Pass recipient diversity

How does pass recipient diversity vary within passer opportunity?

Normalize completed teammate destinations. Include minutes overlap in interpretation.

**Formula** — -\sum_j f_{\mathrm{ij}}\log f_{\mathrm{ij}}

**Unit** — nats

**Denominator** — Normalize completed teammate destinations. Include minutes overlap in interpretation. | -\sum_j f_{\mathrm{ij}}\log f_{\mathrm{ij}}

**Assumption** — restore missed and unassisted opportunities must hold

**Benchmark** — assists per minute

**Falsifier** — Sample passes leading to misses as well as makes. A join on assisted makes would bias every downstream conversion rate.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M058 · Box turnover fraction

How does box turnover fraction vary within turnover?

Compatibility statistic. Use a separate field for exact possession rate.

**Formula** — T/(A+0.44B+T)

**Unit** — fraction

**Denominator** — Compatibility statistic. Use a separate field for exact possession rate. | T/(A+0.44B+T)

**Assumption** — collapse repeated vendor events must hold

**Benchmark** — box turnovers

**Falsifier** — Each loss of control has one turnover identity even if two vendor events describe the foul and turnover.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M059 · Live-ball rate

How does live-ball rate vary within turnover?

Transition opportunity for the other team. Observe actual control.

**Formula** — 100T_L/C

**Unit** — turnovers per 100

**Denominator** — Transition opportunity for the other team. Observe actual control. | 100T_L/C

**Assumption** — collapse repeated vendor events must hold

**Benchmark** — box turnovers

**Falsifier** — Each loss of control has one turnover identity even if two vendor events describe the foul and turnover.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M060 · Dead-ball rate

How does dead-ball rate vary within turnover?

A whistle or dead-ball violation prevents immediate transition.

**Formula** — 100T_D/C

**Unit** — turnovers per 100

**Denominator** — A whistle or dead-ball violation prevents immediate transition. | 100T_D/C

**Assumption** — collapse repeated vendor events must hold

**Benchmark** — box turnovers

**Falsifier** — Each loss of control has one turnover identity even if two vendor events describe the foul and turnover.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M061 · Bad-pass share

How does bad-pass share vary within turnover?

Retain unclassified events rather than dropping them.

**Formula** — T_{\mathrm{pass}}/T

**Unit** — share

**Denominator** — Retain unclassified events rather than dropping them. | T_{\mathrm{pass}}/T

**Assumption** — collapse repeated vendor events must hold

**Benchmark** — box turnovers

**Falsifier** — Each loss of control has one turnover identity even if two vendor events describe the foul and turnover.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M062 · Handle loss rate

How does handle loss rate vary within turnover?

Separate strips and ball-handling violations when supported.

**Formula** — 100T_{\mathrm{handle}}/C

**Unit** — losses per 100

**Denominator** — Separate strips and ball-handling violations when supported. | 100T_{\mathrm{handle}}/C

**Assumption** — collapse repeated vendor events must hold

**Benchmark** — box turnovers

**Falsifier** — Each loss of control has one turnover identity even if two vendor events describe the foul and turnover.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M063 · Passing risk

How does passing risk vary within turnover?

Use only turnovers linked to attempted transfers.

**Formula** — T_{\mathrm{pass}}/(L+T_{\mathrm{pass}})

**Unit** — losses per transfer

**Denominator** — Use only turnovers linked to attempted transfers. | T_{\mathrm{pass}}/(L+T_{\mathrm{pass}})

**Assumption** — collapse repeated vendor events must hold

**Benchmark** — box turnovers

**Falsifier** — Each loss of control has one turnover identity even if two vendor events describe the foul and turnover.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals

## M064 · Assist-to-turnover

How does assist-to-turnover vary within turnover?

Undefined at zero turnovers. Show counts instead of infinite rankings.

**Formula** — AST/T

**Unit** — ratio

**Denominator** — Undefined at zero turnovers. Show counts instead of infinite rankings. | AST/T

**Assumption** — collapse repeated vendor events must hold

**Benchmark** — box turnovers

**Falsifier** — Each loss of control has one turnover identity even if two vendor events describe the foul and turnover.

**Blocker** — verify denominator and event linkage

**Next test** — First verify denominator and event linkage, then reconcile source totals
