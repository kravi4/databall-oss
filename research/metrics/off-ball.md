# Off-ball

[All families](catalog.md) · [Evidence guide](README.md)

Design records only. A metric's presence here does not establish validation or implementation.

## M089 · Team width

How does team width vary within visible frame?

Horizontal span among five offensive players on valid frames.

**Formula** — E[\max x_i-\min x_i]

**Unit** — feet

**Denominator** — Horizontal span among five offensive players on valid frames. | E[\max x_i-\min x_i]

**Assumption** — translate and reflect a synthetic court must hold

**Benchmark** — nearest-player distance

**Falsifier** — Nearest-defender separation is affected by tactics and player reputation. Do not equate it with causal gravity.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M090 · Team depth

How does team depth vary within visible frame?

Longitudinal span measured with the same phase definition.

**Formula** — E[\max y_i-\min y_i]

**Unit** — feet

**Denominator** — Longitudinal span measured with the same phase definition. | E[\max y_i-\min y_i]

**Assumption** — translate and reflect a synthetic court must hold

**Benchmark** — nearest-player distance

**Falsifier** — Nearest-defender separation is affected by tactics and player reputation. Do not equate it with causal gravity.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M091 · Convex hull area

How does convex hull area vary within visible frame?

Use five positions. Handle collinear positions as zero area.

**Formula** — E[{\rm area}({\rm hull}(O))]

**Unit** — square feet

**Denominator** — Use five positions. Handle collinear positions as zero area. | E[{\rm area}({\rm hull}(O))]

**Assumption** — translate and reflect a synthetic court must hold

**Benchmark** — nearest-player distance

**Falsifier** — Nearest-defender separation is affected by tactics and player reputation. Do not equate it with causal gravity.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M092 · Off-ball clearance

How does off-ball clearance vary within visible frame?

Nearest opponent for a focal player without possession.

**Formula** — E[\min_j d(i,j)\mid offball]

**Unit** — feet

**Denominator** — Nearest opponent for a focal player without possession. | E[\min_j d(i,j)\mid offball]

**Assumption** — translate and reflect a synthetic court must hold

**Benchmark** — nearest-player distance

**Falsifier** — Nearest-defender separation is affected by tactics and player reputation. Do not equate it with causal gravity.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M093 · Paint occupancy

How does paint occupancy vary within visible frame?

Use documented lane polygon and exclude the ball handler.

**Formula** — E[N_{\mathrm{paint},\mathrm{offball}}]

**Unit** — players

**Denominator** — Use documented lane polygon and exclude the ball handler. | E[N_{\mathrm{paint},\mathrm{offball}}]

**Assumption** — translate and reflect a synthetic court must hold

**Benchmark** — nearest-player distance

**Falsifier** — Nearest-defender separation is affected by tactics and player reputation. Do not equate it with causal gravity.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M094 · Extra attention

How does extra attention vary within visible frame?

Subtract expected attention from situation, court location and ball state.

**Formula** — E[N_{\mathrm{def},\le6ft}-\hat N]

**Unit** — defenders

**Denominator** — Subtract expected attention from situation, court location and ball state. | E[N_{\mathrm{def},\le6ft}-\hat N]

**Assumption** — translate and reflect a synthetic court must hold

**Benchmark** — nearest-player distance

**Falsifier** — Nearest-defender separation is affected by tactics and player reputation. Do not equate it with causal gravity.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M095 · Help draw

How does help draw vary within visible frame?

Multiple defenders commit within a frozen time and distance rule.

**Formula** — J_{twoDef}/J_{\mathrm{drive}}

**Unit** — share

**Denominator** — Multiple defenders commit within a frozen time and distance rule. | J_{twoDef}/J_{\mathrm{drive}}

**Assumption** — translate and reflect a synthetic court must hold

**Benchmark** — nearest-player distance

**Falsifier** — Nearest-defender separation is affected by tactics and player reputation. Do not equate it with causal gravity.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## M096 · Teammate opening

How does teammate opening vary within visible frame?

Change in receiver clearance from pass release to catch on linked passes.

**Formula** — E[\Delta d_{\mathrm{receiver}}\mid pass]

**Unit** — feet

**Denominator** — Change in receiver clearance from pass release to catch on linked passes. | E[\Delta d_{\mathrm{receiver}}\mid pass]

**Assumption** — translate and reflect a synthetic court must hold

**Benchmark** — nearest-player distance

**Falsifier** — Nearest-defender separation is affected by tactics and player reputation. Do not equate it with causal gravity.

**Blocker** — verified synchronized tracks and complete visibility

**Next test** — First verify verified synchronized tracks and complete visibility, then blind timing and participant agreement

## X10 · Passing lane reserve

How much time is left to complete the pass?

Move the defender toward an interception and require lower reserve.

**Formula** — mean minimum defender arrival time minus ball arrival at matched path point

**Unit** — seconds

**Denominator** — visible feasible passing lanes

**Assumption** — translate and reflect a synthetic court must hold

**Benchmark** — nearest-player distance

**Falsifier** — Move the defender toward an interception and require lower reserve.

**Blocker** — verified synchronized tracks and complete visibility / independent labels and feasible set

**Next test** — First verify verified synchronized tracks and complete visibility / independent labels and feasible set, then blind timing and participant agreement
