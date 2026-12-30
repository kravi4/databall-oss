# Coaching

[All families](catalog.md) · [Evidence guide](README.md)

Design records only. A metric's presence here does not establish validation or implementation.

## M249 · Franchise deviation

How does franchise deviation vary within staff spell?

Franchise-level residual after prior talent adjustment.

**Formula** — u_T

**Unit** — points per 100

**Denominator** — Franchise-level residual after prior talent adjustment. | u_T

**Assumption** — shift staff dates to placebo breaks must hold

**Benchmark** — team-season effect

**Falsifier** — Unseen regimes revert to their estimable parent. Remove the largest trade and repeat. Report confounding when staff never separate.

**Blocker** — verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors

## M250 · Coach deviation

How does coach deviation vary within staff spell?

Crossed coach effect if supported.

**Formula** — v_c

**Unit** — points per 100

**Denominator** — Crossed coach effect if supported. | v_c

**Assumption** — shift staff dates to placebo breaks must hold

**Benchmark** — team-season effect

**Falsifier** — Unseen regimes revert to their estimable parent. Remove the largest trade and repeat. Report confounding when staff never separate.

**Blocker** — verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors

## M251 · Executive deviation

How does executive deviation vary within staff spell?

Use only verified decision leadership.

**Formula** — w_f

**Unit** — points per 100

**Denominator** — Use only verified decision leadership. | w_f

**Assumption** — shift staff dates to placebo breaks must hold

**Benchmark** — team-season effect

**Falsifier** — Unseen regimes revert to their estimable parent. Remove the largest trade and repeat. Report confounding when staff never separate.

**Blocker** — verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors

## M252 · Joint regime deviation

How does joint regime deviation vary within staff spell?

Residual specific to the observed combination.

**Formula** — r_{Tcf}

**Unit** — points per 100

**Denominator** — Residual specific to the observed combination. | r_{Tcf}

**Assumption** — shift staff dates to placebo breaks must hold

**Benchmark** — team-season effect

**Falsifier** — Unseen regimes revert to their estimable parent. Remove the largest trade and repeat. Report confounding when staff never separate.

**Blocker** — verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors

## M253 · Regime prediction

How does regime prediction vary within staff spell?

Joint posterior mean from one fitted model.

**Formula** — u_T+v_c+w_f+r_{Tcf}

**Unit** — points per 100

**Denominator** — Joint posterior mean from one fitted model. | u_T+v_c+w_f+r_{Tcf}

**Assumption** — shift staff dates to placebo breaks must hold

**Benchmark** — team-season effect

**Falsifier** — Unseen regimes revert to their estimable parent. Remove the largest trade and repeat. Report confounding when staff never separate.

**Blocker** — verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors

## M254 · Prior dependence

How does prior dependence vary within staff spell?

Balanced Gaussian diagnostic with residual and between-group variances.

**Formula** — \sigma^2/(\sigma^2+n\tau^2)

**Unit** — fraction

**Denominator** — Balanced Gaussian diagnostic with residual and between-group variances. | \sigma^2/(\sigma^2+n\tau^2)

**Assumption** — shift staff dates to placebo breaks must hold

**Benchmark** — team-season effect

**Falsifier** — Unseen regimes revert to their estimable parent. Remove the largest trade and repeat. Report confounding when staff never separate.

**Blocker** — verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors

## M255 · Regime history

How does regime history vary within staff spell?

Time since known joint spell began.

**Formula** — t-t_{\mathrm{start}}

**Unit** — days

**Denominator** — Time since known joint spell began. | t-t_{\mathrm{start}}

**Assumption** — shift staff dates to placebo breaks must hold

**Benchmark** — team-season effect

**Falsifier** — Unseen regimes revert to their estimable parent. Remove the largest trade and repeat. Report confounding when staff never separate.

**Blocker** — verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors

## M256 · Turnover sensitivity

How does turnover sensitivity vary within staff spell?

Compare adjusted errors after change and during continuity.

**Formula** — L_{\mathrm{new}}-L_{\mathrm{stable}}

**Unit** — loss units

**Denominator** — Compare adjusted errors after change and during continuity. | L_{\mathrm{new}}-L_{\mathrm{stable}}

**Assumption** — shift staff dates to placebo breaks must hold

**Benchmark** — team-season effect

**Falsifier** — Unseen regimes revert to their estimable parent. Remove the largest trade and repeat. Report confounding when staff never separate.

**Blocker** — verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set

**Next test** — First verify verified staff spell dates / locked paired forecasts or defensible joint draws / dated leg identity and opportunity set, then reverse direction and remove singleton donors
