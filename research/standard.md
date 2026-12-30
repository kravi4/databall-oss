# Databall empirical research standard

Use this standard for each empirical research phase. Apply it to the question being studied. Record exclusions and explain why a method or comparison is inapplicable.

## Decision and evidence

State which basketball decision could change, the unit, target population, information set, estimand, comparator, forecast horizon, loss and practical improvement margin. Record the design and test families before looking at evaluation outcomes. Label any retrospective choices. Verify the catalog and frozen releases. Separate observed facts, reconstructed records, proxy labels, assumptions and hypothetical scenarios.

Default to all 12 historical seasons ending 2015–2026. Report development, evaluation and cold-start years separately. Audit full history, strict history, strict outcome subsets and veteran acquisitions by mechanism where supported. Include counts, attrition, missingness, repaired games, join cardinality and overlap. Use point-in-time identifiers, training-only transformations and label availability strictly before prediction. Test time boundaries and repeated players, teams and packages. A completed trade reveals only the selected destination.

## Mathematical specification

For every metric give intuition, a concrete basketball example, notation, domains, units, dimensions, support, transformations and expected direction. Derive the estimand from the data-generating assumptions, then the likelihood or estimating equations, objective, priors, regularization, optimization and prediction. Explain identifiability, confounding, selection, measurement error, dependence, cold starts, numerical stability and complexity. State causal assumptions and diagnostics where relevant. Include pseudocode, worked calculations, invariants, synthetic recovery tests and negative controls. Explain what the data cannot resolve.

## Validation and decisions

Compare each metric alone, incrementally over the incumbent, jointly and by removal. Include simple baselines, frozen V1–V6, V7 and subsequent relevant releases, and current best eligible models. Label reconstructed refits separately. Match cases, clocks, exposure weights and outcomes. Show unmatched support and retained-control fallbacks. Select hyperparameters and past winners inside earlier closed folds. Keep exploratory and confirmatory evidence separate.

For continuous outcomes report weighted RMSE = sqrt(sum_i w_i (y_i - f_i)^2 / sum_i w_i), signed paired loss change L_new - L_control and relative gain 1 - L_new/L_control when defined. Show denominators, annual effects, heterogeneity and practical units. Choose proper scores for other outcomes. Evaluate predictive distributions with CRPS, Brier or log loss where applicable, calibration, interval coverage, width and tail behavior. For decisions show feasibility, utility, abstention and sensitivity to costs. Distinguish selection on completed deals from causal policy value.

Specify uncertainty at the independent sampling unit, paired block resampling, confidence intervals, effective sample size, power or detectable effects, multiplicity family and adjusted evidence. Check attainable significance before analysis. With nine independent nonzero season differences the minimum two-sided exact sign-flip p is 2/2^9. Holm across 63 contrasts cannot reject at 5% under that design. Retain historical comparisons, document dependence assumptions and predefine focused future tests. Avoid shrinking the family after seeing outcomes. Publish null results, failures, ablations, subgroup harms and what evidence would reverse the decision. Preserve incumbents unless the evidence and authorized deployment process support a change.

## Reproducibility and working paper

Save immutable versioned plans, code revision and local changes, data hashes, seeds, environment, model states, case-level predictions, aggregate results, tests and reproduction commands. Reconcile manuscript numbers against frozen artifacts. Keep case records private.

For every completed study produce an arXiv-style empirical ML working paper in LaTeX with abstract, contributions, verified related work, provenance, sample flow, definitions, derivations, algorithms, validation, calibration, uncertainty, figures, tables, ablations, adverse results, limitations, ethical considerations, conclusions and technical appendices. Generate exhibits from saved results. Include exact population counts, baselines, uncertainties and decision consequences. Never invent citations, authorship, peer review or an arXiv identifier.

Follow papers/README.md. Create a new numbered study, register its evidence builder, prepare PaperOrchestra materials, compile standalone LaTeX and source ZIP in a clean directory, inspect PDF text, layout and citations, verify hashes, and refresh the searchable index, versioned archive and research decision log. Record what to reuse, what failed and the next prospective test. Distinguish local PDF validation from external agent writing. Keep paid services, external submission, pushes and deployments outside the default workflow.
