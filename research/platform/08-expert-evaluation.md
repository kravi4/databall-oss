# 08 · Evaluate the investigation

## Sampling and review

Cross team identity, player role, offense, defense, matchup, adjustment, lineup, development, acquisition, decisions, film and cross-era questions with data availability. Hold out games, series, creators, shared clips and close paraphrases as connected groups. Register a locked question before retrieval. Run two arms. In reconstruction the agent receives a redacted claim and must locate evidence. In discovery it receives the original basketball question only. Flag likely knowledge of the video from pretraining. A correct disagreement earns a verification success and remains distinct from reproducing the reference statement.

Have basketball and statistical reviewers independently label truth status, necessary evidence, acceptable alternative answers and ambiguity before reading the system output. Resolve disagreement with a third reviewer. Separate factual errors, faulty reasoning, unsupported certainty, abstentions, legitimate disagreement and original verified insights. Unknowns must be counted. Report both conditional precision and a conservative version treating unverifiable assertions as failures. Require a support witness for every unqualified numerical claim and hard failure for invented citations or unauthorized media.

## Scoring

Claim recall divides recovered supported reference claims by eligible reference claims. Precision divides verified generated claims by verifiable generated claims. Match paraphrases at most once using a blinded adjudicated equivalence map. If 8 of 12 eligible claims are recovered and 9 of 10 verifiable generated claims are correct among 13 total, recall is .667, conditional precision .9 and conservative precision .692. Report fabricated numbers per response and mean absolute error by unit. A rate with a wrong denominator fails even if the number is close.

For retrieval, report relevant results among k, proportion of the eligible inventory retrieved, reciprocal first relevant rank and discounted graded gain divided by ideal gain. Use relevance 0, 1 or 2 and discount rank r by log base two of r+1. Include irrelevant and duplicate clips, alignment error, participant correctness, and success finding a predeclared contradiction. Test whether removing a citation breaks support and whether a substituted nearby event is rejected. Evaluate citation entailment separately from topicality [CITE].

$$ B=n^{-1}\sum_i(p_i-y_i)^2,\qquad C(t)=P(p\ge t),\quad R(t)=E[L\mid p\ge t]. $$

Score binary claims using Brier and clipped log loss with declared epsilon. A confident .9 claim that is wrong contributes .81 Brier. Plot observed rates by confidence with counts and cluster intervals. Vary bin widths, report slope and intercept. Display selective risk at common coverage with the abstention rate for unsupported questions. Never reward an empty answer with perfect precision. Score novelty only after fact checking against prior evidence and the blinded reference.

## Human preference

Randomize answer order and equalize length, source access and rendering. Grade tactical correctness, statistical validity, specificity, practical usefulness, uncertainty, clarity, counterarguments and reproducibility separately on anchored scales from 1 (unsupported) to 5 (correct, traceable and decision-relevant). Collect ties. With response A always coded by identity rather than display order,

$$ P(A\succ B)=\mathrm{logit}^{-1}(\theta_A-\theta_B+\delta s+u_r s+v_{r,A}-v_{r,B}). $$

Here s is signed first-position assignment and r the reviewer. Center system utilities and regularize reviewer tastes. A common reviewer intercept cancels in a paired utility difference. Require a connected comparison graph. Compare an ordinal model with reviewer severity for absolute ratings. Estimate paired intervals by question cluster and reviewer, and examine disagreement by expertise. A preferred but unsupported answer cannot pass the evidence gate.

## Competitors and decisions

Freeze the same eligible inputs and query budgets per contrast. Evaluate box only, advanced aggregates, adjusted impact, incumbent Databall, structured inputs without custom measures, custom measures without space, space without history, full minus counterexample retrieval, full minus confidence controls, full stack and independent analysts. Unsafe ablations run only in a sealed future test. Compare accuracy, tactical detail, error severity, retrieval, review time and utility jointly. Publish access asymmetries.

Propose a five percentage point gain in supported-claim recall at matched question coverage, with at most two points loss in verified precision and no fabricated reference or media breach. These planning thresholds require independent approval and adequate power. Do not collapse the scorecard. Compare the frontier across five plausible reviewer weight profiles. A rank reversal under weights must be reported.
