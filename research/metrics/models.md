# Mathematical specification

[Design](README.md) · [Metric cards](dictionary.md) · [Evaluation](validation.md)

The cards define numerators, opportunities and falsifiers. This chapter fixes common operators so that a change to one definition propagates to every dependent estimate. All numerical illustrations below are synthetic. Time thresholds and margins are proposed design choices to freeze before evaluation.

## Common population, value and clock

Index game $g$, side $b$, possession $p$, time $t$, acting player $i$, beneficiary $j$, defense $d$, action $a$ and observed history $s_t$. Use offense-positive points unless the card says saved. Keep possessions intact across offensive rebounds. Record $Y_p$ as live points including attributable free throws. Report administrative points on a separate ledger. For risk, use a two-possession cycle $Z_p=Y_p-Y_{p+1}$ with the next opponent possession, ending the horizon at the period boundary. The next term is zero if the period ends before opponent control. Flag boundary cases and rerun without them. D02 conditions on an actual next possession. Overlapping cycles are dependent. Do not add cycle values to possession totals.

Use the previous 20 team games for trailing snapshots, with 10, 40 and season-to-date sensitivity. Publish full-season descriptive estimates separately. A rate uses pooled opportunities $\sum w_n y_n/\sum w_n e_n$ with exposure $e_n$ and unit weights unless the card specifies standardization. A probability uses one trial per eligible opportunity. Exposures are nonnegative. No denominator means unavailable. Fractions lie in [0,1], probability differences in [−1,1], counts and durations are nonnegative, signed point contrasts can have either sign. Higher denotes favorable conditional on stated costs. Context metrics have no ranking direction.

For exposition let $X$ contain pre-decision score, clock, period, location, home, rest, competition, prior strength, lineups, roles and era. For pregame predictions integrate over uncertain lineups using pregame information. Never condition on a subsequent rotation, made shot or eventual usage when estimating a total association. Restrict downstream variables to explicitly conditional estimands such as B03.

### Shared estimation

For Bernoulli, categorical, count and continuous responses use logit, softmax, log with exposure offset and identity respectively. For category $k$ and $X\in\mathbb R^{n\times d}$ set

$$
\eta_{nk}=X_n\beta_k+Z_n u_k,\qquad
\widehat\Theta=\arg\min_\Theta
-\sum_n w_n\log p(y_n\mid\eta_n)
+\frac12\sum_h\|\Theta_h\|_2^2/\tau_h^2 .
$$

Here $Z$ is the sparse player, team or interaction design. One reference class has zero logits. Use unpenalized intercepts, centered random effects and Gaussian group priors. For continuous fits start with squared loss and compare robust Student-t residuals. Check count overdispersion and compare negative binomial with variance $\mu+\alpha\mu^2$. Fit p(made) rather than a Gaussian accuracy. Model nonnegative points by category 0,1,2,3,4+ with a separate conditional tail mean when needed.

For canonical GLMs the score equation is $X^\top W(y-\mu)=\Lambda\beta$ after including penalized columns. Standardize on training only, remove constants and flag missingness. Tune prior SD in {0.05, 0.2, 1, 5} on standardized scores inside older folds. Use sparse penalized IRLS or L-BFGS with log-sum-exp, gradient infinity norm below $10^{-5}$ and at most 500 iterations. Report separation, boundary parameters, conditioning and fallback to pooled model if convergence fails. Never invert a dense player-pair matrix. Report approximate Laplace draws from the penalized Hessian separately from blocked refit intervals. Propagate first-stage estimation through every downstream bootstrap.

## A · Who created the advantage?

A01 and A02 are low-cost checks. Let $c_i$ be credited assists on the five-player unit and $p_i=c_i/\sum c_j$. With natural logarithms,

$$
H(p)=-\sum_{i:p_i>0} p_i\log p_i,\qquad N_{\rm eff}=\exp H(p).
$$

A 50/25/25 split gives 2.83 effective passers. Five equal shares give 5. Zero assisted makes yields missing A01 and zero A02 if there are classified makes. Show denominators and a split-sample bias check. An assist can only occur on a make, so neither quantity establishes total creation.

For A03–12, represent a play as a time-indexed graph on ten players plus ball. Directed edges identify actor, target, action, start, end and confidence. Treat simultaneous actions within 100 ms as a bundle. Use a screen opportunity when an attacker enters the defender's path within 1.5 m, allowing slips and unsuccessful attempts. This is a candidate detector. Require human labels for screen, brush, incidental proximity, switch and no-switch. Identify weak side opposite ball laterally with a 1 m central ambiguity band. Distances assume validated court transforms. Exclude undefined sides.

Fit prefix-only expected remaining points $V(s)=E[Y_{\rm remaining}\mid s]$ by cross-fitted terminal return regression. Stop at loss of possession, set terminal continuation to zero and count immediate rewards once. A time partition yields

$$
\delta_t=r_t+V(s_{t+1})-V(s_t),\quad
\sum_t\delta_t=Y_p-V(s_0).
$$

This identity is accounting. A defender's slip or a lucky make can change value without deliberate creation. Keep pre-release opportunity value and realization residual separate. Use a role- and clock-matched neutral value $V_0$ to define positive advantage $[V-V_0]_+$. Weak-side option value is the best supported weak-side catch-and-continue value above reset floored at zero. A11 compares release to first controlled touch. If value rises from 0.12 to 0.19 the receiver preserved 0.12 and added 0.07. If it falls to 0.04 the retained fraction is one third.

For A04–06 and A10 define $v(S)$ as expected return when players in coalition $S$ use their modeled observed policies and others use feasible role-matched replacements. Resimulate the ball and defense jointly. Never delete a player, hold the defense fixed after a changed screen or reveal a later outcome. For five attackers and consistent interventions compute the 32 coalition means using common random draws and

$$
\phi_i=\sum_{S\subseteq N\setminus\{i\}}
\frac{|S|!(4-|S|)!}{5!}[v(S\cup\{i\})-v(S)] .
$$

A permutation puts exactly $S$ before $i$ with the displayed weight. Telescoping the marginal changes gives $\sum_i\phi_i=v(N)-v(\varnothing)$. A 1.28 versus 1.02 play has 0.26 incremental points to allocate. If a key coalition is infeasible, report the bundle only. Complexity is $32BT$ transition evaluations per play for $B$ draws and $T$ steps. Start at 256 paired draws, double until Monte Carlo SE ≤0.01 points or 4096 draws. Flag unresolved estimates. A10 normalizes $\sum_p[\phi_{ip}]_+$ for each player. Report net credit and the unallocated baseline alongside.

For A06 compare dynamic policies at the first screen. Under the second-screen policy, screen again only if control and feasibility remain, otherwise follow the common continuation. Count turnovers before eligibility in both arms. A07 prices the new matchup from an earlier matchup model with player and role shrinkage. A08 uses distinct triggers defined by assignment changes, drive entries or screen contact. Count each defender once per trigger, merging same-type events within 0.4 s. Compare 0.2 and 0.8 s. A09–12 require tracking all opportunities, including the pass that failed.

## B · Whose production changed?

Build one row for each eligible beneficiary on each possession. Define $T_i$ as partner presence. Compare adding $i$ against the observed mix of eligible same-role substitutes on the same team. Match on the other three teammates where possible, never fix the identity of the displaced player in both arms. Report unsupported exact lineup contrasts. Estimate

$$
\Delta_{ij}=\frac{\sum_{n\in\mathcal O} w_n[m_j(1,X_n)-m_j(0,X_n)]}{\sum_{n\in\mathcal O}w_n},
\quad w_n=\hat e_n(1-\hat e_n),\quad
\hat e_n=P(T_i=1\mid X_n).
$$

Use $\mathcal O$ with propensity in [0.1,0.9] and both observed arms. This targets overlap, not all minutes. B03 is conditional on shooting. B01 includes zeros for every eligible possession. A player scoring 24 versus 20 per 100 has B01 +4 and B07 0.167. The relative measure depends on the reference. It does not mean 16.7% of his points were caused by his teammate.

A joint multilevel response for beneficiary $j$ has predictor

$$
\eta_{pj}=X_p\beta+a_j+\sum_{k\in O_p\setminus j}(b_k+\gamma_{kj})
+\sum_{\ell\in D_p}d_\ell+u_{\rm team,year}+v_{\rm role,year}.
$$

Use actual IDs for forecasts and turnover counts. For standardized contrasts integrate over the replacement distribution rather than setting a lineup to four players. Center player effects by exposure and residualize pair columns against additive columns on training folds. Constrain weighted row and column means of interaction effects to zero within estimable connected components. Report component rank and collinearity. A fixed duo with no time apart gets no isolated effect. Compare ridge with $\gamma_{ij}=u_i^\top v_j+\epsilon_{ij}$, ranks 2,4,8, alternating ridge updates and five seeded starts. Only the product is interpretable. A new pair gets a predictive prior with broad uncertainty and no observed edge. Sparse rank-$r$ evaluation costs order $nr$ for fixed-sized lineups.

B08 uses the same reference games and both directions. B09 treats each supported beneficiary equally. B10 conditions on breakdowns, so also report per-possession rescue attempts. B11 requires measured coverage with the threat present. For B12 pool a defense-by-partner interaction, form a leave-defense-out reference, keep recipient weights fixed and require both exposure arms by defense. If the star never sits in comparable situations, abstain. Compare B12 with C10 before describing attention. Analyze possible selection by rotations, injury, garbage time and matchup targeting.

## C · Where did the attempts go?

Use three separate laws. The attempt law conditions on an attempt, the first-resolution law includes empty possessions and the total law includes rebounds, free throws and every attempt. A turnover cannot be a zero-point shot.

Define zones in attacking basket coordinates. Use distance ≤4 feet on twos as a close proxy, then other twos inside 14 feet, remaining twos, corner threes within 14 feet longitudinally of baseline, other threes and heaves ≥40 feet. Apply heave rule first for threes. Validate against court boundaries and vary thresholds. Use recorded point value, flag geometric conflicts, quarantine invalid positions and preserve unknown mass. A close shot need not be a restricted-area attempt.

For the same target lineup and clock distribution fit a first-stage shooter softmax over active attackers and a conditional zone softmax given shooter. Include offensive prior shares, season, opponent strength and shrunk defender effects. For $p_0$ marginalize over other eligible defenses with fixed season weights. For $p_D$ condition on defense D. Both are normalized on identical categories. Compare to observed counts, keeping held-out residuals. If using realized opportunities, label the product retrospective. Price each shot using a frozen prior $\mu_{iz}=v_z P(\mathrm{make}\mid i,z,X)$, with role shrinkage, $v_z$ equal to 2 or 3 and no focal defense or realized contest in the price.

$$
JS(p,q)=\tfrac12\sum_x p_x\log(p_x/m_x)+\tfrac12\sum_x q_x\log(q_x/m_x),
\quad m=(p+q)/2.
$$

Omit zero terms. Bounds are 0 and $\log 2$. To derive C02–04 add and subtract $p_D(i)p_0(z\mid i)$ in the joint difference. With $\mu_{0i}=\sum_z p_0(z\mid i)\mu_{iz}$,

$$
C04=100\sum_i(p_{0i}-p_{Di})\mu_{0i}
+100\sum_{i,z}p_{Di}(p_0(z\mid i)-p_D(z\mid i))\mu_{iz}.
$$

The first part is shooter mix, the second is within-shooter zones. If 10 of 100 attempts shift from a 1.20 option to a 0.96 option, expected savings are 2.4 points per 100 attempts. Actual hot shooting can reverse the score. Compare reversed order and the average of both allocations. For C07 use first field shot, standalone shooting trip, turnover, period expiration or unresolved. Group and-ones into the shot. Publish unresolved frequency. For C11 the expected total is the sum of marked shot counts times conditional values plus expected live free throw points, including repeat attempts. Compare with a direct return model. Do not sum mutually overlapping mechanisms.

For C08–12 annotate a trigger before observing the help response. A committed helper transfers primary responsibility or materially blocks the lane while leaving their assignment. Grade show-and-recover, shade, switch, full help and stay separately. Start with sustained commitment ≥0.25 s and high-value attempt ≥1.20 frozen points. Report a threshold sweep. A rotating replacement may restore assignments. Reviewers must see all affected players. Correct staying home can register as active defensive value.

## D · Which risks are worth taking?

Compare returns over identical horizons. A risky pass yields a live loss with probability 0.10, dead loss with probability 0.04 and retained control otherwise. Suppose conditional net cycle returns are −1.40, −1.00 and +0.30. Then expected return is $0.86(0.30)-0.10(1.40)-0.04(1.00)=0.078$. A safer pass with probabilities 0.04, 0.03 and continuation +0.16 gives 0.0628. The modeled premium is 0.0152 points. An increase of 0.152 points in live-loss cost for the risky pass alone removes the gain. A single completion cannot validate this distinction.

Define the action set at each cue as pass to a specified teammate, drive left or right, shoot, hold or reset, plus relevant off-ball and defensive options in separate role strata. Candidate timing grid is 0.25 s through 1.5 s, truncated by clock and control. Start timing at the first jointly plausible window, require two independent feasibility grades and retain uncertainty for contested labels. Use reachability, passing lane obstruction, body orientation, ball control and time to release. A broadcast view cannot establish what the player saw. Rate unknown separately. Include actual failed actions and no action. If the actual action was missed by the detector count a detection failure before restricting value comparisons.

Let $b(a\mid s)$ be the historical choice probability, $\pi$ a comparison policy and $m(s,a)$ the expected return given an observed choice. Fit multinomial propensities with infeasible logits masked. Fit a competing-outcome model for live loss, dead loss, retained play and terminal shot or trip. Weight each by its conditional cycle return. Never subtract transition cost twice. Use $Q_{\rm def}=-Q_{\rm offense}$ with identical horizon. For execution-standardized comparisons integrate over the same role-specific execution distribution for the focal actor while preserving recipient talent. For player-specific utility integrate their own execution distribution. Show both and identify skills that make alternatives feasible in only one version.

$$
Q(s,a)=\sum_k P(k\mid s,a) E[Z\mid k,s,a],\qquad
a_{\rm safe}=\arg\min_{a\in\mathcal A_s}P(\mathrm{loss}\mid s,a).
$$

Resolve safety ties using higher training-estimated return then immutable action order. Require at least 0.02 absolute extra turnover probability for D05. A decision with no riskier supported action is unavailable. D06 is regret within supported options. Split action selection and scoring across independent training folds, report signed evaluation gaps and a latent nonnegative regret distribution. Do not truncate negative evaluation noise to manufacture precision. D07 peers use earlier players in equivalent role and clock strata with the focal player excluded. D10 captures subsequent luck and teammate effects. Add a blinded catchability or release grade before attributing execution.

D08 assigns event time to the first relevant response and infinity to a missed window. Use $E[\min(T,1.5)]=\int_0^{1.5}P(T>u)du$. Distinguish loss of visibility from observed expiry. Censor visibility loss and weight by inverse conditional probability of continued observation only under credible conditional independence. Provide bounds assigning ambiguous responses earliest or latest. D12 compares dynamic policies from onset including the chance of losing control while waiting. Conditioning on survival until the late pass would favor delay.

### When can an analyst describe an alternative?

For a fixed policy use cross-fitted augmented weighting on supported contexts

$$
\widehat V(\pi)=\frac1n\sum_n\left[
\sum_a\pi(a\mid s_n)\hat m(s_n,a)+
\frac{\pi(a_n\mid s_n)}{\hat b(a_n\mid s_n)}
(Z_n-\hat m(s_n,a_n))\right].
$$

Conditional expectation of the residual correction equals $\sum_a\pi(a\mid s)(m-\hat m)$ with correct propensities. With correct regression the correction has mean zero. Neither property fixes omitted play calls, missing alternatives or confounding by injury. Interpret causally only with consistency of the action and continuation, positivity, conditional exchangeability and no uncontrolled interference beyond the modeled joint court and horizon. Condition on pre-action history. Model teammate and opponent responses jointly. Include sensitivity to previous possession effects. Otherwise describe a scenario.

Require historical propensity ≥0.05 for each evaluated option, report unsupported policy mass and effective size, compare 0.02 and 0.10 and clipping at weights 10 and 20. Never redistribute unsupported mass silently. For dynamic effects use backward regression $Q_t=E[r_t+\sum_a\pi_{t+1}Q_{t+1}\mid s_t,a_t]$ with zero terminal future value and sequential overlap checks. Report disagreement with one-step values, held-out transition calibration and error growth by horizon. Stop when the scenario exits support. An unobserved option has no factual label. Even perfect factual prediction cannot identify its return without assumptions.

## E · Can a player adapt?

Form opponent styles from rolling prior three rate, close frequency, turnover, offensive rebound rate and pace. Fit standardized features and four k-means centers on earlier training seasons only with 20 seeded starts. Match centers across folds by centroid distance and show continuous-feature sensitivity. These are statistical styles, never inferred coverages. For E01 let $\theta_{ik}$ be the partially pooled expected player scoring rate in style $k$. For each posterior draw compute $\bar\theta_i-\lambda\sqrt{\sum_k(\theta_{ik}-\bar\theta_i)^2/K}$. Require at least three supported styles and the same style set for comparisons. Report uncertainty separately from style dispersion. E02 retains the vector.

For E03–04 estimate

$$
y_{igk}=\alpha_i+b_{\rm opponent}+u_{\rm season}
+(\beta+\beta_i)\log_2 k+X_{igk}\gamma+\epsilon_{igk}.
$$

E03 uses team instead of player and meeting count within season. E04 resets exposure count by player, opposing team, game and annotated scheme, with difficulty and clock controls. Include game effects in the within-game specification. Require at least two exposures for a slope, publish singletons, compare persistent series with all situations and model whether the opponent repeats the tactic after success. For 0.12, 0.09 and 0.06 regret at exposures 1, 2 and 4, E04 is +0.03 points per doubling. A schedule trend or opponent abandoning poor tactics can mimic improvement. E08 compares against matched players with a first error of equal severity. Account for the probability of another observed cue.

E05–07 require triggers identifiable without seeing the outcome. Code onset from an independent cue panel. For anticipation sample non-trigger opportunities from the same role and formation. Include true and false alarms, misses and correct rejections. E09 changes role only after a dated assignment change and compares like opportunity strata. E10 grades five joint responsibilities once and allows multiple valid switch patterns. E11 profiles are prior top-quartile B09 versus top-quartile direct scoring with below-median B09. Report overlap, alternate definitions and ambiguous strategies. A response difference is descriptive even when it resembles a coaching adjustment.

### E12 · A behavior profile with uncertainty

Use four separately anchored domains initially. Recognition uses cue-appropriate responses, timing uses window utilization, anticipation uses appropriate early responses including non-triggers, and coordination uses individual assignment adherence. Keep adaptability slopes separate until independently replicated. No grade for intent, vision outside camera view, communication inferred from silence or mental capacity. Do not turn model-generated Q rankings into gold labels.

For opportunity $n$, player $i$, item type $h$, domain $d$ and reviewer $r$ model binary judgment $Y_{nir}$ with

$$
\operatorname{logit}P(Y_{nir}=1)=
a_h\theta_{id}-b_h+c_r+X_n\beta+u_g+v_n .
$$

The shared $v_n$ accounts for raters grading the same opportunity. Use positive discrimination $a_h$ with $\log a_h\sim N(0,0.3^2)$, $b_h\sim N(0,1)$, zero-centered reviewer severity, game and item random intercepts with half-normal(0.5) scale priors. Use latent mean zero and unit variance per domain in reference training roles, LKJ(2) correlation prior and common anchor items across groups. Fit four independent Hamiltonian chains, 1,000 warmup and 1,000 retained each. Require split R-hat <1.01, bulk and tail ESS ≥400 and zero unresolved divergences. Otherwise simplify and withhold scores. No connected reviewer-item overlap means no cross-group comparison.

Test item difficulty and discrimination shifts by role, era and source, inspect local residual dependence, compare independent and correlated domains and a one-factor alternative. If common anchors fail, report within-stratum behavior rates. Show posterior intervals and probability above a prespecified reference, never a universal IQ number. Roles create different opportunities. Validate on new games with other reviewers while integrating unseen item effects.

## Combining measurements without counting the same basket twice

Use one accounting ledger, one explanatory layer and one scenario layer. Direct team output equals the sum of credited live points. A counterfactual team contrast may be partitioned into focal and other scorers under the **same** substitution, context and horizon. B01 edges have different comparison populations and generally cannot be summed. Spatial distortion is a mediator that can explain those scoring changes. Adding it to the changes would duplicate value. A shot's quality, a screener's credit and the shooter's points are different views of one sequence. Publish the residual reconciliation, including negative contributions, before any additive chart.
