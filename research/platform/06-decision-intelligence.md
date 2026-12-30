# 06 · Grade the option before the result

## Feasible options

Freeze the information set at the player's decision time. An on-ball choice may be a shot, a pass to a specific teammate, a drive into a defined corridor, or a reset. An off-ball player may screen, cut, relocate or stay. Construct options from ball control, time, reach, interception reserve, sightline, orientation, legal status and independently coded tactical constraints. An open teammate behind the handler is not automatically an available read. If the film cannot distinguish feasible sets carry multiple sets into the interval. Require exhaustive failures, missed windows and possessions without a decision.

For state s and action a, Q is expected subsequent return over a fixed horizon with a declared downstream policy. A fitted value conditional on actual action is initially associational. With baseline role policy p and chosen action c define

$$ R=\max_{a\in A(s)}Q_a-Q_c,\qquad D=Q_c-\sum_a p_aQ_a,\qquad E=Y-Q_c. $$

Suppose pass, shot and reset values are 1.28, .99 and .94. For policy weights .4, .4 and .2 the reference is 1.096. A pass followed by a miss yields regret zero, surplus .184 and residual minus 1.28. A made three instead would have regret .29 and residual 2.01. Condition execution further on recipient skill and defender response. Never equate luck with individual execution.

With a joint uncertainty set U from clustered draws or simultaneous confidence bands, maximize the difference between the best feasible option and the chosen value over U. In rectangular bands the upper regret is the maximum of zero and each distinct alternative upper endpoint minus the chosen lower endpoint. Never compare the same action to an incompatible copy of itself. For a shot in [.90,1.12] and pass in [1.06,1.40] the shot's possible regret spans zero to .50. Separate fitting and maximization folds. Report posterior probability of near-optimality, not just a winner. Missing alternatives can make even the upper bound unidentified.

## Action evaluation

Use the actual behavior law mu and a proposed policy pi. Freeze actions and horizon before outcome inspection. Under consistency, measured confounding control, support, valid rewards and a declared interference boundary, a one-step estimator is [DR, SEQ]

$$ \hat V=n^{-1}\sum_i\left[\sum_a\pi(a\mid s_i)\hat Q(s_i,a)+\frac{\pi(a_i\mid s_i)}{\hat\mu(a_i\mid s_i)}(r_i-\hat Q(s_i,a_i))\right]. $$

Condition on s. If Q is correct the residual has zero conditional mean. With correct mu, summation over the logged action cancels the error in the plug-in term. If defenders see information missing from the state, both arguments can fail. Cross-fit by game. Inspect minimum support, mass trimmed, maximum ratio and ESS. A target action probability .6 over logged .1 gives weight six. A residual .2 changes the contribution by 1.2. Clipping changes bias. Bound unsupported target mass by a declared return range. Sequential corrections use cumulative ratios and one-step Bellman residuals with terminal value zero. Stop at the first unsupported policy step. Model teammate and defense reactions jointly. Never hold future trajectories fixed under a changed initiating action.

## Twelve observable domains

Recognition requires blinded acceptable sets including multiple correct responses. Anticipation uses event time minus first useful movement. Processing latency uses action minus earliest observable cue. Action selection uses supported regret. Risk calibration compares stated risk predictions with attempted and foregone losses. Manipulation requires a documented response and a plausible neutral comparison. Adaptation compares conditional policies over repeated cues. Error correction requires another comparable chance. Spatial awareness needs verified visibility. Collective coordination measures coverage of simultaneous obligations. Role flexibility standardizes outcomes across roles. Creativity requires an unusual, legal and valuable supported option. Low frequency alone is insufficient.

A cue at 5.1 seconds, movement at 5.4 and roll arrival at 5.8 imply .3 latency and .4 anticipation. Propagate clock interval subtraction. Treat windows that close as competing events. For cause k estimate cumulative incidence by integrating survival against cause hazard. Integrate survival to 1.5 seconds for restricted mean waiting time. Vary visibility masks, compare with shuffled cues and retain negative latency as a possible anticipatory response subject to blind validation.

For adjustment, model action probabilities by multinomial logits on repeated state, role, prior outcomes and exposure number. Compare stationary, Bayesian random-walk and change-point priors on new matched cues. A Dirichlet prior (2,2) followed by three passes and one shot gives posterior predictive pass probability 5/8. It is a description, not evidence of learning. Vary fatigue, opponent counters, selection into rematches and timeout timing. A maximum entropy inverse policy model [IRL] can summarize reward-equivalent behavior. It cannot recover unique intentions.

## Measurement model

For independently graded opportunities j, let theta be a domain vector, a item loadings and b difficulty.

$$ P(Y_{ij}=1)=\mathrm{logit}^{-1}(a_j^T\theta_i-b_j). $$

At ability .8, discrimination 1.5 and threshold .3 the probability is .711. A single-domain difficulty in ability units is b divided by discrimination. Fix anchor means and variances, constrain signs and identify rotations with predeclared items. Fit a hierarchical Bernoulli likelihood with normal abilities, positive anchor loadings and reviewer severity on linked items. Integrate uncertain acceptable sets. Check local dependence within plays, differential item functioning by role and era, anchor drift, disagreement and unseen-cue prediction [DIF, TAC]. If group comparisons depend on the anchor choice, restrict to stable within-domain items. Report posterior covariance and item coverage. Neither a language-model impression nor a scalar IQ leaderboard is a valid endpoint.
