# 04 · The historical engine

## Start with the shot budget

For team side a, let C be counted live controls, Z controls with zero field attempts and R attempts beyond the first within a control. Every nonnegative integer k satisfies k = 1 minus the indicator for zero plus its positive excess over one. Therefore

$$ A_a=C_a-Z_a+R_a,\quad A_f-A_o=(C_f-C_o)-(Z_f-Z_o)+(R_f-R_o). $$

With equal 100 controls, 14 versus 18 zeros and 12 versus 9 repeats produce 98 versus 91 attempts, a seven-shot edge. The opponent may still have earned more free throws. Decompose zero-attempt routes into live losses, dead losses, shooting trips, timeouts ending a period and unresolved events using mutually exclusive terminal evidence. A retained dead ball can continue a control. A repeat need not be a new possession. Attribute no extra value to a rebound already included in full-control points.

For two scenarios with attempts A and field value v, the exact difference is volume change times reference value plus observed volume times value change. With 98 shots at 1.08 versus 91 at 1.12, the difference is 7.84 minus 3.92 or 3.92 field points. Reversing the order gives 7.56 minus 3.64. Average paths for symmetric allocation. Add separately observed free throws and administrative scoring once. Reverse each side and test the sign. Compare paired games, not an unweighted mean of opposing rates. Resample games with all linked events.

## Shooter and zone decomposition

Index the available attackers by i and disjoint zones by z. Baseline p is the offense's earlier distribution under comparable role, game state and available players. q is the defense-specific law standardized to the same roster and context. Estimate p without the focal game or defense in the reference and validate the support restriction. Hold shot value v fixed in points per attempt. Define row shares a and b and respective conditional means u and w.

$$ u_i=\sum_z p(z\mid i)v_{iz},\quad w_i=\sum_z q(z\mid i)v_{iz}. $$
$$ C04=100\sum_{iz}(p_{iz}-q_{iz})v_{iz}=100\sum_i[(a_i-b_i)u_i+b_i(u_i-w_i)]. $$

Insert and subtract b times u to obtain C02 and C03. Inserting a times w instead yields selection priced at w and location weighted by a. The path difference for selection is 100 times the dot product of share changes and conditional mean changes. Its opposite appears in location. Report both paths, their midpoint and the interaction. Empty shooter rows leave conditionals unidentified even when total observed value is defined. Never renormalize different subsets and assert additivity.

Synthetic example, in order rim, short two, three. Each matrix has three shooters as rows. Counts sum to 100 in each arm, so every probability is the displayed count divided by 100.

$$ 100p=\begin{pmatrix}20&10&10\\10&10&10\\10&10&10\end{pmatrix},\quad100q=\begin{pmatrix}8&8&4\\8&12&10\\10&12&28\end{pmatrix}. $$
$$ v=\begin{pmatrix}1.6&1&1.2\\1.4&.9&1.1\\1.2&.8&.9\end{pmatrix}. $$

The rows contribute 54, 34, 29 versus 25.6, 33, 46.8. Row means are 1.35, 1.13333, .96667 versus 1.28, 1.10, .936. Selection contributes 27, 0, minus 19.33333. Location contributes 1.4, 1, 1.53333. The 11.6-point difference comprises 7.66667 of selection and 3.93333 of location. Reverse order gives 6.88 and 4.72. Symmetric components are 7.27333 and 4.32667. The third player's larger share partly offsets the first player's decline. A reduction in rim frequency alone is an incomplete explanation.

For this toy only, assume two independent multinomial samples of 100 and fixed v. Use the multinomial covariance and gradients below, with k denoting a cell in row i. The normal 95 percent intervals are [2.94,12.39], [-1.61,9.48] and [4.58,18.62] respectively for C02, C03 and C04. Wide uncertainty is expected. A real analysis must resample games jointly, refit the prior surface and preserve shared shooters.

$$ \Sigma_p=(\mathrm{diag}(p)-pp^T)/n_p,\quad \mathrm{SE}(f)^2=g_p^T\Sigma_p g_p+g_q^T\Sigma_q g_q. $$
$$ g_{p,k}^{02}=100[v_k-b_i(v_k-u_i)/a_i],\quad g_{q,k}^{02}=-100u_i. $$

The total gradients are plus and minus 100v. Subtract the C02 gradients from those of the total for C03. Account for covariance when recombining. C05 counts missing close attempts per control. C06 counts perimeter concession value as a cost. C11 measures full live resolution value, including foul trips. Do not sum C11 and C04. A shooter-neutral surface, shooter-specific surface and contest-aware surface answer different questions. A miss relative to expectation is not proof of pressure.

## Distribution diagnostics

$$ m=(p+q)/2,\quad JS=\tfrac12\sum_k[p_k\log(p_k/m_k)+q_k\log(q_k/m_k)]. $$

Zero terms vanish. The mixture dominates half each law, bounding JS between zero and log two. For entropy H use negative summed p log p. Effective creators equal exp H. Four equal creators give four, a single creator gives one and zero chances is undefined. Under an interior iid multinomial model, the Hessian of H has diagonal minus 1/p. Half its covariance trace gives plug-in bias minus (K minus one)/(2n). For equal laws the resulting approximate JS null mean is (K minus one) times (1/n plus 1/m) divided by eight, for sample sizes n,m. Sparse support and clustering invalidate the shortcut. Use matched whole-game splits, a declared prior over fixed categories and held-out log score. C.14 synthetic means of .0604 at five games and .0058 at 50 illustrate the issue.

Use total variation for relocated mass, KL only with absolute continuity, and minimum-cost transport with lateral distance in feet plus a separately varied shooter-change cost. Report unregularized transport and the entropy-regularized sensitivity [OT]. Fix a basket frame before estimating shot intensity. Conditional allocation can normalize spatial intensity across zones, losing total volume. Keep both [SPACE]. Compare with raw shot charts, opponent frequencies and M024 diversity. Negative control is two samples from identical offense laws. Reject an interpretation if identical-law noise reproduces the observed difference.

## Category-specific adjusted impact

For n stints by p players use separate sparse n by p offense and defense incidence blocks and context Z. Each row has five ones per side. In a points model use a negative defense sign so larger defensive coefficients mean prevention. Include intercept and impose exposure-weighted centering per connected component. A disconnected component has no data-supported absolute ordering. Treat player substitution and game selection as potentially informative [APM, WIN].

$$ \eta_r=\alpha+X^O_r\beta_O-X^D_r\beta_D+Z_r\gamma . $$
$$ L=(y-X\theta)^T W(y-X\theta)+\lambda\theta^T P\theta . $$
$$ \nabla L=2X^TW(X\theta-y)+2\lambda P\theta=0. $$

Here X stacks all blocks, W uses control counts for rate observations under constant per-control noise and P leaves the intercept unpenalized. In a centered basis solve the positive definite normal system using sparse QR or iterative least squares. The formal solution is

$$ \hat\theta=(X^TWX+\lambda P)^{-1}X^TWy . $$

A centered scalar example with information 80, cross product 160 and penalty 20 shrinks 2 to 1.6. Diagnose condition numbers, null directions and changes under varying penalty. Use earlier closed folds for selection. Complexity per iterative pass scales with nonzero design entries plus penalty cost. Do not multiply rate weights into already repeated control rows.

For exponential-family models log likelihood is the sum of y times natural parameter minus log partition up to dispersion and data constants. The score is the weighted residual projected onto X minus prior precision times parameters. IRLS solves the penalized weighted problem at each iteration using working response eta plus residual divided by the mean derivative and weight derivative squared over variance. Cap step lengths under separation. Use normal for approximately continuous returns, Bernoulli logit for any loss, log count with log exposure offset for recurrent rim attempts, negative binomial variance mean plus dispersion times mean squared for excess variance, beta-binomial for heterogeneous make probabilities, and softmax with one reference category for route allocations. A hurdle separates playing from impact conditional on playing. Justify structural zeros before adding zero inflation. For competing events estimate cause hazards and integrate each against all-cause survival. An opponent rebound closes the opportunity, not independent censoring.

For rim pressure use rim attempts per eligible control. For three creation distinguish attempts from attributed passes. Teammate quality uses prior neutral expected points at the attempt. Turnover prevention uses live and dead terminal causes. Rebounds condition on live misses at either end. Fouls condition on at-risk plays with attempts and continuation separated. Transition creation and prevention require the next distinct control. Concessions and suppression use a single declared baseline. Report adjusted offensive and defensive live points separately. A rollup without the exact ten players does not identify lineup effects.

## Multivariate and time-dependent impact

Stack K outcomes into each player's K-vector. For d earlier role features let B be K by d, L be K by rank r and diagonal Psi strictly positive.

$$ \beta_i=Bz_i+L f_i+u_i,\quad f_i\sim N(0,I),\quad u_i\sim N(0,\Psi),\quad \Sigma=LL^T+\Psi . $$

Condition a Gaussian prior on residualized observations using posterior precision equal to prior precision plus design information. Track posterior variance and the fraction of influence attributable to prior versus own data. For a noisy estimate 4 with variance 9 and prior mean 1, variance 3, the posterior is 1.75 with variance 2.25. Model low exposures with partial pooling rather than a threshold-implied zero. Compare separate ridge, shared shrinkage, low-rank and sparse factors. Fix scale and sign using training anchors and align rotations across resamples. If anchor stability or held-out loading agreement fails, suppress skill labels.

$$ b_t=F b_{t-1}+f(age_t,role_t)+\eta_t,\quad y_t=H_t b_t+\epsilon_t . $$
$$ m^-=Fm+f,\quad P^-=FPF^T+Q,\quad K=P^-H^T(HP^-H^T+R)^{-1}. $$
$$ m^+=m^-+K(y-Hm^-),\quad P^+=(I-KH)P^-(I-KH)^T+KRK^T. $$

Q and R are process and observation covariance. Initialize rookies from earlier role peers with inflated variance. A later backward pass adds the discrepancy between the smoothed next state and its forecast, multiplied by filtered covariance times transposed transition times inverse next prior covariance. Keep that retrospective series isolated from historical forecasts. Test role shocks, new entrants and era drift. Forecast error under a new team is the transport endpoint, not reconstruction on the same stint.

## Continuous environments

Index defenses by earlier allowed rim, corner, arc, shooter composition, prior quality, losses, pace, fouls, rebounds, rotation diversity and transition. Exclude the focal offense before truncating history. Preserve C.14's retrospective 30-game, minimum ten games and 100 attempts profile as comparator. Compare 15 games, season-to-date and measurement-error draws. Center and scale on earlier folds. Transform compositional zones by declared log ratios with zero sensitivity. Use PCA or mixture components only if stable in held-out periods.

$$ K_h=\exp[-(e-e')^T\Sigma_\rho^{-1}(e-e')/(2h^2)],\quad \Sigma_\rho=(1-\rho)S+\rho I . $$

Solve local weighted least squares on intercept and centered distance coordinates. The intercept estimates a local mean. Select h and shrinkage inside prior games, report nearest distance and convex-hull diagnostics. Local linear extrapolation can use negative weights, so report signed weights and leverage separately. A distance of two at bandwidth one receives .1353 versus .6065 at bandwidth two. Profiles proxy behavior. A propensity density ratio needs common support and measured assignment variables before causal interpretation.

Keep common calendar mass proportional to the smaller distinct game count per block. Normalize event kernel mass within block and arm. Compute event and aggregate game ESS. C.15 retained 1,899 of 2,020 primary groups but just 18 after trimming. Its only reciprocal five lost support when matching the calendar more tightly. Test constant phase outcomes, early-within-phase indicators, opponent match, calendar drift and uncertainty differences. If a supposed improvement only changes the supported population, report two targets rather than crediting the estimator.

## Directed effects and synergy

For recipient j at outcome k use j's eligible minutes or chances and compare source i present with feasible role-matched replacement. Freeze X before exposure. Estimate E of the difference between two conditional means over the same recipient distribution. M has dimensions players by players by outcomes by times or environments. The diagonal is undefined. B08 subtracts the reverse ordered B01 on compatible units. B09 averages the posterior probability of a lift above one point per 100 among supported beneficiaries. B07 suppresses near-zero denominators. Distinguish a redistribution of finite touches from an increase in total team points.

Example with lineup A through E. In 200 shared controls B takes 28 attempts, versus 20 over 200 matched controls with F replacing A. B02 is plus four. The other three recipients change by minus one, zero and minus two. The net incumbent increase is one. Reconcile A versus F usage and team attempts before interpreting any net creation. A reverse contrast of one attempt gives an attempt asymmetry of three, not the scoring B08. If A never sits, a bounded per-control binary outcome with observed mean .14 gives a contrast in [-.86,.14]. No posterior can turn this into observed support.

Use within-team matched stints and crossed source and recipient intercepts. Compare sparse interactions with rank-r dot products of source and recipient embeddings, separate networks per endpoint and time. For edge importance normalize opportunity first and compare with a minutes-preserving permutation. Similarity borrowing requires donor weights and a leave-donor-out check. Clubs sharing players induce dependence across teams.

$$ V(L,D,X)=\alpha+\sum_{i\in L}\beta_i+\sum_{i<j}\gamma_{ij}+\sum_{i<j<k}\delta_{ijk}+f(L,D,X). $$

Estimate an interaction as the four-state difference of differences. Values 112, 107, 104 and 101 give two points per 100 above additivity. Compare factorization machines, player graphs and permutation-invariant pooled sets to additive ridge. Hold out entire lineups, permute player order, vary opposing fives, and reject gains confined to familiar groups. Triple and higher orders require all contrasts or explicit partial pooling. For coalition S define value by completing a legal five from a fixed replacement distribution under position and salary rules. Use the same environment in every draw.

$$ \phi_i=\sum_{S\subseteq N\setminus\{i\}}\frac{|S|!(|N|-|S|-1)!}{|N|!}[v(S\cup\{i\})-v(S)]. $$

This averages marginal increments across insertion orders. For five slots enumerate 32 coalitions, each with a valid completion. Test that total credits equal full minus baseline value. A different bench distribution defines a different game. Unsupported completions prevent identification. Report role redundancy and diminishing returns through conditional slopes, never through an unsupported extrapolation.

## Possession value

Use transient states for initial control, shot, rebound, penalty sequence and continuation, with terminal state after change or period end. Exclude administrative points or record them in a separate ledger. Let T be the transient transition matrix and r immediate expected points. First-step conditioning gives V=r+TV. If eventual absorption has probability one and spectral radius is below one, the geometric series gives

$$ V=(I-T)^{-1}r,\quad Q(s,a)=E[r_t+V(S_{t+1})\mid s,a],\quad V(s)=\sum_a\pi(a\mid s)Q(s,a). $$

A .2 repeat probability and .8 immediate expected points yield 1.0. Discount one is appropriate for finite expected duration with terminal value zero. Summed reward plus next minus current value telescopes to realized points minus initial expectation. A loss cycle subtracts the opponent's next live return only when uniquely linked. Report censored end-of-period losses separately. Never add overlapping cycle totals to team scores. Use complete cycles to investigate whether the return on aggressive passing compensates for live-loss costs. Compare the result against a pass completion metric that ignores foregone shots.
