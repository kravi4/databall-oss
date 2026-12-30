# 05 · What the camera must establish

## Observation is a separate process

The inventory gives 631 SportVU games in the season ending 2016 and 660 GamePulse games ending 2026. Of those, 541 and 526 respectively are strict. Zero listed optical games in the other ten seasons is an absence in this release. Across the 660-game population, 5,826,239 of 19,240,007 frames have all ten players and the ball. A complete frame does not imply a correct assignment. Provider and era are confounded. Do not transport the two samples as if they were a random panel.

Represent a state by ten two-dimensional positions, velocities and accelerations, three-dimensional ball state where observed, possession, game and shot clocks, score and visibility mask. Units are feet and seconds. Normalize to a single attacking direction on a 94 by 50 foot court only after verifying provider scale, basket anchor and direction. Missing height stays missing. Keep raw coordinates and covariance.

A camera segment maps court-plane points to homogeneous image coordinates via a 3 by 3 homography up to scale. Estimate with at least four noncollinear court landmarks, robustly refit inliers and test independent landmarks. Use the shoe contact point, never project an airborne ball through a floor homography. Segment whenever camera motion breaks calibration. Reject clips with insufficient landmarks. Store frame timestamp, exposure, segment, coordinate revision and source digest.

$$ X_t=f(X_{t-1},\Delta t)+\eta_t,\qquad Y_t=h_t(X_t)+\epsilon_t . $$

A constant-velocity prior advances position by velocity times elapsed seconds. Process noise must widen with elapsed time. A linear Gaussian update follows Chapter 04. Compare a robust residual filter, particle paths through occlusion and a learned multi-entity model [BALL, GRAPH]. Train and test by whole game, including missed detections. Offline smoothers see future frames. Online claims require filtering. Report errors in feet, fraction within tolerance, identity switches per minute, ball recall, calibration and complete sequence coverage. Keep observed, interpolated, inferred and unknown states distinct. Reject substitutions across unverified cuts. A three-second extrapolation at a speed error of two feet per second can displace a defender by six feet.

## Clock, identity and permissions

Map media time to cumulative elapsed live-play time per continuous segment. Fit a monotone piecewise function to independent scoreboard anchors. Use slope near one in live footage and zero on stoppages. Separate clock ties with source order. Within-period seconds remaining equal period length minus elapsed in period. Never bridge a replay or broadcast gap as continuous motion. A highlight can revisit an earlier play only in a distinct replay segment pointing to an existing event. Reject reverse anchors 3.5, 2.5, 1.5, .5 in a declared continuous segment. Trace gaps, duplicates, overlaps and clock uncertainty into each candidate action. A 100 ms error at 15 feet per second is 1.5 feet of location ambiguity.

Enforce disjoint team rosters for the game and independently verified starters per period. Apply simultaneous exchanges atomically. Score every actor against the pre-event lineup. Retain multiple plausible identities and their weights. Require separate media rights, timing, lineage, blindness and independent operator attestations. Plan, clocks and clip hashes must share a signed revision. The two staged samples in the earlier evidence do not by themselves grant any clearance.

## Who is responsible?

Estimate primary assignment and active help separately. A defender can own one assignment, float in zone or be temporarily unassigned. A threat can attract several responders. Conditional on distance, bearing, speed, ball, basket and screen features, let cost c be the negative compatibility score.

$$ P(A_t\mid A_{t-1},X_t)\propto \exp\{-\sum_{ij}c_{ij,t}A_{ij,t}-\lambda\Vert A_t-A_{t-1}\Vert_1\}. $$

Compare nearest defender, one-to-one Hungarian matching with dummy states, a persistent hidden Markov path [DEF], entropy-regularized transport with relaxed capacities, and temporal graph attention [GAT]. Five-person permutations give 120 primary mappings before unassigned states. Exact dynamic programming costs time proportional to frames times squared state count. Use beam pruning only with posterior mass diagnostics. Fit supervised parameters by held-game log loss against independent labels. For ambiguous cases keep soft responsibility and report entropy. A closest defender can be recovering from another task.

Let a be the marginal probability of attending to a player, counting a defender at most once per threat. Sum over defenders for attention. Subtract the matched expectation conditioned on role, ball state, court position and earlier threat. Probabilities .9, .6, .1, .05, .05 sum to 1.70 defenders. A matched baseline 1.15 leaves .55. This is different from C10 duration with at least two commitments and from six-foot counts. The latter two cannot be recovered from a marginal mean alone. Compare with a published gravity framework [GRAV] and test filmed helpers, fake screens and negative controls where the ball never changes side.

## Interval grammar

Record onset, end, participant role set, evidence offsets, confidence and alternatives. A screen starts on the path obstruction cue and ends at clear separation. Distinguish a ghost by withdrawal without contact, slip by early roll, re-screen by a second changed angle, and handoff by transfer of possession. A pop ends in perimeter separation, a roll in rim movement. Spain adds a back screen on the rolling defender. An empty corner requires a verified absence at initiation. A short roll stops before rim depth. Staggers require ordered obstructions. A flare moves a shooter away from the ball, a pin-down releases them toward it. Back cuts exploit overplay. A drive-kick ends in an outward pass. Relocation requires movement to another receiving lane after a pass. Retain unsuccessful attempts and uncertain boundaries.

A switch exchanges responsibilities after the action, a pre-switch before it and a scram moves a disadvantaged defender out of a mismatch. A drop preserves depth, a show briefly confronts the handler and a hedge steers the path. A trap maintains two commitments, a blitz attacks early. A tag checks a roll, a stunt threatens help without full reassignment, an X-out crosses two recovery paths. Label closeout onset through arrival, help through recovery, transition pickup until settled assignment and zone according to repeated area responsibilities. Mark a breakdown only against an independent responsibility set. Preserve overlapping labels. These are proposed cues with timing thresholds to be frozen on a separate pilot.

$$ IoU=\frac{|I\cap J|}{|I\cup J|}. $$

Match predicted to labeled intervals once per class by maximum weight. A two-second interval shifted half a second has IoU .6. Report detection at .3, .5 and .7, onset and end errors, participant precision and recall, exact joint matches, sequence edit distance and abstention. Unknown film is not a negative. Independently census all time, including quiet segments. Oversample rare events with known inclusion probabilities and reweight to the sampling frame.

## Space, reach and advantage

For a simple arrival bound let d be distance in feet, a positive acceleration, v maximum speed and r reaction delay. Starting from rest, accelerate until speed v. The switch distance is v squared over twice a.

$$ T(d)=r+\begin{cases}\sqrt{2d/a}&d\le v^2/(2a)\\v/a+(d-v^2/(2a))/v&\text{otherwise.}\end{cases} $$

At d=8, a=16, v=16 and r=.2 the time is 1.2 seconds. Extend by projecting current velocity, modeling turn cost, body radius, acceleration and legal obstacles. Estimate distributions of arrival times rather than equating distance and openness. For each joint trajectory draw evaluate

$$ C(x,t)=P(\min_{off}T_i(x)<\min_{def}T_j(x)),\quad S_t=\int C(x,t)V(x,t)\rho(x,t)\,dx . $$

Normalize location density rho to integrate to one for point units. Report raw area separately. Passing reserve is the minimum defensive arrival minus ball arrival along each trajectory including flight and catch. Negative means interceptable. Lane width is minimum free corridor after body buffers. Contest time starts at release cue. Closeout debt is positive excess arrival time beyond a shooting window. Congestion counts reachable defender regions. Measure displacement relative to a matched path, recovery distance to the reassigned threat, opening by the change in receiver value, and screening by separation conditional on speed and angle.

Value changes [EPV, MICRO] permit a descriptive trace. Suppose expected points move from .90 to 1.02 after a screen, to 1.10 after the handler changes direction, to 1.21 after a cut, to 1.32 after a pass and then a made three. Increments .12, .08, .11, .11 and 1.68 total 2.10 above the initial state. The final residual includes execution and chance. Never assign that whole term to shooting skill. Preserve or amplify credit only on a common state scale with a prior advantage above zero. Compare chronological credit with feasible alternative paths and coalition contributions. Correlated movement and defensive response preclude automatic causal ownership.
