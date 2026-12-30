# Player value & roster decisions

[All papers](README.md) · [Research home](../README.md)

## 001 · Can player interactions predict the first game of a five-player lineup?

[PDF](001/main.pdf) · [LaTeX](001/main.tex) · [Figures](001/) · Code · [model](../../implementations/source/veteran/skills_v5/model.py) · [benchmark](../../implementations/source/veteran/skills_v5/benchmark.py) · 11 pages

A first appearance removes one source of predictive information, the lineup's own record. This makes it a useful test of whether a representation transfers from individual players to unfamiliar combinations. We compare five generations of player and lineup estimators over twelve NBA seasons. The fifth release combines pair products, role constraints, permutation-invariant pooling, teammate messages and attention. On 109,517 strict first-appearance units, possession-weighted root mean squared error falls from 51.02456 to 51.00863 points per 100 possessions. A refit using the preceding representation reaches 51.00867. The ordering reverses at five- and ten-possession thresholds. In 1,675 incoming veteran cases, the ensemble slightly increases production error relative to the incumbent. The findings distinguish generalization to an unseen unit given its deployment from prediction of who receives minutes after a move.

## 002 · When production changes after a move: tactical measurement, selection and forecast uncertainty

[PDF](002/main.pdf) · [LaTeX](002/main.tex) · [Figures](002/) · Code · [tactics](../../implementations/source/veteran/skills_v6/tactics.py) · [destinations](../../implementations/source/veteran/skills_v6/destinations.py) · 11 pages

We ask whether richer possession measurements identify transferable production and improve the distribution of a veteran acquisition's outcomes. The study links 3,565,613 historical actions, constructs a movement-date risk set with 958 strict movers and evaluates 79 forecasting panels. An adjusted comparison estimates a difference of 1.12 points plus rebounds plus assists per team game after a move. A pre-period gap and a synthetic confounding experiment make a causal interpretation unsafe. The joint correction improves two of nine strict point controls. In an exploratory experiment, calibrating incumbent predictions with nearby historical residuals reduces continuous ranked probability score for a modeled wins outcome from 0.4950 to 0.4435 over 1,153 cases. The study distinguishes learning a conditional mean from learning which historical errors belong in a forecast.

## 003 · When better rotation forecasts fail to travel with the player

[PDF](003/main.pdf) · [LaTeX](003/main.tex) · [Figures](003/) · Code · [opportunity](../../implementations/source/veteran/skills_v7/opportunity.py) · [routing](../../implementations/source/veteran/skills_v7/routing.py) · 13 pages

We separate possession-level skill, team opportunity and uncertainty in a rolling historical study of NBA roster moves. An annual Gaussian filter updates offensive and defensive player effects jointly across lineups. A separate two-part regression predicts participation and conditional minutes. A third experiment mixes local and pooled forecast errors. Across nine held-out season folds, the joint feature correction lowers strict RMSE on six of nine endpoints, with no gain reaching 0.5% against the incumbent. The two-part model reduces overall minutes RMSE from 8.450 to 7.774, yet raises incoming-player error from 7.765 to 7.890. Enforcing a 240-minute budget retains part of the aggregate gain. Adaptive residual pooling worsens the modeled wins distribution in every scored season. These findings identify a specific failure of aggregate validation for acquisition decisions.

## 004 · How persistence in adjusted basketball skills translates to new-team production

[PDF](004/main.pdf) · [LaTeX](004/main.tex) · [Figures](004/) · Code · [states](../../implementations/source/veteran/skills_v8/states.py) · [bench](../../implementations/source/veteran/skills_v8/bench.py) · 10 pages

We ask whether dynamic estimates that resolve distinct basketball actions improve production forecasts following veteran acquisitions. We filter eight possession outcomes with player-dependent persistence, add a penalized binary estimator of three-point volume and split shot selection from conversion. Prior observations support 1,540 of 1,675 strict arrivals. The ability block increases root mean square error from 5.726 to 5.739 points plus rebounds plus assists per team game. A dense transition predicts several future filtered coordinates well, yet this internal stability has limited value on the downstream task. We examine exposure dependence, inherited correlation and selection into new roles.

## 005 · Can historical team changes identify transferable veteran production?

[PDF](005/main.pdf) · [LaTeX](005/main.tex) · [Figures](005/) · Code · [trial](../../implementations/source/veteran/skills_v8/trial.py) · [bench](../../implementations/source/veteran/skills_v8/bench.py) · 11 pages

We compare two approaches to NBA player relocation. A predictive model interacts prior lineup effects with five team characteristics. A longitudinal comparison uses origin teammates at the event date to estimate adjusted mover contrasts. The strict movement sample contains 9,581 rows, 958 mover observations and 1,122 distinct players. Adding historical ability and workload to nuisance models changes the 25-game contrast from 1.121 to 0.815 PRA. More aggressive overlap restrictions move it to 1.951. The environmental predictor raises incoming forecast error. We explain why a positive mover contrast and poor prediction of a specific destination can coexist.

## 006 · When a feasible rotation worsens incoming-player forecasts

[PDF](006/main.pdf) · [LaTeX](006/main.tex) · [Figures](006/) · Code · [rotation](../../implementations/source/veteran/skills_v8/rotation.py) · [bench](../../implementations/source/veteran/skills_v8/bench.py) · 10 pages

We estimate participation and conditional workload separately for incoming veterans and other roster members. We shrink the specialist estimates toward a shared model and impose a regulation-time team constraint. On 13,247 strict player-package rows, projected RMSE falls from 8.450 to 7.898 minutes. On 1,667 arrival rows it rises from 7.765 to 7.998. The adverse difference is .233 minutes with paired season limits [.123,.326] and a three-test adjusted probability of .046875. We supply an exact five-player decomposition and show why arithmetic feasibility does not establish decision quality.

## 007 · A better distribution score can still select losing NBA acquisitions

[PDF](007/main.pdf) · [LaTeX](007/main.tex) · [Figures](007/) · Code · [risk](../../implementations/source/veteran/skills_v8/risk.py) · [bench](../../implementations/source/veteran/skills_v8/bench.py) · 11 pages

We compare empirical, parametric and boosted quantile distributions of veteran production, modeled wins and modeled surplus. In 938 strict surplus cases, the focused Gaussian forecast reduces continuous ranked probability score from 2.9501 to 2.9472 million dollars. A secondary quantile model reaches 2.8894. Of 156 quantile forecasts with positive expected surplus, 107 have nonpositive modeled outcomes. Calibration varies sharply by transaction phase. We evaluate how selection amplifies conditional overoptimism despite better average distributional accuracy.

## 008 · Propagating rotation uncertainty into forecasts of NBA acquisition value

[PDF](008/main.pdf) · [LaTeX](008/main.tex) · [Figures](008/) · Code · [combined](../../implementations/source/veteran/skills_v8/combined.py) · [bench](../../implementations/source/veteran/skills_v8/bench.py) · 11 pages

We audit a collection of dynamic player, team environment, constrained allocation and acquisition risk models on twelve NBA seasons. The joint point correction lowers error on three of nine strict endpoints and on two of nine against V7. Passing a revised minutes forecast into individual production raises incoming RMSE from 5.726 to 5.877 PRA. Pairing historical wins and surplus shocks lowers multivariate energy loss but raises Brier loss for the event that both outcomes are positive. These experiments support separate validation of the interfaces between models before using an integrated forecast.

## 010 · Can dependence between playing time and productivity improve forecasts for arriving veterans?

[PDF](010/main.pdf) · [LaTeX](010/main.tex) · [Figures](010/) · Code · [joint](../../implementations/source/veteran/skills_v9/joint.py) · [bench](../../implementations/source/veteran/skills_v9/bench.py) · 15 pages

Across 1,675 veteran arrivals we predict points plus rebounds plus assists per scheduled team game. A dependence-aware residual correction changes 25-game RMSE from 5.72563 to 5.72906. The paired 95 percent interval for the change is $[-0.00766,0.01382]$. Joint residual draws also lose to independent recombination. Among 1,000 high-exposure player seasons, split-half correlation is 0.976 for active minutes but 0.262 for the minutes–rate covariance. We investigate how statistical dependence, selection into the rotation and measurement precision interact. The evidence favors retaining the incumbent for arrivals.

## 011 · Conditional calibration and selection bias in forecasts of basketball acquisition surplus

[PDF](011/main.pdf) · [LaTeX](011/main.tex) · [Figures](011/) · Code · [calibration](../../implementations/source/veteran/skills_v9/calibration.py) · [bench](../../implementations/source/veteran/skills_v9/bench.py) · 15 pages

For 938 strict historical trade legs, correcting predictive location and scale by transaction phase reduces mean continuous ranked probability score from 2.88941 to 2.88833 million dollars. The 95 percent paired interval on the difference is $[-0.04130,0.03626]$. Offseason 90 percent coverage improves from 80.17 to 88.83 percent at the cost of substantially wider intervals. Among 149 positive-mean selections, 97 realize nonpositive proxy surplus. Optimism rises from 1.242 to 1.470 million dollars. We separate interval accuracy, probability calibration and the consequences of acting on noisy rankings.

## 012 · Roster changes and possession forecasts under a fixed basketball opportunity budget

[PDF](012/main.pdf) · [LaTeX](012/main.tex) · [Figures](012/) · Code · [simulate](../../implementations/source/veteran/skills_v9/simulate.py) · [bench](../../implementations/source/veteran/skills_v9/bench.py) · 15 pages

We compare a structural feature correction with a regularized adjusted plus-minus forecast for 743 roster changes. Strict outcome RMSE falls from 4.91294 to 4.89815, a 0.301 percent reduction with a paired difference interval of $[-0.04183,0.00833]$. Every simulated regulation roster satisfies its allocation budget. Yet a conditional replay given observed possession counts and personnel has mean annual team scoring RMSE 12.448 against 11.510 for a lagged league baseline. We isolate three different sources of evidence, covering arithmetic feasibility, event prediction and downstream roster prediction.

## 013 · What survives integration? A twelve-season test of player opportunity, possession structure and economic risk

[PDF](013/main.pdf) · [LaTeX](013/main.tex) · [Figures](013/) · Code · [integrate](../../implementations/source/veteran/skills_v9/integrate.py) · [bench](../../implementations/source/veteran/skills_v9/bench.py) · 15 pages

We evaluate a 13-variable point correction on nine strict outcomes, compare it against eight historical generations and test a stochastic insertion model on 938 trade legs. The point system improves six named-reference losses and seven V8 losses. Its largest relative named gain, 0.513 percent on the peer-absence task, falls to about 0.094 percent against the earlier-fold winner. An integrated economic correction worsens RMSE from 6.221 to 6.243 million dollars. None of three focused hypotheses clears its historical decision rule. We separate useful intermediate measurements from unsupported claims about the value of changing teams.

## 015 · Defensive Interaction Models for Basketball: Shot Deterrence, Matchup Uncertainty and Possession-Level Opponent Adaptation

[PDF](015/main.pdf) · [LaTeX](015/main.tex) · [Figures](015/) · Code · [defense](../../implementations/source/veteran/skills_v10/defense.py) · [bench](../../implementations/source/veteran/skills_v10/bench.py) · 15 pages

Can a defender's event profile improve predictions after a roster change? Across 743 strict team decisions the defensive correction raised net rating RMSE from 4.913 to 4.928, with a paired 95 percent interval for the change of [-0.010, 0.044]. A separate audit of 8,809 games identified an inverted prevention term. Correcting it reduced conditional margin RMSE to 14.394 from 15.588. Soft assignments and uniform defender weights produced virtually identical shot losses. We retain the accounting repair and withhold individual matchup claims.

## 016 · Dynamic Opportunity Allocation in Professional Basketball: Latent Availability, Coaching Policies and Constrained Rotation Forecasting

[PDF](016/main.pdf) · [LaTeX](016/main.tex) · [Figures](016/) · Code · [rotation](../../implementations/source/veteran/skills_v10/rotation.py) · [bench](../../implementations/source/veteran/skills_v10/bench.py) · 15 pages

We evaluate participation filters, a conditional lineup transition model and a regulation-minute allocator on twelve seasons. A clock-conditioned hazard improved the annual mean Brier score from 0.14758 to 0.13784. In a separate acquisition experiment, imposing a feasible rotation raised minutes RMSE from 7.736 to 7.777 across 13,247 player decisions. The paired 95 percent interval for the increase was [0.006, 0.093]. An unconstrained update helped incoming players while hurting returners. We identify incomplete roster observation as a structural limit on translating correct accounting into better player forecasts.

## 017 · Selection-Aware Economic Valuation of NBA Acquisitions: Predictive Calibration, Downside Risk and Franchise Portfolio Optimization

[PDF](017/main.pdf) · [LaTeX](017/main.tex) · [Figures](017/) · Code · [economics](../../implementations/source/veteran/skills_v10/economics.py) · [bench](../../implementations/source/veteran/skills_v10/bench.py) · 15 pages

On 834 completed trade legs, phase-aware recalibration changed positive-surplus Brier loss by $-0.000015$ versus Platt scaling (95 percent interval $[-0.00219,0.00225]$). With 123 selections in each screen, forecast optimism fell from 1.360 to 0.622 million dollars per leg while realized surplus deteriorated from $-0.400$ to $-0.537$ million. We decompose this divergence and stress-test five portfolio objectives. Sparse historical alternatives limit the analysis to conditional screening. The evidence favors keeping the existing calibrator and collecting genuine choice sets.

## 018 · An Integrated Probabilistic Framework for Basketball Interaction, Player Transferability and Risk-Sensitive Franchise Decision Making

[PDF](018/main.pdf) · [LaTeX](018/main.tex) · [Figures](018/) · Code · [integrate](../../implementations/source/veteran/skills_v10/integrate.py) · [bench](../../implementations/source/veteran/skills_v10/bench.py) · 16 pages

We test whether defensive profiles, opportunity histories and economic risk improve forecasts for unseen basketball environments. A joint correction lowered strict RMSE on five of nine outcomes versus named references, four versus V9 and two versus historical selectors. None of three registered tests passed. In 938 trade legs the coupled simulator raised surplus RMSE from 6.221 to 6.242 million dollars (paired change interval $[-0.005,0.052]$). We show how roster support, uncertainty attribution and comparator choice constrain the economic interpretation of possession-level gains.

## 021 · Spatial Defensive Intelligence in Professional Basketball. Probabilistic Matchup Assignment, Shot Deterrence, Defensive Geometry and Measurement Uncertainty

[PDF](021/main.pdf) · [LaTeX](021/main.tex) · [Figures](021/) · Code · [spatial](../../implementations/source/veteran/skills_v11/spatial.py) · [bench](../../implementations/source/veteran/skills_v11/bench.py) · 16 pages

Can spatial proximity support a portable estimate of defensive impact? We recover pre-attempt geometry for 51,374 attempts in two tracking archives. On 23,844 strict later attempts, adding average defender distance changes Brier loss by $-0.00110$ (game interval $[-0.00203,-0.00014]$), while nearest distance raises loss. Within the later feed nearest distance helps in four consecutive tests. Across 8,809 games, adding historical defensive context to a conditional margin model changes RMSE by $-0.021$ points ($[-0.042,0.004]$). No independent responsibility labels support deployment.

## 022 · Endogenous Coaching Policies and Dynamic Opportunity Allocation. Player Availability, Substitution Hazards, Teammate Displacement and Stochastic Rotation Simulation

[PDF](022/main.pdf) · [LaTeX](022/main.tex) · [Figures](022/) · Code · [coaching](../../implementations/source/veteran/skills_v11/coaching.py) · [bench](../../implementations/source/veteran/skills_v11/bench.py) · 17 pages

We ask whether improved prediction of participation carries through to post-acquisition minutes. On 193,061 known player games the five-state filter reduces Brier loss from 0.11336 to 0.10665. Treating missing records as zero changes the preferred model. Among 1,667 incoming players the opportunity correction changes next-window minute RMSE by $+0.032$ ($[-0.013,0.085]$). Conserving 240 minutes guarantees a feasible aggregate allocation while worsening individual errors. Team and coaching estimates coincide under the available staff mapping.

## 023 · Market Identification and Selection-Aware Valuation of Professional Basketball Acquisitions. Revealed Preferences, Opportunity Costs and Portfolio Risk

[PDF](023/main.pdf) · [LaTeX](023/main.tex) · [Figures](023/) · Code · [market](../../implementations/source/veteran/skills_v11/market.py) · [bench](../../implementations/source/veteran/skills_v11/bench.py) · 18 pages

Among 1,271 completed player moves a destination model raises top-five retrieval from 17.24 to 21.95 percent. The fitted distribution describes destinations conditional on a move. On 834 eligible economic records a risk discount changes six of 123 annual selections. Mean realized value increases by 0.040 million dollars per selection (95 percent interval $[-0.022,0.159]$) and remains negative. We quantify how missing alternatives, uncertain opportunity cost and action counts limit the claim that a better ranking would improve a franchise decision.

## 024 · An Integrated Structural Framework for Counterfactual Basketball Player Valuation. Spatial Interaction, Coaching Adaptation, Market Constraints and Franchise Utility

[PDF](024/main.pdf) · [LaTeX](024/main.tex) · [Figures](024/) · Code · [integrate](../../implementations/source/veteran/skills_v11/integrate.py) · [bench](../../implementations/source/veteran/skills_v11/bench.py) · 18 pages

We test a reduced structural model of player insertion against ten generations of archived basketball forecasts. Across nine strict endpoints the joint correction lowers RMSE five times against the named references and twice against a selector trained on earlier errors. On 938 trade legs the simulator increases surplus RMSE from 6.221 to 6.246 million dollars (paired change interval $[0.0002,0.0499]$) and increases distributional error. None of three registered tests passes. We separate the uncertainty of a simulated rotation from the much larger uncertainty of economic outcomes and specify what would identify a feasible alternative decision.

## 025 · Measurement Science for Professional Basketball Intelligence. Clock Alignment, Tracking Uncertainty and Defensive Responsibility

[PDF](025/main.pdf) · [LaTeX](025/main.tex) · [Figures](025/) · Code · [measurement](../../implementations/source/veteran/skills_v12/measurement.py) · [bench](../../implementations/source/veteran/skills_v12/bench.py) · 20 pages

We measure the effect of a local timing correction on cross-provider shot prediction. Among 23,844 later strict attempts the Brier change is $-0.000059$ with a game-block interval of $[-0.000231,0.000114]$. Soft defensive attention helps within the later provider yet loses across providers. In controlled ten-player matching, constant velocity achieves 96.6 percent individual accuracy at one step and only 18.4 percent perfect ten-player recovery at four steps. We examine why precise coordinates do not necessarily identify a defensive assignment.

## 026 · Adaptive Basketball Intelligence. Repeated Actions, Player Responses, Substitution Timing and the Allocation of Minutes

[PDF](026/main.pdf) · [LaTeX](026/main.tex) · [Figures](026/) · Code · [dynamics](../../implementations/source/veteran/skills_v12/dynamics.py) · [bench](../../implementations/source/veteran/skills_v12/bench.py) · 20 pages

Can recent offensive history anticipate the next play and its reward? On 1,762,350 strict possessions, action Brier loss improves from 0.76608 to 0.76530. A nonlinear point forecast scarcely changes. Conditional on an observed single returning entrant, a bench model identifies 41.1 percent of choices against 22.4 percent for uniform sampling. A role adjustment lowers entrant minute RMSE by 0.0108 minutes (season interval $[-0.0212,-0.0001]$), below the practical threshold. We identify the observation restrictions that prevent extrapolation to a causal coaching policy.

## 027 · Prospective Validation of Basketball Forecasts. An Append-Only Registry, Historical Replay and Sequential Monitoring

[PDF](027/main.pdf) · [LaTeX](027/main.tex) · [Figures](027/) · Code · [monitor](../../implementations/source/veteran/skills_v12/monitor.py) · [bench](../../implementations/source/veteran/skills_v12/bench.py) · 20 pages

We reconstruct 19,558 panel-specific paired forecasts of basketball game margin. All records are replay. No genuinely prospective result has matured. In 8,809 strict games the registered model lowers RMSE by 0.137 points (season interval $[-0.179,-0.090]$). A subsequent schedule-adjusted control reverses the comparison by 0.267 points. Nominal 90 percent intervals cover 89.43 percent. We develop a local forecast ledger, examine distribution drift and evaluate a bounded sequential monitor on 5,000 synthetic paths per condition.

## 028 · Basketball Player Valuation Under Measurement Error. Roster Adaptation and the Cost of Acting

[PDF](028/main.pdf) · [LaTeX](028/main.tex) · [Figures](028/) · Code · [market](../../implementations/source/veteran/skills_v12/market.py) · [integrate](../../implementations/source/veteran/skills_v12/integrate.py) · [bench](../../implementations/source/veteran/skills_v12/bench.py) · 20 pages

We compare ten lagged player measurements and a stochastic roster insertion model with eleven generations of historical forecasts. Joint prediction improves six of nine strict outcomes against named controls and four against V11. On 938 trade legs the insertion model raises surplus RMSE by 0.021 million dollars versus the phase distribution (season interval $[-0.009,0.052]$). On 123 matched annual selections a risk discount decreases realized mean surplus by 0.017 million. We show how a strong game forecast can fail to identify which veteran a franchise should acquire.

## 030 · Does Dynamic Opponent Adjustment Improve NBA Margin Forecasts Beyond Schedule and Recent Form?

[PDF](030/main.pdf) · [LaTeX](030/main.tex) · [Figures](030/) · Code · [strength](../../implementations/source/veteran/skills_v13/strength.py) · [bench](../../implementations/source/veteran/skills_v13/bench.py) · 8 pages

We compare dynamic offense and defense states with a decayed schedule regression across twelve seasons of NBA data. On 7,793 strict games, adding the filtered margin to schedule and recent form changes RMSE from 13.91415 to 13.91449. The gain required for adoption is about 0.070 points. The distinction between a strong standalone schedule signal and the incremental information in a second strength estimate determines the decision to retain the simpler comparator.

## 031 · Estimating Player Contribution under Unequal Competition with Regularized Possession Models

[PDF](031/main.pdf) · [LaTeX](031/main.tex) · [Figures](031/) · Code · [features](../../implementations/source/veteran/skills_v13/features.py) · [bench](../../implementations/source/veteran/skills_v13/bench.py) · [transfer](../../implementations/source/veteran/skills_v13/transfer.py) · 7 pages

We estimate offense, defense and skill profiles using reconstructed ten-player possessions and lagged opposition. Across 5,846 strict player-season profiles, alternating-game correlations average 0.262 for offense and 0.103 for defense. Richer profiles show small forecasting gains in several next-season conversion tasks. None survives adjustment across the auxiliary contrasts. The evidence limits the precision of individual defensive rankings.

## 032 · Testing Player Complementarity on New Lineups and Veteran Acquisitions

[PDF](032/main.pdf) · [LaTeX](032/main.tex) · [Figures](032/) · Code · [features](../../implementations/source/veteran/skills_v13/features.py) · [bench](../../implementations/source/veteran/skills_v13/bench.py) · [transfer](../../implementations/source/veteran/skills_v13/transfer.py) · 8 pages

Interactions slightly worsen pooled error on 109,517 strict lineup cases. Only 5,361 have all ten offensive pairs represented in the preceding profile window. On 1,675 arriving veterans the combined forecast also loses to the earlier-fold selector. A constrained rotation simulation increases estimated contribution while moving farther from realized minutes. We study why optimized scenario output and prediction accuracy can diverge.

## 033 · From Historical Basketball Replay to Timestamped Prospective Evaluation

[PDF](033/main.pdf) · [LaTeX](033/main.tex) · [Figures](033/) · Code · [live](../../implementations/source/veteran/skills_v13/live.py) · [bench](../../implementations/source/veteran/skills_v13/bench.py) · 7 pages

We audit the historical calibration of schedule-based forecasts and implement a local event, forecast and revision ledger. A normal residual approximation covers 89.17 percent of 7,793 strict margins at a nominal 90 percent level. Independent PostgreSQL and SQLite fixtures test record handling. Zero genuine prospective forecasts enter this study. We specify how to preserve the denominator when issuance fails.
