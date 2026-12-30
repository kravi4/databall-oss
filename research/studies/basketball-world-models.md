# Basketball world models

[All papers](README.md) · [Research home](../README.md)

## 039 · Databall Research Foundations X — Synthetic Basketball Dynamics and Joint Embedding Predictive Architecture

[PDF](039/main.pdf) · [LaTeX](039/main.tex) · [Figures](039/) · Code · [sim](../../implementations/source/foundation/sprint10/sim.py) · [score](../../implementations/source/foundation/sprint10/score.py) · 7 pages

Can a latent prediction loss help recover a basketball player who disappears from view? We trained nine compact models on simulated possessions. The joint embedding predictive architecture (JEPA) produced 10.471 feet of reconstruction error against 10.469 for a matched supervised model. No method restored every missing point within five feet for a whole possession. Fully absent players accounted for 71.7% of pooled squared error. The first priority is to identify where a missing player could be, before scaling the network.

## 040 · Databall Research Foundations XI — Relational and Probabilistic Basketball World Models

[PDF](040/main.pdf) · [LaTeX](040/main.tex) · [Figures](040/) · Code · [model](../../implementations/source/foundation/sprint11/model.py) · [eval11](../../implementations/source/foundation/sprint11/eval11.py) · 8 pages

Can a model recover a basketball player who never enters the camera view? On 1,000 simulated possessions with unseen play combinations, a six-component model reduced invisible-player error from 14.54 to 11.71 feet. Only three of 3,000 possession and training-seed pairs stayed within five feet throughout. A simpler motion prior reached 9.67 feet. Changing a roster-pairing assumption raised the full model's error to 19.60 feet. We retain the original forecaster and recommend testing role uncertainty before scaling.

## 041 · Databall Research Foundations XII — Dynamic Defensive Intelligence and Robust Basketball World Models

[PDF](041/main.pdf) · [LaTeX](041/main.tex) · [Figures](041/) · Code · [learn](../../implementations/source/foundation/sprint12/learn.py) · [assignment](../../implementations/source/foundation/sprint12/assignment.py) · 8 pages

How accurately can one reconstruct a basketball player who never appears in an eight-second window? On 1,200 synthetic possessions with shuffled lineups, our primary estimator reached 5.686 feet root mean squared error. The strongest frozen comparator reached 15.211. Only 2.53% of possession and seed pairs stayed within five feet throughout. The five-foot error objective remains open for the primary system. Under simultaneous gaps, delayed observations and heavy camera cropping, recovery deteriorates.

## 042 · Databall Research Foundations XIII — Temporal Basketball Intelligence and Continuous Possession Recovery

[PDF](042/main.pdf) · [LaTeX](042/main.tex) · [Figures](042/) · Code · [model13](../../implementations/source/foundation/sprint13/model13.py) · [evaluate](../../implementations/source/foundation/sprint13/evaluate.py) · 11 pages

Can a missing player's full path stay within five feet of truth for eight seconds? On 1,200 held-out synthetic possessions, the integrated model improved on the temporal specialist's continuity rate, moving from 16.56% to 30.50%. Its root mean squared error increased from 3.546 to 4.277 feet. The method helped more when defensive relationships broke down. A later ensemble reached 2.861 feet and 43.08% continuous success on fresh draws from the same families. We separate the frozen comparison from two subsequent synthetic experiments, quantify uncertainty and show how identity ambiguity limits joint reconstruction.

## 043 · Databall Research Foundations XIV — Identity-Aware Basketball World Models and Cross-Simulator Generalization

[PDF](043/main.pdf) · [LaTeX](043/main.tex) · [Figures](043/) · Code · [identity](../../implementations/source/foundation/sprint14/identity.py) · [score14](../../implementations/source/foundation/sprint14/score14.py) · 13 pages

Can a basketball tracker keep an invisible player within five feet for eight seconds? On 1,200 new synthetic plays the locked system achieved 2.497 feet root mean squared error and 55.17% complete success. It missed the 60% continuity target. Longer training and a different blend reached 2.195 feet and 66.50% on another 1,200 plays. That candidate fell to 5.67% on an independently programmed simulator. An estimator adapted to the second simulator reached 90.50% there, falling to 18.33% with stronger help defense. We give separate decisions for each setting and quantify the cost of missing identities.

## 044 · Databall Research Foundations XV — Domain-Invariant Basketball Intelligence and Zero-Shot Generalization

[PDF](044/main.pdf) · [LaTeX](044/main.tex) · [Figures](044/) · Code · [infer15](../../implementations/source/foundation/sprint15/infer15.py) · [bench15](../../implementations/source/foundation/sprint15/bench15.py) · 9 pages

On 1,200 unseen synthetic possessions the locked estimator recovered 563 complete paths (46.92%) with 3.150 feet RMSE. It improved on the prior cold policy (6.451 feet, 7.58%) but missed both requirements. A simpler randomized model reached 2.997 feet and 52.67%. With three prior possessions a behavioral model reached 2.916 feet and 57.33%. These secondary estimates motivate replication. We keep the original decision unchanged.

## 045 · Databall Research Foundations XVI — Behavioral World Models, Causal Representation Learning and Zero-Shot Basketball Reconstruction

[PDF](045/main.pdf) · [LaTeX](045/main.tex) · [Figures](045/) · Code · [joint16](../../implementations/source/foundation/sprint16/joint16.py) · [bench16](../../implementations/source/foundation/sprint16/bench16.py) · 9 pages

On 1,200 unseen synthetic plays the integrated model reduced error from 4.586 to 4.452 feet. Both estimators recovered 246 complete possessions (20.50%). Neither met the two required thresholds. The randomized control retained lower error and earlier history improved assignment more than single-player reconstruction. The action head collapsed to two classes. We retain the incumbent.

## 046 · Databall Research Foundations XVII — Hierarchical Basketball Intelligence and Counterfactual Trajectory Reconstruction

[PDF](046/main.pdf) · [LaTeX](046/main.tex) · [Figures](046/) · Code · [forecast17](../../implementations/source/foundation/sprint17/forecast17.py) · [bench17](../../implementations/source/foundation/sprint17/bench17.py) · 9 pages

Across 1,200 unseen synthetic rosters the locked estimator achieved 5.149 feet RMSE and recovered 454 complete plays (37.83%). Both targets were missed. We gained 22 plays over the previous integrated system but lost one against a matched direct readout. Scheduled tactical labels improved offensive classification over a majority control. Defense remained near majority performance. We retain the simpler controls for further testing.

## 047 · Databall Research Foundations XVIII — Adaptive Trajectory Reconstruction and Tail-Risk Optimization

[PDF](047/main.pdf) · [LaTeX](047/main.tex) · [Figures](047/) · Code · [filter18](../../implementations/source/foundation/sprint18/filter18.py) · [bench18](../../implementations/source/foundation/sprint18/bench18.py) · 8 pages

We tested a recurrent defensive graph, failure alerts, particle smoothing and tail-aware learning on 1,200 sealed synthetic possessions. The locked system recovered 341 whole plays, 35 fewer than Sprint 17. RMSE rose from 4.099 to 4.381 feet. On the incumbent's hardest plays RMSE fell from 7.701 to 6.668 feet, yet the new worst decile reached 7.765 feet. Half of that decile consisted of newly difficult cases. We retain Sprint 17.

## 048 · Databall Research Foundations XIX — Permutation-Equivariant Basketball Intelligence and Domain-Invariant Trajectory Reconstruction

[PDF](048/main.pdf) · [LaTeX](048/main.tex) · [Figures](048/) · Code · [model19](../../implementations/source/foundation/sprint19/model19.py) · [bench19](../../implementations/source/foundation/sprint19/bench19.py) · 7 pages

We removed roster-index dependence in 1,000 synthetic tests. On an unseen generator the locked model recovered 644 of 1,200 complete possessions compared with 254 for Sprint 17 and 89 for Sprint 18. RMSE reached 4.077 feet and continuity reached 53.67%. Both accuracy targets failed. The model trailed Sprint 17 on five earlier panels. We retain that control and identify defensive rotations and assignment calibration as open problems.

## 049 · Databall Research Foundations XX — Dynamic Defensive Intelligence, Joint Trajectory Recovery and Real-World Validation

[PDF](049/main.pdf) · [LaTeX](049/main.tex) · [Figures](049/) · Code · [joint20](../../implementations/source/foundation/sprint20/joint20.py) · [bench20](../../implementations/source/foundation/sprint20/bench20.py) · 7 pages

On 1,200 synthetic H windows, routing reduced root mean squared error to 3.927 feet from 4.093 for XVII and 4.718 for XIX. It recovered 589 complete plays, 25 fewer than XIX. Rotation continuity reached only 13%. Two-player IDF1 reached 83.80% with track alignment, but only 51.07% of points matched the original names. We keep both controls. Provider interfaces passed synthetic tests. No real-game observations were accessed or evaluated.

## 050 · Databall Research Foundations XXI — Persistent Player Identity, Hierarchical Defensive Intelligence and Continuous Possession Recovery

[PDF](050/main.pdf) · [LaTeX](050/main.tex) · [Figures](050/) · Code · [identity21](../../implementations/source/foundation/sprint21/identity21.py) · [bench21](../../implementations/source/foundation/sprint21/bench21.py) · 7 pages

Eight preceding observations raised two-player named accuracy from 45.23% to 84.44% on 120 synthetic windows. A simple distance rule tied the learned ranker. Only 48 plays remained correct throughout. Without history, the integrated model had the lowest RMSE among the four primary systems on 1,200 windows but lost 53 complete plays against Sprint 20. Two of six criteria passed. We preserve all controls.

## 051 · Databall Research Foundations XXII — Persistent Basketball Identity, Adaptive Trajectory Generation and Continuous Possession Recovery

[PDF](051/main.pdf) · [LaTeX](051/main.tex) · [Figures](051/) · Code · [fit22](../../implementations/source/foundation/sprint22/fit22.py) · [scoring22](../../implementations/source/foundation/sprint22/scoring22.py) · 7 pages

Changing a hidden player's inferred counterpart helped on switches but hurt during traps. On 1,200 unseen synthetic possessions, the new system recovered 541 complete single-player paths without history. With two players missing and preceding synthetic positions available, it recovered only 273 complete pairs against 307 for the previous control. We retain frozen controls and recommend testing when a change in defensive responsibility warrants changing the inferred identity link.

## 052 · Databall Research Foundations XXIII — Generative Basketball Intelligence, Conditional Defensive Branching and Persistent Player Recovery

[PDF](052/main.pdf) · [LaTeX](052/main.tex) · [Figures](052/) · Code · [infer23](../../implementations/source/foundation/sprint23/infer23.py) · [bench23](../../implementations/source/foundation/sprint23/bench23.py) · 7 pages

The integrated model recovered 291 of 1,200 unseen synthetic pairs throughout eight seconds. It placed 77,383 of 96,000 original-name points within five feet. None of 233 rotation plays survived. The simpler fixed counterpart recovered 318 pairs. Single-player continuity reached 49.17 percent, but single-player error increased. Sampling more paths improved hindsight coverage while failing to produce reliable whole-play estimates. Retain the controls.

## 053 · Databall Research Foundations XXIV — Basketball Observability, Information Requirements and Continuous Possession Recovery

[PDF](053/main.pdf) · [LaTeX](053/main.tex) · [Figures](053/) · Code · [recover24](../../implementations/source/foundation/sprint24/recover24.py) · [metrics24](../../implementations/source/foundation/sprint24/metrics24.py) · 7 pages

With both names and positions known at the start, one further sighting of both players every second recovered 1,131 of 1,200 synthetic possessions offline. Seven additional sightings were enough on point estimates, but rotation recovery was uncertain. Identity swaps at ten percent of observation times reduced one-second recovery from 94.25 to 42.00 percent. We recommend measuring reliable observation gaps before increasing generator capacity. These results describe a controlled simulation, not broadcast accuracy.

## 054 · Databall Research Foundations XXV — Unified Video Perception, Asynchronous Player Tracking and Basketball World-Model Reconstruction

[PDF](054/main.pdf) · [LaTeX](054/main.tex) · [Figures](054/) · Code · [model25](../../implementations/source/foundation/sprint25/model25.py) · [bench25](../../implementations/source/foundation/sprint25/bench25.py) · 7 pages

Can two camera frames per second support uninterrupted recovery of two named players? A synthetic broadcast experiment recovered 629 of 1,200 possessions. Keeping individual sightings raised whole recovery from 37 to 47 percent under linear interpolation. Adding a motion prior and a backward bridge raised it to 52.42 percent. Gaps were common even with distinctive jerseys. Only 278 pairs kept both maximum gaps within a second. We recommend testing faster reacquisition before relying on reconstructed possessions.

## 055 · Databall Research Foundations XXVI — High-Frequency Basketball Perception, Occlusion Recovery and Joint Spatiotemporal Reconstruction

[PDF](055/main.pdf) · [LaTeX](055/main.tex) · [Figures](055/) · Code · [track](../../implementations/source/foundation/sprint26/track.py) · [score](../../implementations/source/foundation/sprint26/score.py) · 7 pages

On 1,200 synthetic possessions, uniform acquisition at five frames per second recovered both original names within five feet throughout 83.75 percent of possessions. This was the lowest tested rate meeting all three goals. Twenty-five frames per second reached 93.50 percent with short optical flow and an offline graph decoder. Uniform timing beat two adaptive policies at a common budget. Live recovery remains unresolved.

## 056 · Databall Research Foundations XXVII — Autonomous Visual Initialization, Learned Basketball Perception and Marker-Free World-Model Reconstruction

[PDF](056/main.pdf) · [LaTeX](056/main.tex) · [Figures](056/) · Code · [recover](../../implementations/source/foundation/sprint27/recover.py) · [run](../../implementations/source/foundation/sprint27/run.py) · 8 pages

Without known starting coordinates the integrated system recovered 674 of 1,200 synthetic possessions, gaining 46.42 percentage points over the previous pipeline on the same footage. It missed all three absolute goals. The strongest exploratory combination kept the earlier forward tracker and the new visual reader. Exact initial locations alone recovered only 53 more possessions.

## 057 · Databall Research Foundations XXVIII — Oracle Experiments, Reconstruction Failure Attribution and Real-World Validation Readiness

[PDF](057/main.pdf) · [LaTeX](057/main.tex) · [Figures](057/) · Code · [factor](../../implementations/source/foundation/sprint28/factor.py) · [score](../../implementations/source/foundation/sprint28/score.py) · 7 pages

Camera calibration gave the largest individual continuity improvement on both frozen trackers. Conditioning on correct matched identities and camera parameters recovered 1,121 of 1,200 synthetic possessions. Adding visible detections recovered 60 more. Even a hindsight selector across eleven existing trajectory candidates recovered only 852. These are conditional limits on an exposed experiment. No real footage was scored.

## 058 · Databall Research Foundations XXIX — Continuous Camera Calibration, Persistent Visual Identity and Joint Basketball Reconstruction

[PDF](058/main.pdf) · [LaTeX](058/main.tex) · [Figures](058/) · Code · [model](../../implementations/source/foundation/sprint29/model.py) · [score](../../implementations/source/foundation/sprint29/score.py) · 7 pages

On 1,200 new synthetic possessions the frozen offline system recovered both players continuously in 1,004 cases, compared with 801 for the previous hybrid. Named accuracy reached 99.39 percent and radial RMSE was 0.98 feet. All three goals passed. A five-component ablation retained more complete possessions. The main unresolved question is when to revise the initial player position using later sightings.

## 059 · Databall Research Foundations XXX — Global Basketball Reconstruction, Selective Initialization and Generalized Visual Intelligence

[PDF](059/main.pdf) · [LaTeX](059/main.tex) · [Figures](059/) · Code · [reconstruct](../../implementations/source/foundation/sprint30/reconstruct.py) · [score](../../implementations/source/foundation/sprint30/score.py) · 8 pages

A tracker can recover more complete possessions while making larger mistakes when it fails. On 1,200 fresh synthetic possessions the new offline system recovered 277, versus 28 for the previous full model. The average of the worst 120 maximum errors rose from 32.31 to 35.95 feet. The new model missed every target. Removing identity memory reduced distance error. Camera estimation and mistaken identity warrant separate interventions before further integration.

## 060 · Databall Research Foundations XXXI — Generalized Camera Intelligence, Identity Correction and Joint Basketball Reconstruction

[PDF](060/main.pdf) · [LaTeX](060/main.tex) · [Figures](060/) · Code · [arena](../../implementations/source/foundation/sprint31/arena.py) · [metrics](../../implementations/source/foundation/sprint31/metrics.py) · 11 pages

On 1,200 unseen synthetic possessions, complete recovery rose from 21.25 to 37.50 percent and catastrophic camera drift fell from 17.85 to 5.28 percent. The worst tenth of maximum errors averaged 28.54 feet. The integrated candidate missed all three goals and worsened named accuracy. Retaining the original identity module recovered 518 possessions, 68 more than the full candidate. A separate factorial experiment shows why better camera estimates alone leave large errors.

## 062 · Databall Research Foundations XXXII — Multi-Hypothesis Player Identity, Global Association and Reliable Basketball Reconstruction

[PDF](062/main.pdf) · [LaTeX](062/main.tex) · [Figures](062/) · Code · [identity](../../implementations/source/foundation/sprint32/identity.py) · [results32](../../implementations/source/foundation/sprint32/results32.py) · 10 pages

How much does reading player numbers help if two teammates disappear together? We compare a frozen visual tracker with a family of offline revisions on 1,200 new synthetic possessions. The decisive test requires every sampled position of both named players to fall within five feet. We measure when a revision destroys an already correct possession and when the remaining errors survive privileged identity information. All conclusions concern generated images and a fixed scoring grid.

## 066 · Databall Research Foundations XXXIII — Learned Trajectory Selection, Occlusion Recovery and Real-World NBA Validation Readiness

[PDF](066/main.pdf) · [LaTeX](066/main.tex) · [Figures](066/) · Code · [recover33](../../implementations/source/foundation/sprint33/recover33.py) · [score33](../../implementations/source/foundation/sprint33/score33.py) · 11 pages

Two teammates cross before a camera overlay. Should the tracker keep their locally read numbers, replace one complete path, or interpolate through a gap? We separate these decisions on 1,200 new synthetic possessions. A frozen reader and camera supply evidence for seven candidate paths, a learned success probability and a mixture of motion bridges. We test the resulting offline policy under original identities. A parallel audit accounts for all 84 historical video identifiers. No provider clip qualified for new scoring.

## 067 · Databall Research Foundations XXXIV — Geometric Camera Intelligence, Visual Recovery and Real-World Validation Clearance

[PDF](067/main.pdf) · [LaTeX](067/main.tex) · [Figures](067/) · Code · [joint34](../../implementations/source/foundation/sprint34/joint34.py) · [score34](../../implementations/source/foundation/sprint34/score34.py) · 11 pages

How much does better camera calibration help when a teammate disappears? On 1,200 frozen synthetic possessions, a combined visual and trajectory system recovered 937 complete pairs of named paths, compared with 844 for the previous system. The paired improvement was 7.75 percentage points with a six-endpoint adjusted interval of 5.42 to 10.08. The most consequential removal was the learned crop reader. Camera initialization and reacquisition reduced severe drift to 0.75%. Only 180 of 310 long-gap possessions passed. Gap-specific disks were narrower and scored better but covered 87.15% against a 90% objective. These findings concern a synthetic renderer. We reconciled a separate historical index and have no authorized new NBA measurements.

## 070 · Databall Research Foundations XXXV — Full-Game Readiness and Ten-Player Possession Recovery

[PDF](070/main.pdf) · [LaTeX](070/main.tex) · [Figures](070/) · Code · [harness](../../implementations/source/foundation/sprint35/harness.py) · [stress](../../implementations/source/foundation/sprint35/stress.py) · 6 pages

Can a tracker that recovers two selected names throughout a possession also recover the other eight? On 1,200 previously exposed synthetic possessions the integrated Sprint 34 model passed 937 two-name tests and 455 ten-name tests. Its predecessor passed 310 ten-name tests. Removing the joint revision yielded 468 successes. The stricter endpoint changes the ordering of the two Sprint 34 variants. We also checked metadata for a San Antonio at Philadelphia broadcast. No game frames or provider coordinates were processed. Real-world transfer remains unmeasured.
