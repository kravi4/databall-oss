# All 70 evaluation recipes

[Quickstart and assumptions](replay.md) · [Original code](INDEX.md) · [Experiment template](../docs/experiment.md)

Choose a paper number in the command below. Add `--inputs ../tables` for your own prepared data. Use a new output directory each time. The two model names describe the contrast from the study. The example data contain simulated predictions.

```bash
uv run --script implementations/reproduce.py 069 --out ../demo-069
```

The last column gives one regression check per paper from the seeded example. Differences use challenger minus reference. These numbers describe fictional examples only.

| Paper | Endpoint | Reference → challenger | CSV layout | Synthetic check |
|---|---|---|---|---|
| [001](../research/studies/001/main.pdf) | [First lineup scoring per 100](source/veteran/skills_v5/model.py) | Earlier representation → Interaction ensemble | [weighted](#weighted) | rmse difference -0.0751938 |
| [002](../research/studies/002/main.pdf) | [Post-move points plus rebounds plus assists](source/veteran/skills_v6/tactics.py) | Arrival benchmark → Tactical measurement | [rmse](#rmse) | rmse difference -0.130915 |
| [003](../research/studies/003/main.pdf) | [Player minutes](source/veteran/skills_v7/opportunity.py) | Pooled rotation → Participation × conditional minutes | [minutes](#minutes) | rmse difference -0.776025 |
| [004](../research/studies/004/main.pdf) | [Arrival production](source/veteran/skills_v8/states.py) | Static ability → Persistent ability | [rmse](#rmse) | rmse difference -0.14003 |
| [005](../research/studies/005/main.pdf) | [Mover production](source/veteran/skills_v8/trial.py) | Prior ability → Ability × new environment | [rmse](#rmse) | rmse difference -0.116658 |
| [006](../research/studies/006/main.pdf) | [Regulation allocation](source/veteran/skills_v8/rotation.py) | Unconstrained workload → Budget projection | [minutes](#minutes) | rmse difference -1.43442 |
| [007](../research/studies/007/main.pdf) | [Acquisition surplus in millions](source/veteran/skills_v8/risk.py) | Empirical draws → Gaussian draws | [draws](#draws) | CRPS difference -0.211299 |
| [008](../research/studies/008/main.pdf) | [Production after rotation changes](source/veteran/skills_v8/combined.py) | Baseline minutes input → Simulated minutes input | [rmse](#rmse) | rmse difference -0.141042 |
| [009](../research/studies/009/main.pdf) | [First fix and continuous identity](source/tracking/v19/run19.py) | Original track → Motion bridge | [span](#span) | correct starts difference 4 |
| [010](../research/studies/010/main.pdf) | [Production per scheduled game](source/veteran/skills_v9/joint.py) | Independent forecast → Dependence correction | [rmse](#rmse) | rmse difference -0.166193 |
| [011](../research/studies/011/main.pdf) | [Surplus distribution by transaction phase](source/veteran/skills_v9/calibration.py) | Uncalibrated draws → Phase-calibrated draws | [draws](#draws) | CRPS difference -0.124171 |
| [012](../research/studies/012/main.pdf) | [Net points per 100 after changes](source/veteran/skills_v9/simulate.py) | Adjusted plus-minus → Structural correction | [rmse](#rmse) | rmse difference -0.171606 |
| [013](../research/studies/013/main.pdf) | [Integrated losses by target](source/veteran/skills_v9/integrate.py) | V8 → Joint correction | [panel](#panel) | targets with lower RMSE 8 |
| [014](../research/studies/014/main.pdf) | [Token continuity through occlusion](source/tracking/v20/run20.py) | V19 → Distilled appearance | [span](#span) | retained span difference 1 |
| [015](../research/studies/015/main.pdf) | [Post-move net rating](source/veteran/skills_v10/defense.py) | Roster benchmark → Defense correction | [rmse](#rmse) | rmse difference -0.115055 |
| [016](../research/studies/016/main.pdf) | [Annual substitution hazard](source/veteran/skills_v10/rotation.py) | Constant hazard → Clock hazard | [annual](#annual) | brier difference -0.0564242 |
| [017](../research/studies/017/main.pdf) | [Positive surplus](source/veteran/skills_v10/economics.py) | Uncalibrated probability → Phase calibration | [binary](#binary) | brier difference -0.0725234 |
| [018](../research/studies/018/main.pdf) | [Integrated losses by target](source/veteran/skills_v10/integrate.py) | V9 → Defense and opportunity | [panel](#panel) | targets with lower RMSE 9 |
| [019](../research/studies/019/main.pdf) | [Named tracks after reassignment](source/tracking/v21/run21.py) | Frozen control → Two-state reassignment | [span](#span) | retained span difference 1 |
| [020](../research/studies/020/main.pdf) | [Hidden point recovery versus full paths](source/tracking/v22/run22.py) | Prior motion → Gap bridge | [span](#span) | hit rate difference 0.005 |
| [021](../research/studies/021/main.pdf) | [Made field goal](source/veteran/skills_v11/spatial.py) | Location model → Average defender distance | [binary](#binary) | brier difference -0.0422695 |
| [022](../research/studies/022/main.pdf) | [Game participation on observed rows](source/veteran/skills_v11/coaching.py) | Previous participation → State filter | [binary](#binary) | brier difference -0.0405348 |
| [023](../research/studies/023/main.pdf) | [Destination retrieval](source/veteran/skills_v11/market.py) | Baseline choice → Market choice | [rank](#rank) | top5 difference 0.4 |
| [024](../research/studies/024/main.pdf) | [Structural losses by target](source/veteran/skills_v11/integrate.py) | Earlier selector → Roster insertion | [panel](#panel) | targets with lower RMSE 8 |
| [025](../research/studies/025/main.pdf) | [Later-provider shot conversion](source/veteran/skills_v12/measurement.py) | Original time → Corrected time | [binary](#binary) | brier difference -0.0404053 |
| [026](../research/studies/026/main.pdf) | [Next action category](source/veteran/skills_v12/dynamics.py) | Static policy → History-aware policy | [multi](#multi) | brier difference -0.0408785 |
| [027](../research/studies/027/main.pdf) | [Historical game margin](source/veteran/skills_v12/monitor.py) | Schedule control → Logged margin forecast | [interval](#interval) | rmse difference -0.0743439 |
| [028](../research/studies/028/main.pdf) | [Acquisition surplus in millions](source/veteran/skills_v12/market.py) | Phase distribution → Stochastic insertion | [rmse](#rmse) | rmse difference -0.103971 |
| [029](../research/studies/029/main.pdf) | [Identity after extended gap](source/tracking/v23/run23.py) | V22 → Jersey history | [span](#span) | retained span difference 1 |
| [030](../research/studies/030/main.pdf) | [Game margin](source/veteran/skills_v13/strength.py) | Decayed schedule → Dynamic strength | [rmse](#rmse) | rmse difference -0.179901 |
| [031](../research/studies/031/main.pdf) | [Player reliability between game halves](source/veteran/skills_v13/features.py) | Offense → Defense | [stability](#stability) | offense correlation 0.720804 |
| [032](../research/studies/032/main.pdf) | [Scoring in unfamiliar groups](source/veteran/skills_v13/features.py) | Additive lineup → Pair interactions | [weighted](#weighted) | rmse difference -0.0620968 |
| [033](../research/studies/033/main.pdf) | [Margin interval calibration](source/veteran/skills_v13/live.py) | Prior schedule → Updated schedule | [interval](#interval) | interval coverage 0.883333 |
| [034](../research/studies/034/main.pdf) | [Player detection at fixed matching threshold](source/tracking/v24/run24.py) | Frozen detector → New detector | [detection](#detection) | F1 difference 0.0858396 |
| [035](../research/studies/035/main.pdf) | [Initialization versus retention](source/tracking/v25/run25.py) | V24 → V25 | [span](#span) | correct starts difference 4 |
| [036](../research/studies/036/main.pdf) | [Same-name position hits and continuity](source/tracking/v26/run26.py) | V25 → Relative geometry | [span](#span) | hit rate difference 0.005 |
| [037](../research/studies/037/main.pdf) | [Hindsight upper bound on recovery](source/tracking/v27/run27.py) | Frozen path → Ensemble path | [span](#span) | hindsight recoveries 10 |
| [038](../research/studies/038/main.pdf) | [Outcome rescoring on common cases](source/warehouse/history_ab/models.py) | Original history → Revised history | [history](#history) | RMSE difference -0.133746 |
| [039](../research/studies/039/main.pdf) | [Hidden player errors](source/foundation/sprint10/sim.py) | Interpolation → Latent prediction | [masked](#masked) | RMSE difference (ft) -0.944869 |
| [040](../research/studies/040/main.pdf) | [Never-visible player error](source/foundation/sprint11/model.py) | Prior predictor → Mixture predictor | [single](#single) | RMSE difference (ft) -0.713735 |
| [041](../research/studies/041/main.pdf) | [Shuffled roster error](source/foundation/sprint12/learn.py) | Frozen comparator → Dynamic assignment | [single](#single) | RMSE difference (ft) -0.869527 |
| [042](../research/studies/042/main.pdf) | [Eight-second player survival](source/foundation/sprint13/model13.py) | Previous predictor → Temporal ensemble | [single](#single) | continuity difference 0.166667 |
| [043](../research/studies/043/main.pdf) | [Whole path under identity uncertainty](source/foundation/sprint14/identity.py) | Frozen model → Identity-aware model | [single](#single) | continuity difference 0.416667 |
| [044](../research/studies/044/main.pdf) | [Path transfer across generators](source/foundation/sprint15/infer15.py) | Within-domain rule → Transfer estimator | [single](#single) | continuity difference 0.25 |
| [045](../research/studies/045/main.pdf) | [Recovery under behavior changes](source/foundation/sprint16/joint16.py) | Frozen predictor → Behavior model | [single](#single) | RMSE difference (ft) -0.698181 |
| [046](../research/studies/046/main.pdf) | [Recovery by tactic](source/foundation/sprint17/forecast17.py) | Direct predictor → Intention model | [single](#single) | RMSE difference (ft) -0.494274 |
| [047](../research/studies/047/main.pdf) | [Worst decile migration](source/foundation/sprint18/filter18.py) | Previous estimator → Tail-aware estimator | [single](#single) | tail overlap 0 |
| [048](../research/studies/048/main.pdf) | [Continuity under roster permutation](source/foundation/sprint19/model19.py) | Index-sensitive estimator → Equivariant prediction | [single](#single) | continuity difference 0 |
| [049](../research/studies/049/main.pdf) | [Routing by rotation type](source/foundation/sprint20/joint20.py) | Previous estimator → Routed estimate | [single](#single) | RMSE difference (ft) -1.19793 |
| [050](../research/studies/050/main.pdf) | [Original identity with two missing players](source/foundation/sprint21/identity21.py) | No prefix → History prefix | [pair](#pair) | continuity difference 0.0833333 |
| [051](../research/studies/051/main.pdf) | [Switched versus trapped paths](source/foundation/sprint22/fit22.py) | Fixed counterpart → Adaptive counterpart | [pair](#pair) | continuity difference 0 |
| [052](../research/studies/052/main.pdf) | [Conditional pair recovery](source/foundation/sprint23/infer23.py) | Fixed assignment → Generative forecast | [pair](#pair) | continuity difference 0 |
| [053](../research/studies/053/main.pdf) | [Recovery by observation schedule](source/foundation/sprint24/recover24.py) | Initial positions → Repeated sightings | [pair](#pair) | continuity difference 0.416667 |
| [054](../research/studies/054/main.pdf) | [Offline recovery after sparse views](source/foundation/sprint25/model25.py) | Linear interpolation → Backward bridge | [pair](#pair) | continuity difference 0.166667 |
| [055](../research/studies/055/main.pdf) | [Reacquisition across sample rates](source/foundation/sprint26/track.py) | Lower frequency → Higher frequency | [pair](#pair) | continuity difference 0.166667 |
| [056](../research/studies/056/main.pdf) | [Recovery from visual initialization](source/foundation/sprint27/recover.py) | Initial detector → Joint repair | [pair](#pair) | continuity difference 0.166667 |
| [057](../research/studies/057/main.pdf) | [Oracle intervention gain](source/foundation/sprint28/factor.py) | Frozen tracker → Oracle-assisted tracker | [pair](#pair) | continuity difference 0.416667 |
| [058](../research/studies/058/main.pdf) | [Continuous recovery under camera movement](source/foundation/sprint29/model.py) | Prior hybrid → Offline calibration | [pair](#pair) | continuity difference 0.166667 |
| [059](../research/studies/059/main.pdf) | [Worst tenth of maximum misses](source/foundation/sprint30/reconstruct.py) | Prior reconstruction → Global reconstruction | [pair](#pair) | tail difference (ft) 1.0127 |
| [060](../research/studies/060/main.pdf) | [Reconstruction by camera regime](source/foundation/sprint31/arena.py) | Original camera → Generalized camera | [pair](#pair) | tail difference (ft) 1.85056 |
| [061](../research/studies/061/main.pdf) | [Scoring and attempts per 100](source/basketball_intelligence/bi17/study.py) | Teammate absent → Teammate present | [volume](#volume) | points100 lift -3.1401 |
| [062](../research/studies/062/main.pdf) | [Identity revision wins and losses](source/foundation/sprint32/identity.py) | Frozen path → Revised identity | [pair](#pair) | continuity difference 0.5 |
| [063](../research/studies/063/main.pdf) | [Value per attempt and execution](source/basketball_intelligence/bi18/shots.py) | Teammate absent → Teammate present | [efficiency](#efficiency) | value lift 0.209259 |
| [064](../research/studies/064/main.pdf) | [Dunk frequency and direct assist credit](source/basketball_intelligence/bi19/shooting.py) | Teammate absent → Teammate present | [finishing](#finishing) | dunks100 lift 1.44928 |
| [065](../research/studies/065/main.pdf) | [Held-game directional replication](source/basketball_intelligence/bi20/analysis.py) | Magnitude ordering → Support-aware ordering | [search](#search) | shortlist repeat difference -2 |
| [066](../research/studies/066/main.pdf) | [Choosing a path after crossing](source/foundation/sprint33/recover33.py) | Local reader → Learned selection | [pair](#pair) | continuity difference 0.583333 |
| [067](../research/studies/067/main.pdf) | [Joint calibration and trajectory gain](source/foundation/sprint34/joint34.py) | Frozen reader → Joint estimator | [pair](#pair) | continuity difference 0.333333 |
| [068](../research/studies/068/main.pdf) | [Top-50 practical repeats](source/basketball_intelligence/bi21/fit.py) | Global utility → Interleaved utility | [balanced](#balanced) | shortlist repeat difference -3 |
| [069](../research/studies/069/main.pdf) | [Scoring redistribution](source/basketball_intelligence/bi22/collective.py) | Recipient change → Whole team change | [collective](#collective) | offset pairs 1 |
| [070](../research/studies/070/main.pdf) | [Full roster continuity](source/foundation/sprint35/harness.py) | Frozen paths → Alternative paths | [ten](#ten) | pair passes missed by full roster 4 |

## CSV headers

Files use three-digit paper numbers, for example `069.csv`. Keep these exact field names. See the [field definitions and exclusions](replay.md) before preparing data.

### annual

016

```csv
case,actual,control,candidate,season
```

### balanced

068

```csv
id,channel,delta,se,mass,games,ess,pos,neg,held,held_mass,held_games,held_ess,held_pos,held_neg,novel,theta,sigma,scale
```

### binary

017, 021, 022, 025

```csv
case,actual,control,candidate
```

### collective

069

```csv
id,game_id,opp,mass,total,shots,throws,losses,src,rec,fta,fga,credited
```

### detection

034

```csv
image,truth,ref_hits,ref_boxes,alt_hits,alt_boxes
```

### draws

007, 011

```csv
case,draw,phase,actual,control,candidate
```

### efficiency

063

```csv
id,game,arm,n,points,attempts,fg,expected,dunks,direct
```

### finishing

064

```csv
id,game,arm,n,points,attempts,fg,expected,dunks,direct
```

### history

038

```csv
case,actual,control,candidate,w,season
```

### interval

027, 033

```csv
case,actual,control,candidate,lower,upper,issued,closed
```

### masked

039

```csv
play,scenario,frame,slot,hidden,x,y,rx,ry,ax,ay
```

### minutes

003, 006

```csv
case,actual,control,candidate,roster
```

### multi

026

```csv
case,option,actual,control,candidate
```

### pair

050, 051, 052, 053, 054, 055, 056, 057, 058, 059, 060, 062, 066, 067

```csv
play,scenario,frame,slot,hidden,x,y,rx,ry,ax,ay
```

### panel

013, 018, 024

```csv
case,actual,control,candidate,target
```

### rank

023

```csv
case,option,actual,control,candidate
```

### rmse

002, 004, 005, 008, 010, 012, 015, 028, 030

```csv
case,actual,control,candidate
```

### search

065

```csv
id,channel,delta,se,mass,games,ess,pos,neg,held,held_mass,held_games,held_ess,held_pos,held_neg,novel
```

### single

040, 041, 042, 043, 044, 045, 046, 047, 048, 049

```csv
play,scenario,frame,slot,hidden,x,y,rx,ry,ax,ay
```

### span

009, 014, 019, 020, 029, 035, 036, 037

```csv
span,frame,x,y,rx,ry,ax,ay,ref_valid,alt_valid,ref_token,alt_token
```

### stability

031

```csv
case,control,candidate,second_offense,second_defense
```

### ten

070

```csv
play,scenario,frame,slot,hidden,x,y,rx,ry,ax,ay
```

### volume

061

```csv
id,game,arm,n,points,attempts,fg,expected,dunks,direct
```

### weighted

001, 032

```csv
case,actual,control,candidate,w
```
