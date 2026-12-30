# Training matrix for all 70 papers

[Training guide](training.md) · [Original source index](INDEX.md) · [Scoring contracts](recipes.md)

Run `uv run --script implementations/train.py 002 --out ../fit-002` from the project root. Substitute any ID below. Supply the listed columns in `NNN.csv` for your own run. The paper link describes the original experiment. The method column describes the compact run.

| Paper | Endpoint | Scope | Method | Required headers |
|---|---|---|---|---|
| [001](../research/studies/001/main.pdf) | First lineup scoring per 100 | original fit | V5 five-head lineup | 001.csv → `split,case,slot,w,home,actual,score,passing,boards,steals,blocks,losses,longrange,creation,finish,defense,inside,emb_pca,decayed,age_prior,uncertainty,injury` |
| [002](../research/studies/002/main.pdf) | Post-move points plus rebounds plus assists | component | Chronological residual projection | 002.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [003](../research/studies/003/main.pdf) | Player minutes | component | V8 participation and workload hurdle | 003.csv → `split,case,season,actual,prior,x1,x2,x3,roster` |
| [004](../research/studies/004/main.pdf) | Arrival production | component | Chronological residual projection | 004.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [005](../research/studies/005/main.pdf) | Mover production | component | Chronological residual projection | 005.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [006](../research/studies/006/main.pdf) | Regulation allocation | component | V8 participation and workload hurdle | 006.csv → `split,case,season,actual,prior,x1,x2,x3,roster` |
| [007](../research/studies/007/main.pdf) | Acquisition surplus in millions | component | V8 Gaussian location and scale | 007.csv → `split,case,season,actual,prior,x1,x2,x3,phase` |
| [008](../research/studies/008/main.pdf) | Production after rotation changes | component | Chronological residual projection | 008.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [009](../research/studies/009/main.pdf) | First fix and continuous identity | component | V19 motion bridge | 009.csv → `split,play,scenario,frame,slot,x,y` |
| [010](../research/studies/010/main.pdf) | Production per scheduled game | component | Chronological residual projection | 010.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [011](../research/studies/011/main.pdf) | Surplus distribution by transaction phase | component | V8 Gaussian location and scale | 011.csv → `split,case,season,actual,prior,x1,x2,x3,phase` |
| [012](../research/studies/012/main.pdf) | Net points per 100 after changes | component | Chronological residual projection | 012.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [013](../research/studies/013/main.pdf) | Integrated losses by target | component | Chronological residual projection | 013.csv → `split,case,season,actual,prior,x1,x2,x3,target` |
| [014](../research/studies/014/main.pdf) | Token continuity through occlusion | component | V19 motion bridge | 014.csv → `split,play,scenario,frame,slot,x,y` |
| [015](../research/studies/015/main.pdf) | Post-move net rating | component | Chronological residual projection | 015.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [016](../research/studies/016/main.pdf) | Annual substitution hazard | adaptation | Logistic or multinomial forecast | 016.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [017](../research/studies/017/main.pdf) | Positive surplus | adaptation | Logistic or multinomial forecast | 017.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [018](../research/studies/018/main.pdf) | Integrated losses by target | component | Chronological residual projection | 018.csv → `split,case,season,actual,prior,x1,x2,x3,target` |
| [019](../research/studies/019/main.pdf) | Named tracks after reassignment | component | V19 motion bridge | 019.csv → `split,play,scenario,frame,slot,x,y` |
| [020](../research/studies/020/main.pdf) | Hidden point recovery versus full paths | component | Graph gap mixture | 020.csv → `split,play,scenario,frame,slot,x,y` |
| [021](../research/studies/021/main.pdf) | Made field goal | adaptation | Logistic or multinomial forecast | 021.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [022](../research/studies/022/main.pdf) | Game participation on observed rows | adaptation | Logistic or multinomial forecast | 022.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [023](../research/studies/023/main.pdf) | Destination retrieval | original fit | Conditional logit, 29 choices | 023.csv → `split,case,option,chosen,strength,star_share,boards,creation,veteran_fit,youth_fit,summer_strength,seller_strength,need_ast,need_reb,gap,activity,links` |
| [024](../research/studies/024/main.pdf) | Structural losses by target | component | Chronological residual projection | 024.csv → `split,case,season,actual,prior,x1,x2,x3,target` |
| [025](../research/studies/025/main.pdf) | Later-provider shot conversion | adaptation | Logistic or multinomial forecast | 025.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [026](../research/studies/026/main.pdf) | Next action category | adaptation | Logistic or multinomial forecast | 026.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [027](../research/studies/027/main.pdf) | Historical game margin | component | Chronological residual projection | 027.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [028](../research/studies/028/main.pdf) | Acquisition surplus in millions | component | Chronological residual projection | 028.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [029](../research/studies/029/main.pdf) | Identity after extended gap | component | Robust gap mixture | 029.csv → `split,play,scenario,frame,slot,x,y` |
| [030](../research/studies/030/main.pdf) | Game margin | component | Chronological residual projection | 030.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [031](../research/studies/031/main.pdf) | Player reliability between game halves | adaptation | Dual ridge half-sample reliability | 031.csv → `split,case,season,actual,prior,x1,x2,x3,defense,second_offense,second_defense` |
| [032](../research/studies/032/main.pdf) | Scoring in unfamiliar groups | component | Chronological residual projection | 032.csv → `split,case,season,actual,prior,x1,x2,x3,w` |
| [033](../research/studies/033/main.pdf) | Margin interval calibration | component | Chronological residual projection | 033.csv → `split,case,season,actual,prior,x1,x2,x3` |
| [034](../research/studies/034/main.pdf) | Player detection at fixed matching threshold | adaptation | Proposal calibration using logistic regression | 034.csv → `image,proposal,confidence,contrast,split,matched,truth` |
| [035](../research/studies/035/main.pdf) | Initialization versus retention | component | Robust gap mixture | 035.csv → `split,play,scenario,frame,slot,x,y` |
| [036](../research/studies/036/main.pdf) | Same-name position hits and continuity | component | V26 masked graph | 036.csv → `split,play,scenario,frame,slot,x,y` |
| [037](../research/studies/037/main.pdf) | Hindsight upper bound on recovery | component | V26 masked graph | 037.csv → `split,play,scenario,frame,slot,x,y` |
| [038](../research/studies/038/main.pdf) | Outcome rescoring on common cases | component | Chronological residual projection | 038.csv → `split,case,season,actual,prior,x1,x2,x3,w` |
| [039](../research/studies/039/main.pdf) | Hidden player errors | component | JEPA, single seed and mask | 039.csv → `split,play,scenario,frame,slot,x,y` |
| [040](../research/studies/040/main.pdf) | Never-visible player error | component | Relational trajectory mixture | 040.csv → `split,play,scenario,frame,slot,x,y` |
| [041](../research/studies/041/main.pdf) | Shuffled roster error | component | Temporal opponent convolution | 041.csv → `split,play,scenario,frame,slot,x,y` |
| [042](../research/studies/042/main.pdf) | Eight-second player survival | component | Temporal ridge | 042.csv → `split,play,scenario,frame,slot,x,y` |
| [043](../research/studies/043/main.pdf) | Whole path under identity uncertainty | component | Dilated expert | 043.csv → `split,play,scenario,frame,slot,x,y` |
| [044](../research/studies/044/main.pdf) | Path transfer across generators | component | Cold-start temporal transfer | 044.csv → `split,play,scenario,frame,slot,x,y` |
| [045](../research/studies/045/main.pdf) | Recovery under behavior changes | component | Cold-start intent network | 045.csv → `split,play,scenario,frame,slot,x,y` |
| [046](../research/studies/046/main.pdf) | Recovery by tactic | component | Hierarchical waypoint head | 046.csv → `split,play,scenario,frame,slot,x,y` |
| [047](../research/studies/047/main.pdf) | Worst decile migration | component | Recurrent reaction | 047.csv → `split,play,scenario,frame,slot,x,y` |
| [048](../research/studies/048/main.pdf) | Continuity under roster permutation | component | Equivariant graph | 048.csv → `split,play,scenario,frame,slot,x,y` |
| [049](../research/studies/049/main.pdf) | Routing by rotation type | component | Defensive memory | 049.csv → `split,play,scenario,frame,slot,x,y` |
| [050](../research/studies/050/main.pdf) | Original identity with two missing players | component | Identity rank network | 050.csv → `split,play,scenario,frame,slot,x,y` |
| [051](../research/studies/051/main.pdf) | Switched versus trapped paths | component | Continuity blend | 051.csv → `split,play,scenario,frame,slot,x,y` |
| [052](../research/studies/052/main.pdf) | Conditional pair recovery | component | Conditional generator and vector field | 052.csv → `split,play,scenario,frame,slot,x,y` |
| [053](../research/studies/053/main.pdf) | Recovery by observation schedule | component | Continuity blend | 053.csv → `split,play,scenario,frame,slot,x,y` |
| [054](../research/studies/054/main.pdf) | Offline recovery after sparse views | component | Motion bridge | 054.csv → `split,play,scenario,frame,slot,x,y` |
| [055](../research/studies/055/main.pdf) | Reacquisition across sample rates | component | Temporal attention | 055.csv → `split,play,scenario,frame,slot,x,y` |
| [056](../research/studies/056/main.pdf) | Recovery from visual initialization | component | Temporal attention with initial gap | 056.csv → `split,play,scenario,frame,slot,x,y` |
| [057](../research/studies/057/main.pdf) | Oracle intervention gain | component | Continuity blend | 057.csv → `split,play,scenario,frame,slot,x,y` |
| [058](../research/studies/058/main.pdf) | Continuous recovery under camera movement | component | Geometric regression head | 058.csv → `split,play,scenario,frame,slot,x,y` |
| [059](../research/studies/059/main.pdf) | Worst tenth of maximum misses | component | Temporal attention | 059.csv → `split,play,scenario,frame,slot,x,y` |
| [060](../research/studies/060/main.pdf) | Reconstruction by camera regime | component | Geometric regression head | 060.csv → `split,play,scenario,frame,slot,x,y` |
| [061](../research/studies/061/main.pdf) | Scoring and attempts per 100 | accounting | Matched on/off counts | 061.csv → `split,id,i,j,game,arm,n,points,attempts,fg,dunk,rim,cut,layup,lob,direct,total,src` |
| [062](../research/studies/062/main.pdf) | Identity revision wins and losses | component | Learned path selection | 062.csv → `split,play,scenario,frame,slot,x,y` |
| [063](../research/studies/063/main.pdf) | Value per attempt and execution | adaptation | Pooled recipient conversion prior | 063.csv → `split,id,i,j,game,arm,n,points,attempts,fg,dunk,rim,cut,layup,lob,direct,total,src` |
| [064](../research/studies/064/main.pdf) | Dunk frequency and direct assist credit | original component | Zone offsets plus matched dunk counts | 064.csv → `split,id,i,j,game,arm,n,points,attempts,fg,dunk,rim,cut,layup,lob,direct,total,src`<br>064-shots.csv → `split,case,j,z,hit,prior` |
| [065](../research/studies/065/main.pdf) | Held-game directional replication | accounting | Discovery and later game sign tests | 065.csv → `split,id,i,j,game,arm,n,points,attempts,fg,dunk,rim,cut,layup,lob,direct,total,src` |
| [066](../research/studies/066/main.pdf) | Choosing a path after crossing | component | Learned path selection | 066.csv → `split,play,scenario,frame,slot,x,y` |
| [067](../research/studies/067/main.pdf) | Joint calibration and trajectory gain | component | Geometric regression head | 067.csv → `split,play,scenario,frame,slot,x,y` |
| [068](../research/studies/068/main.pdf) | Top-50 practical repeats | original fit | Five hierarchical negative-binomial fits | 068.csv → `split,id,i,j,game,arm,n,points,attempts,fg,dunk,rim,cut,layup,lob,direct,total,src` |
| [069](../research/studies/069/main.pdf) | Scoring redistribution | accounting | Signed team displacement | 069.csv → `split,id,i,j,game,arm,n,points,attempts,fg,dunk,rim,cut,layup,lob,direct,total,src,shots,throws,losses,fta,credited,opp` |
| [070](../research/studies/070/main.pdf) | Full roster continuity | component | Ten-slot continuity blend | 070.csv → `split,play,scenario,frame,slot,x,y` |
