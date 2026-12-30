# Broadcast tracking

[All papers](README.md) · [Research home](../README.md)

## 009 · Why NBA broadcast tracking loses players during a possession

[PDF](009/main.pdf) · [LaTeX](009/main.tex) · [Figures](009/) · Code · [run19](../../implementations/source/tracking/v19/run19.py) · [evaluate](../../implementations/source/tracking/v19/evaluate.py) · 6 pages

We test whether clock transitions, court lines, foot points, appearance and short motion bridges improve continuous NBA player tracking. Across 84 clips, 12 strict windows contain 80 eligible player spans. The full candidate starts 27 spans correctly and retains five. The incumbent starts 25 and retains the same five. Issued precision falls from 50.99 to 49.84 percent. Position error is the first failure in 58 spans. When missing coordinates are simulated on a separate optical feed, a learned bridge improves short-gap accuracy, yet only four of 22 new broadcast estimates meet its nominal 90 percent radius. We retain the incumbent for research and withhold tactical use.

## 014 · Can a broadcast follow the same NBA player through an entire possession?

[PDF](014/main.pdf) · [LaTeX](014/main.tex) · [Figures](014/) · Code · [run20](../../implementations/source/tracking/v20/run20.py) · [evaluate](../../implementations/source/tracking/v20/evaluate.py) · 7 pages

A single erroneous switch can send a scouting analyst to the wrong player. We evaluate whether distilled player masks, a camera correction, jersey evidence, native video sampling and a motion reliability gate improve complete named-player trajectories. The frozen comparison uses 84 broadcast clips and 80 eligible player spans. We separate agreement with automatically generated labels from independent localization accuracy. The combined system retains 5 complete trajectories compared with 5 for V17. Its issued precision is 50.82 percent. The seven games are development material. No new independent broadcast test supports deployment.

## 019 · Can a tracker preserve player identity across a basketball possession?

[PDF](019/main.pdf) · [LaTeX](019/main.tex) · [Figures](019/) · Code · [run21](../../implementations/source/tracking/v21/run21.py) · [evaluate](../../implementations/source/tracking/v21/evaluate.py) · 7 pages

On 84 broadcast clips, a two-state reassignment model changes thousands of player estimates but retains just five of 80 continuous player spans, exactly those retained by the incumbent. The full model loses 2,603 correct positions. Within changed cases, 2,800 correct observations become incorrect and 117 improve. A retrospective smoother gains 167 hits over the incumbent without adding a single held span. Nearest-opponent disagreement rises from 43.86 to 49.80 percent on shared frames. We retain the incumbent for research and withhold tactical recommendations. Repeated use of seven games and missing independent visual annotations restrict the scope of the conclusions.

## 020 · When does filling a gap preserve a basketball possession?

[PDF](020/main.pdf) · [LaTeX](020/main.tex) · [Figures](020/) · Code · [run22](../../implementations/source/tracking/v22/run22.py) · [evaluate](../../implementations/source/tracking/v22/evaluate.py) · 6 pages

A motion model reduced mean position error from 2.28 to 1.32 feet when we hid individual players between known optical endpoints. On 528 missing broadcast observations the direction reversed. Mean error rose from 21.21 to 21.51 feet. Across 84 historical clips our complete system gained 232 correct positions over V17 and preserved exactly the same five of 80 player spans. No complete ten-player window passed. We reject promotion and identify where independent visual evidence is most valuable.

## 029 · Can more jersey history and robust motion recover a defender through a screen?

[PDF](029/main.pdf) · [LaTeX](029/main.tex) · [Figures](029/) · Code · [run23](../../implementations/source/tracking/v23/run23.py) · [evaluate](../../implementations/source/tracking/v23/evaluate.py) · 6 pages

Across 84 archived NBA broadcast clips, V23 preserved the correct named trajectory in five of 80 strict player spans, the same five as V17. Framewise assignment using temporal jersey votes destroyed 524 hits and recovered 20. Smoothing spread smaller changes to adjacent frames. A graph model trained with noisy endpoints reduced mean error on 528 natural gaps by 0.23 feet against linear interpolation, with a paired interval spanning zero. It recovered six fewer positions within five feet. In a separate Spanish league experiment, adding five feet of noise per coordinate reduced nearest-defender agreement from 94 to 61 percent. We reject automatic reassignment and withhold tactical attribution.

## 034 · From player detection to continuous tracking

[PDF](034/main.pdf) · [LaTeX](034/main.tex) · [Figures](034/) · Code · [run24](../../implementations/source/tracking/v24/run24.py) · [evaluate](../../implementations/source/tracking/v24/evaluate.py) · 6 pages

We measured player detection and court landmarks on newly acquired labeled basketball images and evaluated a conservative identity policy on 84 cached NBA clips. The strongest frozen detector matched 377 of 437 labeled players in 48 test images. A small court network reduced median normalized error from 0.082 to 0.035 but increased the ninetieth percentile. In seven historical games the new identity policy made zero exchanges and matched a no-exchange control exactly. Five of 80 player spans survived. The two experiments lack a common video test game. We retain V17 for offline research and reject tactical use.

## 035 · Where continuous NBA tracking breaks

[PDF](035/main.pdf) · [LaTeX](035/main.tex) · [Figures](035/) · Code · [run25](../../implementations/source/tracking/v25/run25.py) · [evaluate](../../implementations/source/tracking/v25/evaluate.py) · 6 pages

We tested initialization, timing, court projection, identity continuity and basketball recovery in 84 cached broadcast clips. Five of 80 named player spans survived, unchanged from V17 through V24. V25 improved first observations from 28 to 29 versus V24 while losing 107 correct positions. A separate native experiment improved agreement with an existing detector from 0.698 to 0.869 F1. In a held matchup, image registration markedly reduced the median transfer error of visible landmarks. Neither experiment establishes absolute player position. We reject advancement and identify the minimum paired evidence needed for a new test.

## 036 · When relative geometry fails to recover a possession

[PDF](036/main.pdf) · [LaTeX](036/main.tex) · [Figures](036/) · Code · [run26](../../implementations/source/tracking/v26/run26.py) · [evaluate](../../implementations/source/tracking/v26/evaluate.py) · 6 pages

Can basketball shape stabilize named trajectories when the camera moves? We tested a masked interaction encoder, learned time correction, global exchange search, regularized projection offsets and cached visual evidence on 84 broadcast measurement sequences. The combined system improved 155 individual position decisions against the frozen control. It recovered no additional complete spans. In a separate video experiment denser direct observation improved detector agreement while increasing runtime. Performance remains inadequate for tactical attribution. We retain V17 for offline research.

## 037 · What can an ensemble recover from NBA broadcasts?

[PDF](037/main.pdf) · [LaTeX](037/main.tex) · [Figures](037/) · Code · [run27](../../implementations/source/tracking/v27/run27.py) · [evaluate](../../implementations/source/tracking/v27/evaluate.py) · 6 pages

We asked whether historical systems contain complementary player positions sufficient to recover complete basketball possessions. Even an evaluator choosing the best same-name point at every instant from four releases, without requiring token continuity, reconstructed only five of 80 spans. The learned pipeline retained the same five. A reference-selected time shift and identity relinking together recovered 18. Across 84 clips the pipeline gained 167 five-foot hits over V17 but lost 198 versus V18. We reject replacement and identify a specific need for independent temporal and visual evidence.
