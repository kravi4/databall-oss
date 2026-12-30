# Teammate impact

[All papers](README.md) · [Research home](../README.md)

## 061 · Who takes the shots when a teammate plays? A private twelve-season study of NBA scoring volume

[PDF](061/main.pdf) · [LaTeX](061/main.tex) · [Figures](061/) · Code · [study](../../implementations/source/basketball_intelligence/bi17/study.py) · [analyze](../../implementations/source/basketball_intelligence/bi17/analyze.py) · 5 pages

We compare the same recipient's scoring and shot volume with a teammate on and off the court. In 2014–15 through 2025–26, 46,427 directed team-season pairs met raw support thresholds in strict regular-season games. Requiring within-game overlap at the same position count left 21,676 supported matched records. In a prespecified San Antonio example, all three guards attempted fewer shots alongside Victor Wembanyama. Two of the three scoring intervals included zero. These estimates describe recorded possessions. They do not identify player value, efficiency or a causal effect.

## 063 · Fewer attempts, different shots? Separating teammate shot mix, conversion and team scoring

[PDF](063/main.pdf) · [LaTeX](063/main.tex) · [Figures](063/) · Code · [shots](../../implementations/source/basketball_intelligence/bi18/shots.py) · [pairs](../../implementations/source/basketball_intelligence/bi18/pairs.py) · 6 pages

A change in scoring volume can conceal a change in opportunity. We split field-goal efficiency into expected shot value and residual conversion over twelve NBA seasons. Of 21,676 supported strict regular-season role comparisons, 19,196 also supplied enough attempts. Alongside Victor Wembanyama, Stephon Castle took 5.6 fewer attempts per 100 possessions and his modeled value rose by 0.143 points per attempt. His estimated conversion residual barely moved. Missing geometry and weak overlap under closer lineup matching limit interpretation. We find no reliable team scoring difference across the nine prespecified diagnostics after multiplicity adjustment.

## 064 · Where did Castle get his dunks? Tracing offensive advantages through twelve NBA seasons

[PDF](064/main.pdf) · [LaTeX](064/main.tex) · [Figures](064/) · Code · [shooting](../../implementations/source/basketball_intelligence/bi19/shooting.py) · [chain](../../implementations/source/basketball_intelligence/bi19/chain.py) · 6 pages

A guard can take fewer shots overall while taking more dunks per possession. Across 43 matched San Antonio games, Stephon Castle took 2.71 recorded dunk attempts per 100 offensive possessions with Victor Wembanyama versus 0.68 without him. Eight of twenty on-court dunk attempts carried Wembanyama assist credits. A wider definition of close attempts gave a less precise difference. Across the league, adding player effects to a shot model improved Brier loss by 0.00047, below our practical margin. Adding historical teammate edges to adjusted plus-minus worsened next-season team predictions. The records support a targeted review of cuts and lobs. They cannot establish defensive attraction or the value of an unchosen pass.

## 065 · Can a league-wide search rediscover Castle? A private analyst for NBA finishing relationships

[PDF](065/main.pdf) · [LaTeX](065/main.tex) · [Figures](065/) · Code · [analysis](../../implementations/source/basketball_intelligence/bi20/analysis.py) · [search](../../implementations/source/basketball_intelligence/bi20/search.py) · 6 pages

We searched 23,075 ordered teammate records across twelve NBA seasons for changes in five recorded finishes. Of 115,375 hypotheses, 89,346 supported a directional test. No relationship survived the full dependent-test correction. The locked ranking recovered the known Wembanyama–Castle contrast at position 8,322 overall and 991 among dunks. Of the top 50 candidates, 49 involved close twos. Only 23 repeated in the same direction by at least one event per 100 held-out possessions. The analyst is useful for retrieving plays. Its ranking needs further validation before it can prioritize rarer mechanisms reliably.

## 068 · Which teammate relationships deserve a closer look? A twelve-season test of NBA scouting shortlists

[PDF](068/main.pdf) · [LaTeX](068/main.tex) · [Figures](068/) · Code · [fit](../../implementations/source/basketball_intelligence/bi21/fit.py) · [rank](../../implementations/source/basketball_intelligence/bi21/rank.py) · 6 pages

A scout with fifty investigations to allocate can choose between recurring changes in close shots and a broader set of finishing patterns. We replayed 115,375 directional hypotheses on historical NBA possessions. Interleaving five channels preserved 23 practical repeats among fifty leads while expanding coverage from two channels to five. The paired interval included substantial harm. Ranking by estimated practical probability yielded 32 repeats but concentrated 48 leads in close shots. A subsequent search restricted to repeated assist credits yielded 31 across five channels. This last comparison is hypothesis generation. None passed the inherited full-family correction.

## 069 · When does a better finish travel to the scoreboard? Matched teammate and lineup accounting in the NBA

[PDF](069/main.pdf) · [LaTeX](069/main.tex) · [Figures](069/) · Code · [collective](../../implementations/source/basketball_intelligence/bi22/collective.py) · [transfer](../../implementations/source/basketball_intelligence/bi22/transfer.py) · 6 pages

We ask whether a scouting lead about one teammate survives a change of denominator to the entire offense. Across twelve historical seasons, 11,500 of 23,075 directed comparisons showed higher recipient scoring. In 4,772 of these the offense scored no more. A shortlist based on repeated assist credits reproduced 31 of 50 positive finish changes versus 30 for probability ranking. In an exposed San Antonio example, matching the same four players reduced a team contrast from 13.60 to 5.72 points per 100 and left its sign uncertain. Pooled next-season error fell 0.89 percent, short of our practical threshold. We retain existing benchmarks.
