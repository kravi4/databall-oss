# Databall research library

**[70 working papers](studies/README.md) · [49 technical notes and volumes](notes/README.md) · [373 metric designs](metrics/catalog.md) · [16 analyst chapters](platform/README.md) · [V1–V13 model history](versions/README.md)**

[Find the code for any paper](../implementations/INDEX.md) · [Use your own CSVs](../implementations/inputs.md)

Start with a basketball question. Each route below connects a result, a limitation and something you can try. Every numbered study has its own PDF, editable LaTeX and figure files. Papers are working drafts. A study number identifies a document, not a software version.

## How does a teammate change the offense?

Read [all six abstracts](studies/teammate-impact.md) or follow one investigation from shot volume to team value.

| Study | Question | What changed our interpretation |
|---|---|---|
| [061 · Scoring volume](studies/061/main.pdf) | Who gets the attempts? | Requiring in-game overlap at the same position count reduced 46,427 eligible strict regular-season records to 21,676. |
| [063 · Shot mix](studies/063/main.pdf) | Can fewer attempts be better attempts? | Alongside Wembanyama, Castle attempted 5.6 fewer shots per 100. Modeled value rose 0.143 points per attempt. |
| [064 · Finishing](studies/064/main.pdf) | Where did the dunks come from? | Eight of 20 on-court attempts had a Wembanyama assist credit. The other attempts require other explanations. |
| [065 · Discovery](studies/065/main.pdf) | Could the analyst find this example unaided? | The known lead ranked 8,322nd. Close twos occupied 49 of the first 50 positions. |
| [068 · Retrieval](studies/068/main.pdf) | Does a more varied shortlist repeat? | Interleaving increased variety while preserving 23 practical repeats in 50. The later assist-credit screen was exploratory. |
| [069 · Collective value](studies/069/main.pdf) | Did improved individual scoring reach the scoreboard? | In 4,772 of 11,500 positive recipient comparisons, team scoring was flat or lower. |

**Try it.** Run the [synthetic investigator](../docs/research.md). Trace the scorer breakdown, then remove the highest-leverage game. The public fixture tests the logic with invented observations. It does not recreate San Antonio.

## Will this player help a different team?

Read [the 28 player-value abstracts](studies/player-value-roster-decisions.md) alongside [the original veteran-fit protocol](notes/veteran-fit.pdf). Begin with [001](studies/001/main.pdf) on unfamiliar lineups. Move to [005](studies/005/main.pdf) on relocation and overlap, [032](studies/032/main.pdf) on complementarity and [033](studies/033/main.pdf) on prospective forecasts. [038](studies/038/main.pdf) explains how correcting a transaction history changes the comparison.

**Try it.** [Recalculate the six V13 comparisons](versions/README.md) from public aggregate losses. Then propose one forecast that can be frozen before its outcome exists. Name the incumbent and a useful margin.

## Can we recover what happened away from the ball?

[Broadcast tracking](studies/broadcast-tracking.md) and [basketball world models](studies/basketball-world-models.md) answer different questions. Study [009](studies/009/main.pdf) tests measurement on broadcasts. Study [039](studies/039/main.pdf) investigates missing players in simulation. Study [043](studies/043/main.pdf) changes defensive behavior. In [070](studies/070/main.pdf), a model passed 937 of 1,200 synthetic possessions when evaluated on two names, and 455 when required to keep all ten. The ranking of two methods changed under the stricter test.

**Try it.** Design a simulated possession with crossing players. Score identity, location and whole-possession continuity separately. A coordinate can be close to the right place and still be attached to the wrong athlete. Read [the world-model protocol](notes/world-model.pdf) before interpreting synthetic results as film evidence.

## How could we measure basketball intelligence?

Read the [417-page mathematical framework](notes/intelligence.pdf), [16 shorter chapters](platform/README.md) or [60 core measurement cards](metrics/dictionary.md). Each [metric family](metrics/catalog.md) gives definitions, assumptions, a comparison and a failure test. Check [the reconstruction record](notes/bi-bi22.pdf) before assuming an observable event has a unique owner.

For the broader theory, open the [combined 203-page player-value reader](notes/player-value.pdf), [methods](notes/science.pdf) or [mathematical specification](notes/specification.pdf). These editions overlap. Page counts should not be added as independent studies.

## What makes an experiment worth keeping?

Start with [the research standard](standard.md), then see [automated research](notes/research-engine.pdf), [choosing the next experiment](notes/recursive-research.pdf), [independent review](notes/multi-agent.pdf) and [the metric platform](notes/metric-platform.pdf). The [technical archive](notes/README.md) also preserves engineering failures, fallback decisions and data-quality reviews.

## Find, check and extend a study

From a checkout, use Python 3.11+ with no additional packages for these library commands.

```bash
python research/tools/library.py --search "teammate scoring"
python research/tools/library.py --search "M016"
python research/tools/library.py --benchmark
python research/tools/library.py --check
```

Search covers titles, topics, abstracts, technical note labels and metric definitions. For an exact phrase inside the mathematics, search the source files directly.

```bash
git grep -in "overlap" -- 'research/studies/*/main.tex'
```

[Build a paper or contribute a replication](../docs/replication.md) · [Study metadata](studies.json) · [Note metadata](notes.json) · [SHA-256 manifest](SHA256SUMS)

## How to interpret the archive

The collection preserves the scope labels of the original drafts, including “private exploration”, dates, internal study identifiers and historical paths. Those labels describe how the work was conducted. They do not establish peer review, scientific certification or a right to redistribute underlying observations. Some historical documents refer to artifacts outside this checkout.

The open edition includes authored manuscripts, design records, aggregate tables, static exhibits and public implementations. It omits private case files, commercial feeds, video, credentials and operational infrastructure. The public toolkit uses a smaller input contract than the full historical system. Claims about a completed paper, a proposed design and a runnable public estimator should be cited separately.
