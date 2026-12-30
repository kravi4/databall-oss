# 11 · Serving an investigation

    provider payload + digest --> immutable object and revision journal
              --> quarantine or identity bridge --> ordered game facts
              --> control ledger --> stint bridge --> sufficient statistics
              --> versioned metric DAG --> approval index --> read API
    media --> segment map --> observations --> secured witness store
    clocks + approval + witnesses --> response cache --> revocable evidence bundle

## Time and revisions

Every fact carries event_time, observed_at, published_at, available_at, corrected_at, computed_at, valid_from, valid_to, source_version and metric_version. Add known_from and known_to, lineage hash, job ID and quality tier. An update closes knowledge of an old version without deleting it. Select the half-open effective interval containing game time and the knowledge interval containing the query origin. Require all dependencies usable strictly before prediction. Use the maximum authenticated input clock, ingestion time and computation time for a served estimate. A proxy time is never substituted for a missing required clock.

Ingest by provider, game, source-event key, revision and payload digest. Repeated delivery is idempotent. Partition private observations by provider, season and game. Track watermarks per game, never declare late-arriving events complete by wall time. Materialize additive numerators, denominators and squared weights with versioned keys. Distinct games require a contribution set or exact recomputation. Never average cached percentages.

## A correction walk

A scorer changes an assist. Persist both versions, recompute the event's actor and control, verify both lineups and affected successor links, subtract old and add new contributions to passer concentration, recompute affected role priors and the first later window consuming those priors. Traverse reverse dependencies until the last affected origin, invalidate cached charts, clips and claims and preserve sealed historical reproductions. An unbounded timing correction escalates to period or whole-game rebuild. Test duplicate delivery, partial worker failure, same-timestamp corrections and replay on a disposable copy. Switch the current pointer transactionally only after row counts, reconciliation and downstream digests agree.

Ledger facts update per event provisionally, possession outcomes on closure, allocations after final box reconciliation, profiles daily and on revisions, multi-year priors at a new approved release. Spatial features depend on aligned segment completion. A rolling filter may need recomputation to season end. Research parameters retrain only under a registered plan. Shadow revisions with separate cache namespaces. Keep access expiry independent from numeric validity.

## Capacity scenarios

For 7,573,034 events at an assumed 512 bytes per narrow row, one uncompressed projection is 3.88 decimal GB. At 200 bytes per possession the 3,057,094 rows require .61 GB. Five indexes or replicated copies multiply this, and variable JSON can dominate. At 25 frames per second for 48 live minutes, 15,439 games yield 1,111,608,000 hypothetical frames. At 11 entities times two float32 coordinates that alone is about 97.8 GB before identities, confidence and video. A five-minute block contains 7,500 frames or .66 MB of raw XY. Never infer frame coverage from this capacity illustration.

For a local audit stream DuckDB projections in bounded batches with a small SQLite or PostgreSQL metadata layer. For a low-cost cloud plan keep private objects cold, cache compact summaries on an existing VM and queue rebuilds. At larger scale partition game workers, queue model refreshes separately and index retained witnesses by interval and entitlement. At 50 MB/s a 3.88 GB full scan needs roughly 78 seconds before joins. A 5 MB projection would transfer in .1 seconds under the same assumption. These are bandwidth scenarios, not latency measurements. Benchmark p50 and p95 warm and cold requests, late-event recovery and cost per corrected game in a later authorized test. No cloud resources were provisioned.
