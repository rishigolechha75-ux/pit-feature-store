# Walkthrough

This document is a study guide for the project: what problem it solves, how
the pieces fit together, why each design choice was made, and how to talk
about it in an interview. Read it alongside the code.

## 1. The problem

A machine-learning model is trained on one dataset (offline) and later served
on live requests (online). For many models the most useful inputs are
*windowed aggregates* of an entity's history: "how much did this customer
spend in the last 30 days", "how many logins in the last hour". A feature
store is the system that computes these values once, consistently, for both
paths.

Two things go wrong in practice:

1. **Leakage (time travel).** When building training rows, it is easy to join
   each label to the customer's *current* feature values instead of the values
   that existed at the moment of the prediction. The model then learns from
   information it will never have at serving time. Offline metrics look great;
   production metrics are worse. The fix is a *point-in-time* (as-of) join.
2. **Training/serving skew.** The offline pipeline (batch, SQL/pandas) and the
   online pipeline (streaming, key-value lookups) are written separately and
   compute subtly different numbers: different window boundaries, different
   handling of late or missing data, values that do not expire.

This project builds both paths from scratch against a single definition of a
feature and measures (a) how much leakage costs on a real dataset and (b)
whether the online path reproduces the offline truth.

## 2. Architecture and data flow

```
 producers ──(arrival order, may be late)──► StreamProcessor
                                              │  reorder heap + watermark
                                              │  (events released in ts order)
                                              ├─► EntityState (incremental windows)
                                              │       └─► MaterializedStore  (value at last event)
                                              └─► RawEventStore (events in longest window)
                                                       └─► read-time aggregation at any t ≥ newest event
 FastAPI ─ /features/{entity}, /features:batch  ──►  reads one of the two stores at t ≤ watermark

 event log (all accepted events) ──► point_in_time_features (vectorised as-of join)
                                      └─► training rows for any (entity, t) list
```

The **single contract** shared by every path lives in `pitfs/definitions.py`:
a feature as of time `t` aggregates events with `t - window < ts <= t`.

## 3. File-by-file tour

| File | What to look at |
|---|---|
| `pitfs/definitions.py` | `Event`, `Aggregation`, `FeatureView`; the window contract; `version()` hashes the definition so stale materializations can be detected. |
| `pitfs/windows.py` | `WindowAgg`: running sum/count for O(1) `count/sum/mean`, a monotonic deque for O(1) amortised `max/min`, eviction of `ts <= t - window`. |
| `pitfs/stream.py` | `StreamProcessor`: min-heap reorder buffer, watermark = `max_ts - lateness - 1`, late-event dropping, writes both online stores, `checkpoint()/restore()`. |
| `pitfs/online.py` | `MaterializedStore` (write-time values, optional TTL) and `RawEventStore` (read-time aggregation, trimmed to the longest window). |
| `pitfs/offline.py` | `point_in_time_features`: composite sort key + binary search + prefix sums + sparse table. Also `asof_bruteforce` (test oracle) and `rolling_merge_asof` (the common pandas idiom, used as a baseline). |
| `pitfs/datasets.py` | Downloads UCI Online Retail II, cleans it into line-item events. |
| `pitfs/experiments.py` | The leakage, consistency and performance experiments. |
| `pitfs/api.py` | FastAPI app; refuses reads newer than the watermark (HTTP 409). |
| `pitfs/__main__.py` | CLI: `download`, `features`, `serve`. |
| `scripts/run_eval.py` | Runs experiments and writes `reports/*.json` and charts. |
| `tests/` | Unit tests against brute-force oracles, stream/checkpoint tests, API tests, experiment smoke tests on synthetic data. |

## 4. Key design decisions and trade-offs

**Half-open windows `(t - w, t]`.** Including the event at `t` means a
prediction made right after an invoice sees that invoice. Excluding `t - w`
makes consecutive windows tile without double counting. The choice itself
matters less than using it *everywhere*; the tests check every path against
one brute-force oracle.

**Vectorised as-of join instead of `merge_asof`.** The usual pandas recipe
(rolling window at each event, then `merge_asof` backward) returns the value
computed at the entity's last event. That is correct only if the query time
equals an event time; between events, windows never expire. The custom join
answers "value at exactly `t`" for any `t`: binary search on a composite key
`entity_code * S + (ts - base)` gives the index range of in-window events,
prefix sums give count/sum/mean, and a sparse table gives max/min in O(1)
per query after O(N log N) preprocessing. Alternatives: a segment tree
(O(log N) per query, less memory), or a SQL engine with `ASOF JOIN`
(DuckDB has one) plus window functions.

**Watermarks with a bounded lateness.** Real streams are out of order. The
processor waits `allowed_lateness` before treating time as complete. Larger
lateness means fewer dropped events but online features lag reality by that
much. The `-1` in `max_ts - lateness - 1` makes the watermark a strict
completeness promise: every event with `ts <= watermark` has been processed,
while more line items of the newest invoice (same timestamp) may still
arrive. The tests found a real bug here: without the `-1`, an event exactly
at the watermark could arrive after a read and change the answer.
Alternatives: drop nothing and emit corrections (retractions, as in Flink or
Materialize); or route late events to a side output and backfill offline.

**Two online stores.** Write-time materialization is what many simple feature
stores do: compute when an event arrives, store the value. Reads are a dict
lookup (sub-microsecond here) but stale: a 7-day count does not decay if the
customer goes quiet. A TTL only turns stale values into "missing". Read-time
aggregation over raw events is exact but costs O(events in window) per read.
The production middle ground (used by Tecton and others) is *tiled*
aggregation: pre-aggregate fixed tiles (say 1 hour), combine whole tiles at
read time, and handle the partial edge tiles from raw events.

**Checkpointing.** State, reorder buffer and input offset are serialized
together. After a crash you restore and replay the input from the saved
offset; the test proves the result is identical to an uninterrupted run. This
is the core idea of exactly-once state in Flink (Chandy-Lamport style
snapshots aligned with source offsets), reduced to one process.

**Feature view versioning.** `FeatureView.version()` hashes the definition.
The API returns it with every read so a client can detect that it is reading
features from a different definition than its model was trained on.

## 5. How the evaluation works

**Leakage experiment (`reports/leakage.json`).** Each row is a (customer,
invoice time). The label is whether the customer buys again within 30 days.
Rows whose 30-day horizon passes the end of the data are dropped (unknown
label). Training rows end 30 days before the 2011-03-01 cutoff so training
labels never look into the test period. Four numbers are reported on the
same test rows:

- *Point-in-time model, offline*: honest features, honest estimate. Because
  serving computes features the same way, this is also what production sees.
- *Leaky model, offline*: trained and tested with end-of-data snapshot
  features (the "join the current customer table" mistake). This is the
  number a team would report.
- *Leaky model, as served*: the same leaky model scored on the features it
  would actually receive in production (point-in-time features).
- *Heuristic*: the 90-day invoice-line count alone, as a sanity baseline.

Read it as: the gap between "leaky offline" and "leaky as served" is the
over-promise; the gap between "point-in-time" and "leaky as served" is the
production accuracy lost by training on leaked features.

**Consistency experiment (`reports/consistency.json`).** The dataset has no
arrival times, so the experiment synthesizes delivery delays per invoice
(95% exponential with mean 60 s, 5% stragglers with mean 3 h). For several
lateness settings it replays all 805,549 events in arrival order. Every
20,000 events it samples 50 customers and reads both online stores at the
watermark. Afterwards the batch join computes the truth for the same
(customer, t) pairs, and four comparisons are reported:

- `raw_vs_offline_same_events`: online read-time aggregation vs the batch
  join over the *same accepted events*. This tests the two engines agree; it
  should be exactly 0.
- `raw_vs_offline_all_events`: vs the truth including dropped late events. The
  mismatch here is caused only by drops, so it shrinks as lateness grows.
- `materialized_vs_offline_all_events`: the stale-value problem.
- `rolling_merge_asof_vs_offline_all_events`: the pandas idiom's staleness.

**Performance (`reports/perf.json`).** Times the batch join over all label
rows, the `rolling + merge_asof` idiom, a per-entity brute-force scan, the
in-order stream throughput and online read latency percentiles. All numbers
are single-threaded Python on one laptop and should be read as relative.

## 6. Likely interview questions

1. **What is a point-in-time join and why is it needed?** For each training
   row (entity, t) take feature values computed only from data with
   timestamp ≤ t. Without it, features include the future and offline
   metrics overstate production accuracy.
2. **How did you verify the vectorised join is correct?** Randomized tests
   compare it with a brute-force scan on thousands of queries, including
   unseen entities, empty windows, NaN values and query times before the first
   event. A separate test adds huge future events and asserts earlier answers
   do not change.
3. **What is a watermark?** A claim that no more events with timestamp ≤ W
   will arrive. Here W = max seen − lateness − 1. Events at or below W that
   still arrive are late and dropped.
4. **What does allowed lateness trade off?** Completeness vs freshness. Larger
   lateness drops fewer events but online features lag by that amount, and
   the reorder buffer grows.
5. **Why is the max/min window harder than sum?** Sum is invertible (subtract
   on eviction). Max is not; a monotonic deque keeps only candidates that
   could still be the maximum, giving O(1) amortised updates.
6. **Why does a sparse table work for the offline max?** The data is static.
   It precomputes extremes of all power-of-two ranges, and any range is the
   union of two overlapping power-of-two ranges; max is idempotent so overlap
   is fine.
7. **What is wrong with `rolling` + `merge_asof`?** It returns the value at
   the last event, so windows do not expire between events.
8. **Write-time vs read-time aggregation?** Write-time is cheap to read but
   stale; read-time is exact but read cost grows with window size. Tiling is
   the standard compromise.
9. **How is training/serving skew prevented here?** One definition, one window
   contract, and a test that replays a stream and compares online reads with
   the offline join on the same events (zero mismatches).
10. **How does recovery work?** Checkpoint state + buffer + input offset
    atomically; restore and replay from the offset. Deterministic processing
    makes the result identical.
11. **Why drop late events instead of updating?** Simplicity and a clear
    contract. Production systems either emit retractions or backfill late data
    into the offline store and accept temporary skew.
12. **Why might the leaky model still score reasonably in production?** The
    snapshot features are correlated with honest features, so the model is
    not useless; it is miscalibrated to a feature distribution it never sees.
13. **How would you scale this?** Partition by entity key (Kafka partitions),
    one processor per partition, a real KV store (Redis, DynamoDB) for online
    state, Parquet/Iceberg for the offline log, and a distributed engine for
    the batch join.
14. **How do you know the leakage result is not noise?** Bootstrap 95%
    intervals on test AUC are reported, and the intervals of the leaky-offline
    and leaky-served numbers do not overlap.
15. **What are the evaluation's weak points?** Arrival delays are synthetic,
    there is one dataset and one task, and the online latency numbers are
    in-process Python, not network round-trips.

## 7. Concepts to study further

- Tyler Akidau et al., "The Dataflow Model" (VLDB 2015) – watermarks,
  lateness, triggers: https://research.google/pubs/the-dataflow-model-a-practical-approach-to-balancing-correctness-latency-and-cost-in-massive-scale-unbounded-out-of-order-data-processing/
- Apache Flink docs on event time and watermarks: https://nightlies.apache.org/flink/flink-docs-stable/docs/concepts/time/
- Carbone et al., "Lightweight Asynchronous Snapshots for Distributed
  Dataflows" (2015), Flink's checkpointing: https://arxiv.org/abs/1506.08603
- Feast docs, point-in-time joins: https://docs.feast.dev/getting-started/concepts/point-in-time-joins
- Kaufman et al., "Leakage in Data Mining" (KDD 2011): https://dl.acm.org/doi/10.1145/2020408.2020496
- Sparse tables / range minimum query: https://cp-algorithms.com/data_structures/sparse-table.html
- Sliding window maximum with a monotonic deque: https://cp-algorithms.com/data_structures/stack_queue_modification.html
- DuckDB ASOF JOIN: https://duckdb.org/docs/sql/query_syntax/from#as-of-joins
