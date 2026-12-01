# pit-feature-store

A point-in-time correct streaming feature store, built from scratch in Python.
One feature definition drives two engines: a streaming processor (event-time
reordering, watermarks, incremental sliding windows, checkpointing) that serves
online reads, and a vectorised as-of join that builds leakage-free training
data. Both are evaluated on the real UCI Online Retail II dataset
(805,549 cleaned line items, 5,878 customers, Dec 2009 to Dec 2011).

## Key results

All numbers come from `reports/*.json`, produced by `scripts/run_eval.py` on an
Apple M-series laptop, single-threaded Python 3.11.

**1. Leakage costs real accuracy** (`reports/leakage.json`). Task: will a
customer buy again within 30 days of an invoice. HistGradientBoosting, 18
windowed features, 20,667 train rows, 12,323 test rows after 2011-03-01.

| Model / features | Test ROC AUC | 95% bootstrap CI | Avg precision |
|---|---|---|---|
| Leaky model, offline report (end-of-data snapshot join) | 0.8103 | 0.8034 - 0.8191 | 0.8157 |
| Point-in-time model (offline = served) | 0.7988 | 0.7922 - 0.8071 | 0.8069 |
| Leaky model, as actually served (point-in-time features) | 0.7527 | 0.7444 - 0.7608 | 0.7639 |
| Heuristic: 90-day line-item count | 0.7280 | 0.7192 - 0.7352 | 0.7230 |

The leaky pipeline reports 0.8103 offline but delivers 0.7527 in serving, which is
0.0461 AUC below the honest point-in-time model.

**2. Online equals offline, and lateness trades drops for freshness**
(`reports/consistency.json`). All 805,549 events replayed in a synthetic
arrival order (per-invoice delays: 95% exponential mean 60 s, 5% mean 3 h);
2,000 online reads per setting at the watermark, compared with the batch join.

| Allowed lateness | Dropped as late | Read-time store vs batch, same events | Read-time store vs full truth | Write-time materialized vs truth | pandas rolling + merge_asof vs truth |
|---|---|---|---|---|---|
| 0 s | 7.85% | 0.0% rows differ | 17.5% | 93.8% | 91.9% |
| 5 min | 4.31% | 0.0% | 11.95% | 93.2% | 91.75% |
| 1 h | 2.90% | 0.0% | 6.3% | 91.75% | 90.6% |
| 6 h | 0.10% | 0.0% | 0.2% | 92.0% | 91.95% |
| 24 h | 0.00% | 0.0% | 0.0% | 91.45% | 91.45% |

The streaming and batch engines agree exactly on every read. Remaining
differences from the truth come only from dropped late events. Write-time
materialization (and the common pandas idiom) is stale in over 90% of rows
because windowed values do not expire between a customer's events.

![consistency](reports/consistency.png)
![leakage](reports/leakage_auc.png)

**3. Performance** (`reports/perf.json`)

| Measurement | Result |
|---|---|
| Batch point-in-time join, 34,064 queries x 805,549 events, 18 features | 0.417 s |
| pandas `rolling` + `merge_asof` on the same queries (stale semantics) | 3.567 s |
| Brute-force per-entity scan | 0.896 ms per query (vs 0.01224 ms for the join) |
| Stream processor, in order | 54,990 events/s |
| Online read, write-time materialized | p50 0.75 us, p99 2.33 us |
| Online read, read-time aggregation | p50 168.81 us, p99 4182.36 us |

Read-time aggregation is exact but its tail latency grows with heavy
customers (up to a year of line items per read). Timings vary between runs by
up to about 1.7x on a loaded laptop; treat them as relative.

## Architecture

```mermaid
flowchart LR
    P[Producers<br/>arrival order] --> SP[StreamProcessor<br/>reorder heap + watermark]
    SP -->|late: ts <= watermark| D[dropped + counted]
    SP --> W[EntityState<br/>incremental windows]
    W --> M[MaterializedStore<br/>value at last event]
    SP --> R[RawEventStore<br/>events in longest window]
    R --> API[FastAPI<br/>/features, /features:batch]
    M --> API
    SP --> L[(accepted event log)]
    L --> J[point_in_time_features<br/>vectorised as-of join]
    J --> T[training rows]
    DEF[FeatureView definition<br/>window contract t-w < ts <= t] -.-> SP
    DEF -.-> J
```

## How it works

- **Window contract.** A feature as of `t` aggregates events with
  `t - window < ts <= t`. Every engine and the test oracle follow it.
- **Streaming path.** Events go into a min-heap. The watermark is
  `max_ts - allowed_lateness - 1`, a promise that all events at or before it
  have been seen. Events at or before the watermark are released in time order
  to incremental windows (running sums, monotonic deques for max/min). Events
  that arrive with `ts <= watermark` are dropped and counted. State, buffer and
  input offset are checkpointed together so a restored processor replays to an
  identical state.
- **Online stores.** `MaterializedStore` keeps the value computed at the
  entity's last event (fast, stale, optional TTL). `RawEventStore` keeps raw
  events within the longest window and aggregates at read time (exact).
  The API rejects reads newer than the watermark with HTTP 409.
- **Batch path.** Entities and times are packed into one sorted int64 key.
  Two binary searches per query find the in-window event range; prefix sums
  give count/sum/mean and a sparse table gives max/min in O(1).

## Tech stack

Python 3.11, NumPy, pandas, scikit-learn, FastAPI, pytest, matplotlib,
Docker, GitHub Actions.

## Setup and usage

```bash
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt -r requirements-dev.txt
python -m pytest -q                       # 28 tests, synthetic data, no download
python -m pitfs download                  # fetches ~45 MB from UCI into data/
python scripts/run_eval.py                # writes reports/*.json and charts
python -m pitfs features 13085 --at 2011-06-01 --lateness 3600
python -m pitfs serve --port 8000         # HTTP API
```

Example API session:

```bash
curl -X POST localhost:8000/events -H 'content-type: application/json' \
  -d '{"events":[{"entity":"c1","ts":100,"values":{"amount":5,"quantity":1,"price":5}}]}'
curl -X POST localhost:8000/flush
curl localhost:8000/features/c1?mode=raw
```

Docker: `docker build -t pit-feature-store . && docker run -p 8000:8000 pit-feature-store`.

## Project structure

```
pitfs/
  definitions.py   events, aggregations, feature views, window contract
  windows.py       incremental sliding windows (monotonic deques)
  stream.py        reorder buffer, watermarks, late events, checkpoints
  online.py        materialized and raw-event online stores
  offline.py       vectorised as-of join, sparse table, baselines, oracle
  datasets.py      UCI Online Retail II download and cleaning
  experiments.py   leakage, consistency and performance experiments
  api.py           FastAPI serving layer
  __main__.py      CLI
scripts/run_eval.py
reports/           JSON results and charts
tests/             unit, property-style, API and experiment tests
WALKTHROUGH.md     design notes and study guide
```

## Dataset

Chen, D. (2012). Online Retail II. UCI Machine Learning Repository,
https://doi.org/10.24432/C5CG6D, licensed CC BY 4.0. Downloaded at runtime and
not committed. Cleaning drops rows without a customer ID, cancellations and
non-positive quantities or prices.

## Limitations

- Arrival delays are synthetic; the dataset has only event times.
- Single process: no partitioning, replication or external KV store.
- Late events are dropped, not retracted or backfilled.
- Read-time aggregation has heavy-tailed latency for long windows; tiled
  pre-aggregation would fix this and is not implemented.
- One dataset and one prediction task for the leakage study.
- The `/offline/as-of` endpoint rebuilds a DataFrame from the in-memory log on
  every call; fine for demos, not for large logs.

## License

MIT
