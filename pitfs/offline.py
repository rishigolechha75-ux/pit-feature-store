"""Offline (batch) point-in-time feature computation.

``point_in_time_features`` answers, for many ``(entity, t)`` query rows at once,
"what would every feature have been at time ``t`` using only events with
``ts <= t``?". It is fully vectorised:

1. Each entity is mapped to an integer code and every event gets a composite
   sort key ``code * S + (ts - base)``. Sorting by this key groups events by
   entity and orders them by time inside each group.
2. For a query ``(code, t)`` two binary searches give the half-open index range
   ``[lo, hi)`` of events with ``t - window < ts <= t`` for that entity.
3. ``count`` is ``hi - lo``; ``sum``/``mean`` use a prefix-sum array;
   ``max``/``min`` use a sparse table (range-extreme query in O(1)).

Total cost is O((N + Q) log N) for N events and Q queries, versus O(N * Q) for
the brute-force reference (:func:`asof_bruteforce`), which exists for tests.

:func:`rolling_merge_asof` is the common pandas idiom (rolling window at event
time, then ``merge_asof`` backwards). It is included as a baseline because it
is subtly wrong: it returns the value computed at the entity's *last event*,
so windows never expire between events.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .definitions import FeatureView


class SparseTable:
    """Static range-max (or range-min) structure over a 1-D float array."""

    def __init__(self, values: np.ndarray, op: str) -> None:
        if op not in ("max", "min"):
            raise ValueError(op)
        self.f = np.maximum if op == "max" else np.minimum
        levels = [np.asarray(values, dtype=np.float64)]
        n = len(values)
        k = 1
        while (1 << k) <= n:
            prev = levels[-1]
            half = 1 << (k - 1)
            levels.append(self.f(prev[: n - (1 << k) + 1], prev[half : half + n - (1 << k) + 1]))
            k += 1
        self.levels = levels

    def query(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """Vectorised extreme over ``[lo, hi)``; NaN where the range is empty."""
        out = np.full(len(lo), np.nan)
        length = hi - lo
        ok = length > 0
        if not ok.any():
            return out
        lo_, hi_, ln = lo[ok], hi[ok], length[ok]
        k = np.floor(np.log2(ln)).astype(np.int64)
        res = np.empty(len(ln))
        for level in np.unique(k):
            m = k == level
            tab = self.levels[level]
            res[m] = self.f(tab[lo_[m]], tab[hi_[m] - (1 << level)])
        out[ok] = res
        return out


def _codes(events_entity: pd.Series, query_entity: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    allv = pd.concat([events_entity.astype(str), query_entity.astype(str)], ignore_index=True)
    codes, _ = pd.factorize(allv)
    n = len(events_entity)
    return codes[:n].astype(np.int64), codes[n:].astype(np.int64)


def point_in_time_features(
    events: pd.DataFrame,
    view: FeatureView,
    queries: pd.DataFrame,
    entity_col: str = "entity",
    ts_col: str = "ts",
) -> pd.DataFrame:
    """Compute every feature in ``view`` for each query row, leakage-free.

    ``events`` needs ``entity_col``, ``ts_col`` and each aggregated column;
    ``queries`` needs ``entity_col`` and ``ts_col``. The result has one column
    per feature and the same index as ``queries``.
    """
    q_ts = queries[ts_col].to_numpy(np.int64)
    out = pd.DataFrame(index=queries.index)
    if len(queries) == 0:
        for name in view.feature_names:
            out[name] = np.array([], dtype=np.float64)
        return out

    ev_codes_all, q_codes = _codes(events[entity_col], queries[entity_col])
    ev_ts_all = events[ts_col].to_numpy(np.int64)
    base = int(min(ev_ts_all.min() if len(ev_ts_all) else q_ts.min(), q_ts.min())) - view.max_window_s - 1
    top = int(max(ev_ts_all.max() if len(ev_ts_all) else q_ts.max(), q_ts.max()))
    S = top - base + 2

    for col in view.columns:
        vals_all = events[col].to_numpy(np.float64) if col in events else np.full(len(events), np.nan)
        keep = ~np.isnan(vals_all)
        codes, ts, vals = ev_codes_all[keep], ev_ts_all[keep], vals_all[keep]
        keys = codes * S + (ts - base)
        order = np.argsort(keys, kind="stable")
        keys, vals = keys[order], vals[order]
        prefix = np.concatenate([[0.0], np.cumsum(vals)])
        hi = np.searchsorted(keys, q_codes * S + (q_ts - base), side="right")
        tables: dict = {}
        for agg in (a for a in view.aggregations if a.column == col):
            lo = np.searchsorted(keys, q_codes * S + (q_ts - agg.window_s - base), side="right")
            n = (hi - lo).astype(np.float64)
            if agg.fn == "count":
                res = n
            elif agg.fn == "sum":
                res = prefix[hi] - prefix[lo]
            elif agg.fn == "mean":
                with np.errstate(invalid="ignore", divide="ignore"):
                    res = np.where(n > 0, (prefix[hi] - prefix[lo]) / np.maximum(n, 1), np.nan)
            else:
                if agg.fn not in tables:
                    tables[agg.fn] = SparseTable(vals, agg.fn)
                res = tables[agg.fn].query(lo, hi)
            out[agg.name] = res
    return out[view.feature_names]


def asof_bruteforce(events: list, view: FeatureView, entity: str, t: int) -> dict:
    """Reference implementation: scan every event. Used only by tests."""
    res = {}
    for agg in view.aggregations:
        xs = [
            float(e.values[agg.column])
            for e in events
            if e.entity == entity
            and t - agg.window_s < e.ts <= t
            and e.values.get(agg.column) is not None
            and not math.isnan(float(e.values[agg.column]))
        ]
        if agg.fn == "count":
            res[agg.name] = float(len(xs))
        elif agg.fn == "sum":
            res[agg.name] = float(sum(xs))
        elif not xs:
            res[agg.name] = math.nan
        elif agg.fn == "mean":
            res[agg.name] = sum(xs) / len(xs)
        elif agg.fn == "max":
            res[agg.name] = max(xs)
        else:
            res[agg.name] = min(xs)
    return res


def rolling_merge_asof(
    events: pd.DataFrame,
    view: FeatureView,
    queries: pd.DataFrame,
    entity_col: str = "entity",
    ts_col: str = "ts",
) -> pd.DataFrame:
    """Baseline: pandas time-based rolling at event time + backward merge_asof.

    Correct only when the query time equals the entity's last event time.
    Between events the windowed values are stale (they never expire).
    """
    ev = events.copy()
    ev["_t"] = pd.to_datetime(ev[ts_col], unit="s")
    ev = ev.sort_values([entity_col, "_t"], kind="stable")
    feats = pd.DataFrame({entity_col: ev[entity_col].astype(str).to_numpy(), "_t": ev["_t"].to_numpy()})
    for agg in view.aggregations:
        r = (
            ev.set_index("_t")
            .groupby(entity_col, sort=False)[agg.column]
            .rolling(f"{agg.window_s}s", closed="right")
        )
        fn = {"count": "count", "sum": "sum", "mean": "mean", "max": "max", "min": "min"}[agg.fn]
        feats[agg.name] = getattr(r, fn)().to_numpy()
    # pandas rolling over a duplicated timestamp emits one row per event; keep the last
    feats = feats.drop_duplicates([entity_col, "_t"], keep="last").sort_values("_t", kind="stable")
    q = queries[[entity_col, ts_col]].copy()
    q[entity_col] = q[entity_col].astype(str)
    q["_t"] = pd.to_datetime(q[ts_col], unit="s")
    q["_row"] = np.arange(len(q))
    merged = pd.merge_asof(
        q.sort_values("_t", kind="stable"), feats, on="_t", by=entity_col, direction="backward"
    ).sort_values("_row")
    res = merged[view.feature_names].reset_index(drop=True)
    for agg in view.aggregations:
        if agg.fn in ("count", "sum"):
            res[agg.name] = res[agg.name].fillna(0.0)
    res.index = queries.index
    return res
