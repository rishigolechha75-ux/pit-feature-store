"""Incremental sliding-window aggregation for the streaming path.

Events must be added in non-decreasing timestamp order (the stream processor's
reorder buffer guarantees this). Each aggregation keeps:

* a deque of ``(ts, value)`` pairs still inside the window,
* a running sum and count, so ``count``/``sum``/``mean`` are O(1),
* a monotonic deque for ``max``/``min`` so the extreme is O(1) amortised.

Eviction drops every entry with ``ts <= t - window`` which implements the
``(t - window, t]`` contract from :mod:`pitfs.definitions`.
"""

from __future__ import annotations

import math
from collections import deque

from .definitions import Aggregation, FeatureView


class WindowAgg:
    """State for one aggregation of one entity."""

    __slots__ = ("agg", "items", "total", "mono", "last_ts")

    def __init__(self, agg: Aggregation) -> None:
        self.agg = agg
        self.items: deque = deque()
        self.total = 0.0
        self.mono: deque = deque()  # used only by max/min
        self.last_ts: int | None = None

    def add(self, ts: int, value: float) -> None:
        """Insert one observation. Raises if time goes backwards."""
        if self.last_ts is not None and ts < self.last_ts:
            raise ValueError(f"out-of-order add: {ts} < {self.last_ts}")
        self.last_ts = ts
        if value is None or (isinstance(value, float) and math.isnan(value)):
            return
        self.evict(ts)
        self.items.append((ts, value))
        self.total += value
        fn = self.agg.fn
        if fn == "max":
            while self.mono and self.mono[-1][1] <= value:
                self.mono.pop()
            self.mono.append((ts, value))
        elif fn == "min":
            while self.mono and self.mono[-1][1] >= value:
                self.mono.pop()
            self.mono.append((ts, value))

    def evict(self, t: int) -> None:
        """Drop observations that fall out of the window ending at ``t``."""
        cutoff = t - self.agg.window_s
        items = self.items
        while items and items[0][0] <= cutoff:
            _, v = items.popleft()
            self.total -= v
        mono = self.mono
        while mono and mono[0][0] <= cutoff:
            mono.popleft()
        if not items:
            self.total = 0.0  # reset float drift once the window empties

    def value(self, t: int | None = None) -> float:
        """Current value; if ``t`` is given, evict up to ``t`` first."""
        if t is not None:
            self.evict(t)
        fn = self.agg.fn
        n = len(self.items)
        if fn == "count":
            return float(n)
        if fn == "sum":
            return self.total if n else 0.0
        if n == 0:
            return math.nan
        if fn == "mean":
            return self.total / n
        return self.mono[0][1]  # max or min


class EntityState:
    """All window aggregations for one entity in one feature view."""

    __slots__ = ("aggs",)

    def __init__(self, view: FeatureView) -> None:
        self.aggs = [WindowAgg(a) for a in view.aggregations]

    def add(self, ts: int, values: dict) -> None:
        """Add one event; missing or NaN column values are skipped by every fn
        (so ``count`` counts non-null observations, matching the offline path)."""
        for w in self.aggs:
            v = values.get(w.agg.column)
            if v is None:
                continue
            v = float(v)
            if math.isnan(v):
                continue
            w.add(ts, 1.0 if w.agg.fn == "count" else v)

    def values(self, t: int | None = None) -> dict:
        return {w.agg.name: w.value(t) for w in self.aggs}
