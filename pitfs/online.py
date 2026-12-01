"""Online stores: the low-latency read path used at serving time.

Two strategies are implemented so they can be compared honestly:

``MaterializedStore`` (write-time aggregation)
    The stream processor computes feature values when an event arrives and
    stores the result. Reads are a dict lookup, but the stored value is the
    value *as of the entity's last event*. If no new event arrives, windowed
    features never expire: a "purchases in last 7 days" count stays at 3 forever.
    An optional TTL turns very old rows into "missing" instead.

``RawEventStore`` (read-time aggregation)
    Keeps the raw events for each entity that are still inside the longest
    window and aggregates at read time for the requested timestamp. Reads cost
    O(events in window) but are exact for any read time ``t >= newest event``.
"""

from __future__ import annotations

import bisect
import math
from collections import defaultdict

from .definitions import FeatureView
from .windows import EntityState


class MaterializedStore:
    """Entity -> (as_of, feature values) written by the stream processor."""

    def __init__(self, view: FeatureView, ttl_s: int | None = None) -> None:
        self.view = view
        self.ttl_s = ttl_s
        self.rows: dict = {}

    def put(self, entity: str, as_of: int, values: dict) -> None:
        self.rows[entity] = (as_of, values)

    def get(self, entity: str, t: int) -> tuple[dict, int | None]:
        """Return ``(values, as_of)``. Unknown or expired entities get defaults."""
        row = self.rows.get(entity)
        if row is None or (self.ttl_s is not None and t - row[0] > self.ttl_s):
            return default_values(self.view), None if row is None else row[0]
        return dict(row[1]), row[0]

    def __len__(self) -> int:
        return len(self.rows)


class RawEventStore:
    """Entity -> time-ordered raw events, trimmed to the longest window."""

    def __init__(self, view: FeatureView) -> None:
        self.view = view
        self.ts: dict = defaultdict(list)
        self.vals: dict = defaultdict(list)

    def append(self, entity: str, ts: int, values: dict) -> None:
        """Append an event (callers guarantee non-decreasing ``ts`` per entity)."""
        tl, vl = self.ts[entity], self.vals[entity]
        if tl and ts < tl[-1]:
            raise ValueError("RawEventStore.append requires non-decreasing ts")
        tl.append(ts)
        vl.append(values)
        cutoff = ts - self.view.max_window_s
        k = bisect.bisect_right(tl, cutoff)
        if k > 64 or (k and k * 2 > len(tl)):  # amortised trimming
            del tl[:k]
            del vl[:k]

    def get(self, entity: str, t: int) -> dict:
        """Exact feature values as of ``t`` from the retained events."""
        tl = self.ts.get(entity)
        if not tl:
            return default_values(self.view)
        hi = bisect.bisect_right(tl, t)
        vl = self.vals[entity]
        start = bisect.bisect_right(tl, t - self.view.max_window_s)
        state = EntityState(self.view)
        # replay only the events inside the longest window, then evict to t
        for i in range(start, hi):
            state.add(tl[i], vl[i])
        return state.values(t)

    def n_events(self) -> int:
        return sum(len(v) for v in self.ts.values())


def default_values(view: FeatureView) -> dict:
    """Feature values for an entity with no events in any window."""
    return {a.name: (0.0 if a.fn in ("count", "sum") else math.nan) for a in view.aggregations}
