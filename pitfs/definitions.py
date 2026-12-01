"""Feature definitions: events, windowed aggregations and feature views.

Window semantics are the single most important contract in this project, so
they are defined once here and every other module follows them:

    value(entity, agg, t) = fn({ e.values[column] : e.entity == entity
                                                   and t - window < e.ts <= t })

That is, a feature "as of" time ``t`` covers the half-open interval
``(t - window, t]``. An event at exactly ``t`` is included, an event at exactly
``t - window`` is not. Timestamps are integer seconds since the Unix epoch.

For an empty window ``count`` and ``sum`` return 0.0, while ``mean``, ``max``
and ``min`` return ``NaN`` (there is no sensible value; gradient-boosted trees
handle NaN natively).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

SUPPORTED_FNS = ("count", "sum", "mean", "max", "min")


@dataclass(frozen=True)
class Event:
    """A single immutable fact about an entity at an event time."""

    entity: str
    ts: int
    values: dict = field(default_factory=dict, hash=False, compare=True)


@dataclass(frozen=True)
class Aggregation:
    """A windowed aggregation over one numeric event column."""

    column: str
    fn: str
    window_s: int

    def __post_init__(self) -> None:
        if self.fn not in SUPPORTED_FNS:
            raise ValueError(f"unsupported fn {self.fn!r}; expected one of {SUPPORTED_FNS}")
        if self.window_s <= 0:
            raise ValueError("window_s must be positive")

    @property
    def name(self) -> str:
        """Stable feature name, e.g. ``amount_sum_30d``."""
        return f"{self.column}_{self.fn}_{_fmt_window(self.window_s)}"


@dataclass(frozen=True)
class FeatureView:
    """A named group of aggregations keyed by one entity type."""

    name: str
    entity: str
    aggregations: tuple

    def __post_init__(self) -> None:
        names = [a.name for a in self.aggregations]
        if len(names) != len(set(names)):
            raise ValueError("duplicate aggregation names in feature view")
        if not names:
            raise ValueError("feature view needs at least one aggregation")

    @property
    def feature_names(self) -> list[str]:
        return [a.name for a in self.aggregations]

    @property
    def max_window_s(self) -> int:
        return max(a.window_s for a in self.aggregations)

    @property
    def columns(self) -> list[str]:
        return sorted({a.column for a in self.aggregations})

    def version(self) -> str:
        """Content hash of the definition.

        Any change to a window, function or column changes the version, so
        materialized data from an older definition can be detected and
        rejected instead of being silently served.
        """
        spec = {
            "name": self.name,
            "entity": self.entity,
            "aggs": [[a.column, a.fn, a.window_s] for a in self.aggregations],
        }
        return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:12]


DAY = 86_400


def _fmt_window(seconds: int) -> str:
    if seconds % DAY == 0:
        return f"{seconds // DAY}d"
    if seconds % 3600 == 0:
        return f"{seconds // 3600}h"
    return f"{seconds}s"


def customer_view() -> FeatureView:
    """The feature view used throughout the retail experiments."""
    aggs = []
    for days in (7, 30, 90, 365):
        w = days * DAY
        aggs += [
            Aggregation("amount", "count", w),
            Aggregation("amount", "sum", w),
            Aggregation("amount", "mean", w),
            Aggregation("amount", "max", w),
        ]
    aggs.append(Aggregation("quantity", "sum", 30 * DAY))
    aggs.append(Aggregation("price", "min", 90 * DAY))
    return FeatureView("customer_spend", "customer_id", tuple(aggs))
