"""Stream processor: event-time reordering, watermarks and online writes.

Events arrive in *arrival order*, which differs from *event-time order* when
producers are delayed. The processor keeps a min-heap reorder buffer and a
watermark::

    watermark = max(event ts seen so far) - allowed_lateness - 1

The watermark is a completeness promise: every event with ``ts <= watermark``
has been seen. Buffered events with ``ts <= watermark`` are released in
timestamp order to the window state and the online stores, so a read at
``t = watermark`` is final. An event that arrives with ``ts <= watermark`` is
*late*: the windows have already moved past it, so it is
dropped and counted (a production system would route it to a side output and
backfill offline).

``allowed_lateness`` is the central trade-off: larger values drop fewer
events, but online features lag real time by that amount.
"""

from __future__ import annotations

import heapq
import pickle
from dataclasses import dataclass, field

from .definitions import Event, FeatureView
from .online import MaterializedStore, RawEventStore
from .windows import EntityState


@dataclass
class StreamMetrics:
    received: int = 0
    released: int = 0
    dropped_late: int = 0
    max_buffer: int = 0
    late_examples: list = field(default_factory=list)


class StreamProcessor:
    """Consumes events, maintains windows and writes both online stores."""

    def __init__(self, view: FeatureView, allowed_lateness_s: int = 0, ttl_s: int | None = None) -> None:
        if allowed_lateness_s < 0:
            raise ValueError("allowed_lateness_s must be >= 0")
        self.view = view
        self.lateness = allowed_lateness_s
        self.state: dict = {}
        self.buffer: list = []
        self.seq = 0
        self.max_ts: int | None = None
        self.watermark: int | None = None
        self.offset = 0  # number of input records consumed (for checkpoints)
        self.metrics = StreamMetrics()
        self.materialized = MaterializedStore(view, ttl_s=ttl_s)
        self.raw = RawEventStore(view)

    def process(self, event: Event) -> bool:
        """Consume one event. Returns ``False`` if it was dropped as late."""
        self.offset += 1
        self.metrics.received += 1
        if self.watermark is not None and event.ts <= self.watermark:
            self.metrics.dropped_late += 1
            if len(self.metrics.late_examples) < 5:
                self.metrics.late_examples.append((event.entity, event.ts, self.watermark))
            return False
        heapq.heappush(self.buffer, (event.ts, self.seq, event))
        self.seq += 1
        self.metrics.max_buffer = max(self.metrics.max_buffer, len(self.buffer))
        if self.max_ts is None or event.ts > self.max_ts:
            self.max_ts = event.ts
            wm = self.max_ts - self.lateness - 1  # -1: items sharing max_ts may still come
            self.watermark = wm if self.watermark is None else max(self.watermark, wm)
        self._release(self.watermark)
        return True

    def process_many(self, events) -> None:
        for e in events:
            self.process(e)

    def flush(self) -> None:
        """End of stream: release everything still buffered."""
        if self.max_ts is not None:
            self.watermark = self.max_ts
            self._release(self.max_ts)

    def _release(self, upto: int | None) -> None:
        buf = self.buffer
        while buf and upto is not None and buf[0][0] <= upto:
            ts, _, ev = heapq.heappop(buf)
            st = self.state.get(ev.entity)
            if st is None:
                st = self.state[ev.entity] = EntityState(self.view)
            st.add(ts, ev.values)
            self.materialized.put(ev.entity, ts, st.values())
            self.raw.append(ev.entity, ts, ev.values)
            self.metrics.released += 1

    # ---- serving -------------------------------------------------------
    def read(self, entity: str, t: int | None = None, mode: str = "raw") -> dict:
        """Online read. ``t`` defaults to the watermark (latest complete time)."""
        if t is None:
            t = self.watermark if self.watermark is not None else 0
        if mode == "raw":
            return self.raw.get(entity, t)
        if mode == "materialized":
            return self.materialized.get(entity, t)[0]
        raise ValueError(f"unknown mode {mode!r}")

    # ---- fault tolerance -----------------------------------------------
    def checkpoint(self) -> bytes:
        """Serialize state plus input offset; restore and resume from ``offset``.

        Because state and offset are captured atomically, replaying the input
        from ``offset`` after a crash reproduces exactly the same state as an
        uninterrupted run (effectively-once processing).
        """
        return pickle.dumps(self.__dict__, protocol=pickle.HIGHEST_PROTOCOL)

    @classmethod
    def restore(cls, blob: bytes) -> "StreamProcessor":
        obj = cls.__new__(cls)
        obj.__dict__.update(pickle.loads(blob))
        return obj
