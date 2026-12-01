"""HTTP serving layer (FastAPI) over one :class:`StreamProcessor`.

Endpoints
---------
``POST /events``             push a batch of events (arrival order)
``POST /flush``              end-of-stream: release the reorder buffer
``GET  /features/{entity}``  online read (``mode=raw|materialized``, optional ``t``)
``POST /features:batch``     online read for many entities at one timestamp
``POST /offline/as-of``      point-in-time features for (entity, ts) rows from
                             the events pushed so far (for building training data)
``GET  /view`` ``/metrics`` ``/health``

NaN feature values (empty windows for mean/max/min) are returned as ``null``.
Configure with ``PITFS_LATENESS_S`` (default 300) and ``PITFS_TTL_S`` (unset).
"""

from __future__ import annotations

import math
import os
import threading
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from .definitions import Event, FeatureView, customer_view
from .offline import point_in_time_features
from .stream import StreamProcessor


class EventIn(BaseModel):
    entity: str
    ts: int
    values: dict[str, Optional[float]] = Field(default_factory=dict)


class EventBatch(BaseModel):
    events: list[EventIn]


class BatchRead(BaseModel):
    entities: list[str]
    t: Optional[int] = None
    mode: str = "raw"


class AsOfRows(BaseModel):
    rows: list[tuple[str, int]]


def _clean(d: dict) -> dict:
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in d.items()}


def create_app(view: FeatureView | None = None, lateness_s: int | None = None, ttl_s: int | None = None) -> FastAPI:
    """Build an app; arguments override the environment variables."""
    view = view or customer_view()
    if lateness_s is None:
        lateness_s = int(os.environ.get("PITFS_LATENESS_S", "300"))
    if ttl_s is None and os.environ.get("PITFS_TTL_S"):
        ttl_s = int(os.environ["PITFS_TTL_S"])
    app = FastAPI(title="pit-feature-store", version="0.1.0")
    sp = StreamProcessor(view, allowed_lateness_s=lateness_s, ttl_s=ttl_s)
    log: list = []  # accepted events, the offline source of truth for /offline/as-of
    lock = threading.Lock()  # the processor is single-writer
    app.state.processor = sp

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/view")
    def get_view():
        return {
            "name": view.name, "entity": view.entity, "version": view.version(),
            "features": view.feature_names, "allowed_lateness_s": lateness_s, "ttl_s": ttl_s,
        }

    @app.post("/events")
    def push(batch: EventBatch):
        acc = 0
        with lock:
            for e in batch.events:
                ev = Event(e.entity, e.ts, {k: v for k, v in e.values.items() if v is not None})
                if sp.process(ev):
                    acc += 1
                    log.append(ev)
        return {"accepted": acc, "dropped_late": len(batch.events) - acc, "watermark": sp.watermark}

    @app.post("/flush")
    def flush():
        with lock:
            sp.flush()
        return {"watermark": sp.watermark}

    def _read(entity: str, t: Optional[int], mode: str) -> dict:
        if mode not in ("raw", "materialized"):
            raise HTTPException(422, "mode must be 'raw' or 'materialized'")
        if t is not None and sp.watermark is not None and t > sp.watermark:
            # reading past the watermark would silently miss buffered events
            raise HTTPException(409, f"t={t} is newer than watermark {sp.watermark}")
        return _clean(sp.read(entity, t=t, mode=mode))

    @app.get("/features/{entity}")
    def features(entity: str, t: Optional[int] = None, mode: str = Query("raw")):
        with lock:
            vals = _read(entity, t, mode)
            wm = sp.watermark
        return {"entity": entity, "as_of": t if t is not None else wm, "mode": mode,
                "view_version": view.version(), "features": vals}

    @app.post("/features:batch")
    def features_batch(req: BatchRead):
        with lock:
            rows = {e: _read(e, req.t, req.mode) for e in req.entities}
            wm = sp.watermark
        return {"as_of": req.t if req.t is not None else wm, "mode": req.mode, "features": rows}

    @app.post("/offline/as-of")
    def offline(req: AsOfRows):
        with lock:
            evs = list(log)
        df = pd.DataFrame({
            "entity": [e.entity for e in evs], "ts": [e.ts for e in evs],
            **{c: [e.values.get(c, math.nan) for e in evs] for c in view.columns},
        })
        if df.empty:
            df = pd.DataFrame({"entity": pd.Series([], dtype=str), "ts": pd.Series([], dtype="int64"),
                               **{c: pd.Series([], dtype=float) for c in view.columns}})
        q = pd.DataFrame(req.rows, columns=["entity", "ts"])
        out = point_in_time_features(df, view, q)
        return {"rows": [_clean(r) for r in out.to_dict(orient="records")]}

    @app.get("/metrics")
    def metrics():
        m = sp.metrics
        return {"received": m.received, "released": m.released, "dropped_late": m.dropped_late,
                "buffered": len(sp.buffer), "max_buffer": m.max_buffer, "watermark": sp.watermark,
                "entities": len(sp.state), "raw_events_retained": sp.raw.n_events()}

    return app


app = create_app()
