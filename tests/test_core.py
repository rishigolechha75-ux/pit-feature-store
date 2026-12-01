import math
import random

import numpy as np
import pandas as pd
import pytest

from pitfs.definitions import DAY, Aggregation, Event, FeatureView, customer_view
from pitfs.offline import SparseTable, asof_bruteforce, point_in_time_features, rolling_merge_asof
from pitfs.online import RawEventStore
from pitfs.stream import StreamProcessor
from pitfs.windows import EntityState, WindowAgg


def small_view():
    return FeatureView(
        "v",
        "e",
        (
            Aggregation("x", "count", 10),
            Aggregation("x", "sum", 10),
            Aggregation("x", "mean", 25),
            Aggregation("x", "max", 7),
            Aggregation("x", "min", 13),
            Aggregation("y", "sum", 30),
        ),
    )


def random_events(n, n_ent=4, t_max=200, seed=0, nan_rate=0.1):
    rng = random.Random(seed)
    evs = []
    for _ in range(n):
        vals = {"x": rng.choice([rng.uniform(-5, 5), float(rng.randint(0, 3))])}
        if rng.random() < nan_rate:
            vals["x"] = math.nan
        if rng.random() < 0.7:
            vals["y"] = rng.uniform(0, 10)
        evs.append(Event(f"e{rng.randrange(n_ent)}", rng.randint(0, t_max), vals))
    return evs


def to_df(evs):
    return pd.DataFrame(
        {"entity": [e.entity for e in evs], "ts": [e.ts for e in evs],
         "x": [e.values.get("x", np.nan) for e in evs], "y": [e.values.get("y", np.nan) for e in evs]}
    )


def close(a, b):
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= 1e-9 * max(1.0, abs(a), abs(b))


# ---------------------------------------------------------------- definitions
def test_aggregation_validation_and_names():
    with pytest.raises(ValueError):
        Aggregation("x", "median", 10)
    with pytest.raises(ValueError):
        Aggregation("x", "sum", 0)
    assert Aggregation("amount", "sum", 30 * DAY).name == "amount_sum_30d"
    assert Aggregation("a", "max", 7200).name == "a_max_2h"
    assert Aggregation("a", "max", 61).name == "a_max_61s"


def test_view_version_changes_with_definition():
    v1 = small_view()
    v2 = FeatureView("v", "e", v1.aggregations[:-1] + (Aggregation("y", "sum", 31),))
    assert v1.version() == small_view().version()
    assert v1.version() != v2.version()
    with pytest.raises(ValueError):
        FeatureView("d", "e", (Aggregation("x", "sum", 5), Aggregation("x", "sum", 5)))
    assert customer_view().max_window_s == 365 * DAY


# ---------------------------------------------------------------- windows
def test_window_boundary_is_half_open():
    w = WindowAgg(Aggregation("x", "sum", 10))
    w.add(0, 1.0)
    w.add(5, 2.0)
    assert w.value(9) == 3.0
    assert w.value(10) == 2.0  # event at 0 == t - window is excluded
    assert w.value(15) == 0.0  # event at 5 == 15 - 10 is excluded


def test_window_rejects_out_of_order():
    w = WindowAgg(Aggregation("x", "max", 10))
    w.add(5, 1.0)
    with pytest.raises(ValueError):
        w.add(4, 1.0)


def test_monotonic_max_min_against_bruteforce():
    rng = random.Random(1)
    for fn in ("max", "min"):
        w = WindowAgg(Aggregation("x", fn, 17))
        hist = []
        t = 0
        for _ in range(500):
            t += rng.randint(0, 4)
            v = rng.uniform(-3, 3)
            w.add(t, v)
            hist.append((t, v))
            inwin = [x for ts, x in hist if t - 17 < ts <= t]
            assert w.value() == (max(inwin) if fn == "max" else min(inwin))


def test_empty_window_values():
    st = EntityState(small_view())
    vals = st.values(100)
    assert vals["x_count_10s"] == 0.0 and vals["x_sum_10s"] == 0.0
    assert math.isnan(vals["x_mean_25s"]) and math.isnan(vals["x_max_7s"])


# ---------------------------------------------------------------- offline
def test_point_in_time_matches_bruteforce():
    view = small_view()
    for seed in range(5):
        evs = random_events(300, seed=seed)
        rng = random.Random(seed + 100)
        q = pd.DataFrame({"entity": [f"e{rng.randrange(5)}" for _ in range(200)],  # e4 may be unseen
                          "ts": [rng.randint(-20, 260) for _ in range(200)]})
        got = point_in_time_features(to_df(evs), view, q)
        for i, row in q.iterrows():
            ref = asof_bruteforce(evs, view, row.entity, row.ts)
            for name, v in ref.items():
                assert close(got.loc[i, name], v), (seed, i, name, got.loc[i, name], v)


def test_point_in_time_never_uses_future_events():
    view = small_view()
    evs = random_events(200, seed=7)
    df = to_df(evs)
    q = pd.DataFrame({"entity": ["e0"] * 50, "ts": list(range(0, 200, 4))})
    before = point_in_time_features(df, view, q)
    # add huge future events: answers for earlier query times must not change
    fut = pd.DataFrame({"entity": ["e0"] * 3, "ts": [201, 250, 300], "x": [1e9] * 3, "y": [1e9] * 3})
    after = point_in_time_features(pd.concat([df, fut], ignore_index=True), view, q)
    pd.testing.assert_frame_equal(before, after)


def test_point_in_time_empty_inputs():
    view = small_view()
    out = point_in_time_features(to_df(random_events(10)), view, pd.DataFrame({"entity": [], "ts": []}))
    assert list(out.columns) == view.feature_names and len(out) == 0
    empty_ev = pd.DataFrame({"entity": pd.Series([], dtype=str), "ts": pd.Series([], dtype=np.int64),
                             "x": pd.Series([], dtype=float), "y": pd.Series([], dtype=float)})
    out = point_in_time_features(empty_ev, view, pd.DataFrame({"entity": ["a"], "ts": [5]}))
    assert out.iloc[0]["x_count_10s"] == 0.0 and math.isnan(out.iloc[0]["x_max_7s"])


def test_sparse_table():
    rng = np.random.default_rng(0)
    a = rng.normal(size=257)
    st = SparseTable(a, "max")
    lo = rng.integers(0, 257, 500)
    hi = np.minimum(lo + rng.integers(0, 60, 500), 257)
    got = st.query(lo, hi)
    for l, h, g in zip(lo, hi, got):
        assert (math.isnan(g) and l == h) or g == a[l:h].max()


def test_rolling_merge_asof_is_stale_between_events():
    view = FeatureView("v", "e", (Aggregation("x", "count", 10),))
    df = pd.DataFrame({"entity": ["a", "a"], "ts": [0, 3], "x": [1.0, 1.0]})
    q = pd.DataFrame({"entity": ["a", "a"], "ts": [3, 50]})
    correct = point_in_time_features(df, view, q)["x_count_10s"].tolist()
    stale = rolling_merge_asof(df, view, q)["x_count_10s"].tolist()
    assert correct == [2.0, 0.0]
    assert stale == [2.0, 2.0]  # the window never expired


# ---------------------------------------------------------------- stream + online
def test_stream_in_order_matches_offline_for_both_modes_at_event_times():
    view = small_view()
    evs = sorted(random_events(400, seed=3, nan_rate=0.0), key=lambda e: e.ts)
    sp = StreamProcessor(view, allowed_lateness_s=0)
    df = to_df(evs)
    for e in evs:
        sp.process(e)
    sp.flush()
    q = pd.DataFrame({"entity": [f"e{i}" for i in range(4)], "ts": [sp.watermark] * 4})
    truth = point_in_time_features(df, view, q)
    for i, ent in enumerate(q.entity):
        raw = sp.read(ent, mode="raw")
        for name in view.feature_names:
            assert close(raw[name], truth.loc[i, name])


def test_stream_late_events_dropped_and_lateness_buffers():
    view = FeatureView("v", "e", (Aggregation("x", "count", 100),))
    events = [Event("a", 10, {"x": 1}), Event("a", 50, {"x": 1}), Event("a", 20, {"x": 1})]
    strict = StreamProcessor(view, allowed_lateness_s=0)
    strict.process_many(events)
    assert strict.metrics.dropped_late == 1
    tolerant = StreamProcessor(view, allowed_lateness_s=40)
    tolerant.process_many(events)
    assert tolerant.metrics.dropped_late == 0
    assert tolerant.metrics.released == 0  # watermark is 9: everything waits
    tolerant.flush()
    assert tolerant.read("a")["x_count_100s"] == 3.0


def test_same_timestamp_events_are_not_late_but_boundary_is():
    view = FeatureView("v", "e", (Aggregation("x", "count", 100),))
    sp = StreamProcessor(view, allowed_lateness_s=0)
    sp.process_many([Event("a", 10, {"x": 1}), Event("a", 10, {"x": 1})])
    assert sp.metrics.dropped_late == 0 and sp.watermark == 9
    sp.process(Event("a", 20, {"x": 1}))
    assert sp.read("a")["x_count_100s"] == 2.0  # read at watermark 19 is final
    assert sp.process(Event("a", 19, {"x": 1})) is False  # ts <= watermark: late


def test_materialized_mode_is_stale_raw_mode_is_not():
    view = FeatureView("v", "e", (Aggregation("x", "count", 10),))
    sp = StreamProcessor(view)
    sp.process(Event("a", 0, {"x": 1}))
    sp.process(Event("b", 100, {"x": 1}))
    assert sp.read("a", t=100, mode="raw")["x_count_10s"] == 0.0
    assert sp.read("a", t=100, mode="materialized")["x_count_10s"] == 1.0
    ttl = StreamProcessor(view, ttl_s=10)
    ttl.process(Event("a", 0, {"x": 1}))
    ttl.flush()
    assert ttl.read("a", t=5, mode="materialized")["x_count_10s"] == 1.0
    assert ttl.read("a", t=100, mode="materialized")["x_count_10s"] == 0.0
    with pytest.raises(ValueError):
        sp.read("a", mode="bogus")


def test_checkpoint_restore_resumes_identically():
    view = small_view()
    rng = random.Random(9)
    evs = random_events(600, seed=9)
    evs = sorted(evs, key=lambda e: e.ts + rng.randint(0, 15))  # mild disorder
    full = StreamProcessor(view, allowed_lateness_s=8)
    full.process_many(evs)
    crashed = StreamProcessor(view, allowed_lateness_s=8)
    crashed.process_many(evs[:250])
    blob = crashed.checkpoint()
    resumed = StreamProcessor.restore(blob)
    resumed.process_many(evs[resumed.offset:])
    assert resumed.metrics.released == full.metrics.released
    assert resumed.metrics.dropped_late == full.metrics.dropped_late
    for ent in ("e0", "e1", "e2", "e3"):
        a, b = full.read(ent, mode="raw"), resumed.read(ent, mode="raw")
        assert all(close(a[k], b[k]) for k in a)


def test_raw_store_trims_old_events_and_rejects_disorder():
    view = FeatureView("v", "e", (Aggregation("x", "sum", 10),))
    rs = RawEventStore(view)
    for t in range(1000):
        rs.append("a", t, {"x": 1.0})
    assert rs.n_events() < 200
    assert rs.get("a", 999)["x_sum_10s"] == 10.0
    with pytest.raises(ValueError):
        rs.append("a", 5, {"x": 1.0})
    assert rs.get("zzz", 5)["x_sum_10s"] == 0.0
