from fastapi.testclient import TestClient

from pitfs.api import create_app
from pitfs.definitions import Aggregation, FeatureView


def client(lateness=0):
    view = FeatureView("v", "user", (Aggregation("x", "count", 100), Aggregation("x", "max", 100)))
    return TestClient(create_app(view, lateness_s=lateness))


def test_health_and_view():
    c = client()
    assert c.get("/health").json() == {"status": "ok"}
    v = c.get("/view").json()
    assert v["features"] == ["x_count_100s", "x_max_100s"] and len(v["version"]) == 12


def test_push_read_and_late_drop():
    c = client(lateness=0)
    r = c.post("/events", json={"events": [
        {"entity": "a", "ts": 10, "values": {"x": 3}},
        {"entity": "a", "ts": 20, "values": {"x": 5}},
        {"entity": "b", "ts": 30, "values": {"x": 1}},
        {"entity": "a", "ts": 15, "values": {"x": 9}},  # late: watermark is 29
    ]}).json()
    assert r == {"accepted": 3, "dropped_late": 1, "watermark": 29}
    f = c.get("/features/a").json()
    assert f["as_of"] == 29 and f["features"] == {"x_count_100s": 2.0, "x_max_100s": 5.0}
    # unknown entity: max of empty window is null in JSON
    assert c.get("/features/zzz").json()["features"] == {"x_count_100s": 0.0, "x_max_100s": None}
    m = c.get("/metrics").json()
    assert m["dropped_late"] == 1 and m["buffered"] == 1


def test_read_past_watermark_is_rejected_and_mode_validated():
    c = client()
    c.post("/events", json={"events": [{"entity": "a", "ts": 10, "values": {"x": 1}}]})
    assert c.get("/features/a", params={"t": 50}).status_code == 409
    assert c.get("/features/a", params={"mode": "nope"}).status_code == 422
    c.post("/flush")
    assert c.get("/features/a", params={"t": 10, "mode": "materialized"}).json()["features"]["x_count_100s"] == 1.0


def test_batch_and_offline_asof_agree_with_online():
    c = client()
    evs = [{"entity": e, "ts": t, "values": {"x": float(t % 7)}} for t, e in
           zip(range(0, 300, 3), ["a", "b", "c"] * 34)]
    c.post("/events", json={"events": evs})
    c.post("/flush")
    online = c.post("/features:batch", json={"entities": ["a", "b", "c"], "t": 297}).json()["features"]
    offline = c.post("/offline/as-of", json={"rows": [["a", 297], ["b", 297], ["c", 297]]}).json()["rows"]
    assert [online[e] for e in "abc"] == offline


def test_offline_asof_with_no_events():
    c = client()
    rows = c.post("/offline/as-of", json={"rows": [["a", 5]]}).json()["rows"]
    assert rows == [{"x_count_100s": 0.0, "x_max_100s": None}]
