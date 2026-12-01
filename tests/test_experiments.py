import numpy as np
import pandas as pd

from pitfs.datasets import clean
from pitfs.definitions import DAY, customer_view
from pitfs.experiments import HORIZON, arrival_order, label_rows, run_consistency, run_leakage, run_perf


def test_label_rows_definition():
    ev = pd.DataFrame({
        "entity": ["a", "a", "a", "b", "z"],
        "ts": [0, 10 * DAY, 100 * DAY, 5 * DAY, 200 * DAY],
        "invoice": ["1", "2", "3", "4", "5"],
        "amount": [1.0] * 5,
    })
    rows = label_rows(ev)
    # rows later than end - 30d are censored (a@100d is fine: end is 200d)
    got = {(r.entity, r.ts): r.label for r in rows.itertuples()}
    assert got[("a", 0)] == 1  # next purchase after 10 days
    assert got[("a", 10 * DAY)] == 0  # next after 90 days
    assert got[("a", 100 * DAY)] == 0  # never again
    assert got[("b", 5 * DAY)] == 0
    assert ("z", 200 * DAY) not in got
    assert rows["ts"].max() <= 200 * DAY - HORIZON


def test_clean_rules():
    raw = pd.DataFrame({
        "Invoice": ["1", "C2", "3", "4", "5"],
        "Customer ID": [1.0, 1.0, None, 2.0, 2.0],
        "Quantity": [2, 1, 1, -1, 3],
        "Price": [1.5, 1.0, 1.0, 1.0, 0.5],
        "InvoiceDate": pd.to_datetime(["2010-01-01"] * 5),
    })
    ev = clean(raw)
    assert list(ev["invoice"]) == ["1", "5"]
    assert list(ev["amount"]) == [3.0, 1.5]
    assert list(ev["entity"]) == ["1", "2"]


def test_arrival_order_is_permutation_and_keeps_invoices_together(retail_like):
    order = arrival_order(retail_like, seed=1)
    assert sorted(order.tolist()) == list(range(len(retail_like)))
    arr = retail_like.iloc[order]
    # all line items of an invoice are contiguous in arrival order
    first = arr.groupby("invoice").cumcount() == 0
    assert first.sum() == retail_like["invoice"].nunique()
    blocks = (arr["invoice"] != arr["invoice"].shift()).sum()
    assert blocks == retail_like["invoice"].nunique()


def test_consistency_online_equals_offline_on_same_events(retail_like):
    r = run_consistency(retail_like, customer_view(), lateness_s=(0, 30 * DAY),
                        checkpoint_every=500, sample_per_checkpoint=10)
    strict, loose = r["runs"]
    for run in r["runs"]:
        assert run["n_queries"] > 0
        assert run["raw_vs_offline_same_events"]["cell_mismatch_rate"] == 0.0
    assert loose["dropped_late"] == 0
    assert loose["raw_vs_offline_all_events"]["cell_mismatch_rate"] == 0.0
    assert strict["dropped_late"] >= loose["dropped_late"]
    # write-time materialization goes stale between events
    assert loose["materialized_vs_offline_all_events"]["row_mismatch_rate"] > 0.0


def test_leakage_experiment_runs_and_reports(retail_like):
    r = run_leakage(retail_like, customer_view(), cutoff="2010-12-01")
    assert r["n_train"] > 50 and r["n_test"] > 50
    for v in r["results"].values():
        assert 0.0 <= v["auc"] <= 1.0
        lo, hi = v["auc_ci95"]
        assert lo <= hi


def test_perf_smoke(retail_like):
    r = run_perf(retail_like, customer_view(), n_reads=200, n_brute=20)
    assert r["pit_join_s"] > 0
    assert set(r["online_read_raw_us"]) == {"p50", "p95", "p99"}
    assert r["n_queries"] == len(label_rows(retail_like))
    assert np.isfinite(r["stream_in_order_events_per_s"])
