"""The three evaluations behind ``reports/``.

* :func:`run_leakage` -- does point-in-time correctness matter for a model?
  Compares an honest pipeline with the classic "join today's snapshot" mistake.
* :func:`run_consistency` -- do the streaming (online) features equal the batch
  (offline) features, and how does allowed lateness trade drops for freshness?
* :func:`run_perf` -- how fast are the offline join and the online reads?

Every function returns a plain dict that the scripts dump as JSON.
"""

from __future__ import annotations

import math
import random
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score

from .definitions import DAY, Event, FeatureView
from .offline import asof_bruteforce, point_in_time_features, rolling_merge_asof
from .stream import StreamProcessor

HORIZON = 30 * DAY


# ------------------------------------------------------------------ labels
def label_rows(events: pd.DataFrame, horizon_s: int = HORIZON) -> pd.DataFrame:
    """One row per (customer, invoice time); label = buys again within horizon.

    Rows whose horizon runs past the end of the data are dropped because
    their label is unknown (right-censored).
    """
    inv = events.groupby(["entity", "invoice"], sort=False)["ts"].min().reset_index()
    times = inv[["entity", "ts"]].drop_duplicates().sort_values(["entity", "ts"], kind="stable")
    times["next_ts"] = times.groupby("entity")["ts"].shift(-1)
    end = int(events["ts"].max())
    times = times[times["ts"] <= end - horizon_s].copy()
    times["label"] = ((times["next_ts"] - times["ts"]) <= horizon_s).astype(int)
    return times.drop(columns="next_ts").sort_values("ts", kind="stable").reset_index(drop=True)


def _auc_ci(y, s, n_boot=200, seed=0):
    rng = np.random.default_rng(seed)
    n = len(y)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if y[idx].min() == y[idx].max():
            continue
        vals.append(roc_auc_score(y[idx], s[idx]))
    return [round(float(np.percentile(vals, 2.5)), 4), round(float(np.percentile(vals, 97.5)), 4)]


def _scores(y, s):
    return {
        "auc": round(float(roc_auc_score(y, s)), 4),
        "auc_ci95": _auc_ci(y, s),
        "avg_precision": round(float(average_precision_score(y, s)), 4),
    }


def run_leakage(events: pd.DataFrame, view: FeatureView, cutoff: str = "2011-03-01") -> dict:
    """Honest (point-in-time) vs leaky (end-of-data snapshot) training data."""
    rows = label_rows(events)
    cut = int(pd.Timestamp(cutoff).timestamp())
    train = rows[rows["ts"] < cut - HORIZON].reset_index(drop=True)  # gap: train labels end before test
    test = rows[rows["ts"] >= cut].reset_index(drop=True)

    pit_tr = point_in_time_features(events, view, train)
    pit_te = point_in_time_features(events, view, test)

    end = int(events["ts"].max())
    ents = rows["entity"].unique()
    snap = point_in_time_features(events, view, pd.DataFrame({"entity": ents, "ts": end}))
    snap.index = ents
    naive_tr = snap.loc[train["entity"]].reset_index(drop=True)
    naive_te = snap.loc[test["entity"]].reset_index(drop=True)

    def fit(X, y):
        return HistGradientBoostingClassifier(random_state=0, max_iter=200).fit(X, y)

    ytr, yte = train["label"].to_numpy(), test["label"].to_numpy()
    m_pit = fit(pit_tr, ytr)
    m_naive = fit(naive_tr, ytr)
    out = {
        "dataset": "UCI Online Retail II (CC BY 4.0)",
        "task": "will the customer purchase again within 30 days of this invoice",
        "cutoff": cutoff,
        "n_train": int(len(train)),
        "n_test": int(len(test)),
        "train_positive_rate": round(float(ytr.mean()), 4),
        "test_positive_rate": round(float(yte.mean()), 4),
        "n_features": len(view.feature_names),
        "results": {
            "pit_model_offline": _scores(yte, m_pit.predict_proba(pit_te)[:, 1]),
            "leaky_model_offline": _scores(yte, m_naive.predict_proba(naive_te)[:, 1]),
            "leaky_model_served_pit_features": _scores(yte, m_naive.predict_proba(pit_te)[:, 1]),
            "heuristic_count_90d": _scores(yte, pit_te["amount_count_90d"].to_numpy()),
        },
    }
    return out


# ------------------------------------------------------------------ consistency
def arrival_order(events: pd.DataFrame, seed: int = 0, straggler_rate: float = 0.05,
                  fast_mean_s: float = 60.0, slow_mean_s: float = 3 * 3600.0) -> np.ndarray:
    """Synthetic delivery delays per invoice; returns a permutation by arrival.

    Each invoice's line items travel together. Most invoices arrive about a
    minute after the event time, a ``straggler_rate`` fraction about three hours
    later (exponential delays). The data has no real arrival times, so this
    disorder model is an explicit, documented assumption.
    """
    rng = np.random.default_rng(seed)
    inv_codes, uniq = pd.factorize(events["invoice"])
    slow = rng.random(len(uniq)) < straggler_rate
    delay = np.where(slow, rng.exponential(slow_mean_s, len(uniq)), rng.exponential(fast_mean_s, len(uniq)))
    arrival = events["ts"].to_numpy(np.float64) + delay[inv_codes]
    return np.argsort(arrival, kind="stable")


def _to_events(df: pd.DataFrame, cols: list[str]) -> list:
    ent = df["entity"].tolist()
    ts = df["ts"].tolist()
    colv = [df[c].tolist() for c in cols]
    return [Event(ent[i], ts[i], {c: colv[j][i] for j, c in enumerate(cols)}) for i in range(len(df))]


def _mismatch(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    x, y = a.to_numpy(np.float64), b.to_numpy(np.float64)
    both_nan = np.isnan(x) & np.isnan(y)
    with np.errstate(invalid="ignore"):
        ok = both_nan | (np.abs(x - y) <= 1e-6 * np.maximum(1.0, np.maximum(np.abs(x), np.abs(y))))
    return {"cell_mismatch_rate": round(float(1 - ok.mean()), 6),
            "row_mismatch_rate": round(float(1 - ok.all(axis=1).mean()), 6)}


def run_consistency(events: pd.DataFrame, view: FeatureView, lateness_s=(0, 300, 3600, 6 * 3600, 24 * 3600),
                    checkpoint_every: int = 20_000, sample_per_checkpoint: int = 50, seed: int = 0) -> dict:
    """Replay the events out of order and compare online reads with offline truth."""
    order = arrival_order(events, seed=seed)
    ev_arrival = events.iloc[order].reset_index(drop=True)
    stream = _to_events(ev_arrival, view.columns)
    out = {"n_events": len(stream), "checkpoint_every": checkpoint_every,
           "sample_per_checkpoint": sample_per_checkpoint, "runs": []}
    for L in lateness_s:
        rng = random.Random(seed)
        sp = StreamProcessor(view, allowed_lateness_s=L)
        accepted = np.zeros(len(stream), dtype=bool)
        q_ent, q_ts, raw_rows, mat_rows = [], [], [], []
        t0 = time.perf_counter()
        process_time = 0.0
        for i, ev in enumerate(stream):
            s = time.perf_counter()
            accepted[i] = sp.process(ev)
            process_time += time.perf_counter() - s
            if (i + 1) % checkpoint_every == 0 and sp.raw.ts:
                keys = list(sp.raw.ts.keys())
                for ent in rng.sample(keys, min(sample_per_checkpoint, len(keys))):
                    q_ent.append(ent)
                    q_ts.append(sp.watermark)
                    raw_rows.append(sp.read(ent, mode="raw"))
                    mat_rows.append(sp.read(ent, mode="materialized"))
        wall = time.perf_counter() - t0
        q = pd.DataFrame({"entity": q_ent, "ts": q_ts})
        raw_df = pd.DataFrame(raw_rows)[view.feature_names]
        mat_df = pd.DataFrame(mat_rows)[view.feature_names]
        truth_all = point_in_time_features(events, view, q)
        truth_accepted = point_in_time_features(ev_arrival[accepted], view, q)
        stale = rolling_merge_asof(events, view, q)
        out["runs"].append({
            "allowed_lateness_s": L,
            "dropped_late": sp.metrics.dropped_late,
            "drop_rate": round(sp.metrics.dropped_late / len(stream), 6),
            "max_reorder_buffer": sp.metrics.max_buffer,
            "events_per_s": round(len(stream) / process_time, 1),
            "replay_wall_s": round(wall, 2),
            "n_queries": len(q),
            "raw_vs_offline_same_events": _mismatch(raw_df, truth_accepted),
            "raw_vs_offline_all_events": _mismatch(raw_df, truth_all),
            "materialized_vs_offline_all_events": _mismatch(mat_df, truth_all),
            "rolling_merge_asof_vs_offline_all_events": _mismatch(stale, truth_all),
        })
    return out


# ------------------------------------------------------------------ performance
def _pct(xs, p):
    return round(float(np.percentile(xs, p)), 2)


def run_perf(events: pd.DataFrame, view: FeatureView, n_reads: int = 20_000, n_brute: int = 2000, seed: int = 0) -> dict:
    """Offline join speed vs baselines, and online read latency per mode."""
    rows = label_rows(events)[["entity", "ts"]]
    res = {"n_events": int(len(events)), "n_queries": int(len(rows))}

    def timed(fn, repeat=3):
        best = math.inf
        for _ in range(repeat):
            s = time.perf_counter()
            fn()
            best = min(best, time.perf_counter() - s)
        return best

    res["pit_join_s"] = round(timed(lambda: point_in_time_features(events, view, rows)), 3)
    res["rolling_merge_asof_s"] = round(timed(lambda: rolling_merge_asof(events, view, rows), repeat=1), 3)

    # brute force on a small sample, reported per query. It scans only the
    # queried entity's events (already grouped), which flatters it.
    sub = rows.sample(n_brute, random_state=seed)
    ev_objs = _to_events(events, view.columns)
    by_ent: dict = {}
    for e in ev_objs:
        by_ent.setdefault(e.entity, []).append(e)
    s = time.perf_counter()
    for ent, t in zip(sub["entity"], sub["ts"]):
        asof_bruteforce(by_ent[ent], view, ent, int(t))
    brute_per_q = (time.perf_counter() - s) / n_brute
    s = time.perf_counter()
    point_in_time_features(events, view, sub)
    pit_small = time.perf_counter() - s
    res["bruteforce_ms_per_query_entity_scan"] = round(brute_per_q * 1e3, 3)
    res["pit_join_ms_per_query_at_full_scale"] = round(res["pit_join_s"] / len(rows) * 1e3, 5)
    res["pit_join_s_for_brute_sample"] = round(pit_small, 4)
    res["n_brute_queries"] = n_brute

    sp = StreamProcessor(view)
    s = time.perf_counter()
    sp.process_many(ev_objs)
    sp.flush()
    res["stream_in_order_events_per_s"] = round(len(ev_objs) / (time.perf_counter() - s), 1)
    rng = random.Random(seed)
    ents = list(sp.raw.ts.keys())
    picks = [rng.choice(ents) for _ in range(n_reads)]
    for mode in ("materialized", "raw"):
        lat = []
        for ent in picks:
            s = time.perf_counter_ns()
            sp.read(ent, mode=mode)
            lat.append((time.perf_counter_ns() - s) / 1e3)
        res[f"online_read_{mode}_us"] = {"p50": _pct(lat, 50), "p95": _pct(lat, 95), "p99": _pct(lat, 99)}
    res["raw_store_events_retained"] = sp.raw.n_events()
    return res
