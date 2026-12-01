"""Run the evaluations and write reports/*.json plus charts.

Usage:
    python scripts/run_eval.py                 # all three
    python scripts/run_eval.py leakage perf    # a subset
"""

from __future__ import annotations

import json
import platform
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from pitfs.datasets import load_events  # noqa: E402
from pitfs.definitions import customer_view  # noqa: E402
from pitfs.experiments import run_consistency, run_leakage, run_perf  # noqa: E402

REPORTS = ROOT / "reports"
INK, TEAL, OCHRE, BRICK, SLATE = "#1f2a30", "#1b7f79", "#d08c2e", "#b4432f", "#6b7c85"


def _save(name: str, obj: dict) -> None:
    obj = {"machine": f"{platform.system()} {platform.machine()} / Python {platform.python_version()}", **obj}
    (REPORTS / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n")
    print(f"wrote reports/{name}.json")


def chart_leakage(r: dict) -> None:
    res = r["results"]
    labels = ["Leaky model\n(offline report)", "Point-in-time model\n(offline = served)",
              "Leaky model\n(as served)", "Heuristic\n(count 90d)"]
    keys = ["leaky_model_offline", "pit_model_offline", "leaky_model_served_pit_features", "heuristic_count_90d"]
    vals = [res[k]["auc"] for k in keys]
    err = [[v - res[k]["auc_ci95"][0] for k, v in zip(keys, vals)], [res[k]["auc_ci95"][1] - v for k, v in zip(keys, vals)]]
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    ax.bar(labels, vals, yerr=err, color=[OCHRE, TEAL, BRICK, SLATE], capsize=4, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.012, f"{v:.4f}", ha="center", color=INK, fontsize=9)
    ax.set_ylim(0.6, 0.86)
    ax.set_ylabel("Test ROC AUC (95% bootstrap CI)")
    ax.set_title("Repurchase-in-30-days model: offline estimate vs what serving delivers", fontsize=10)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS / "leakage_auc.png", dpi=150)
    plt.close(fig)


def chart_consistency(r: dict) -> None:
    runs = r["runs"]
    xs = [f"{x['allowed_lateness_s'] // 60} min" if x["allowed_lateness_s"] < 3600 else f"{x['allowed_lateness_s'] // 3600} h" for x in runs]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(xs, [x["drop_rate"] * 100 for x in runs], marker="o", color=BRICK)
    ax[0].set_ylabel("Events dropped as late (%)")
    ax[0].set_xlabel("Allowed lateness (= online freshness lag)")
    ax[0].set_title("Lateness vs dropped events", fontsize=10)
    for key, color, lab in [("raw_vs_offline_all_events", TEAL, "Read-time aggregation"),
                            ("materialized_vs_offline_all_events", OCHRE, "Write-time materialized"),
                            ("rolling_merge_asof_vs_offline_all_events", SLATE, "rolling + merge_asof")]:
        ax[1].plot(xs, [x[key]["row_mismatch_rate"] * 100 for x in runs], marker="o", color=color, label=lab)
    ax[1].set_ylabel("Feature rows differing from truth (%)")
    ax[1].set_xlabel("Allowed lateness")
    ax[1].set_title("Online vs point-in-time truth", fontsize=10)
    ax[1].legend(fontsize=8, frameon=False)
    for a in ax:
        a.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(REPORTS / "consistency.png", dpi=150)
    plt.close(fig)


def main(which: list[str]) -> None:
    REPORTS.mkdir(exist_ok=True)
    events = load_events()
    view = customer_view()
    if "leakage" in which:
        r = run_leakage(events, view)
        _save("leakage", r)
        chart_leakage(r)
    if "consistency" in which:
        r = run_consistency(events, view)
        _save("consistency", r)
        chart_consistency(r)
    if "perf" in which:
        _save("perf", run_perf(events, view))


if __name__ == "__main__":
    main(sys.argv[1:] or ["leakage", "consistency", "perf"])
