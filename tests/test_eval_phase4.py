"""Phase 4 verification tests: unified eval report schema, calibration bins & ECE,
subgroup FPR audit row-count totals, threshold trade-off monotonicity, and latency stats.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
REPORT_PATH = ROOT_DIR / "data" / "eval" / "finiq_eval_report.json"

EXPECTED_MODELS = {
    "lightgbm",
    "lightgbm_graph",
    "random_forest",
    "pytorch_mlp",
    "logistic_regression",
    "graphsage",
}


def _load_report() -> dict:
    assert REPORT_PATH.exists(), f"Missing {REPORT_PATH}. Run evaluate_phase4.py first."
    return json.loads(REPORT_PATH.read_text(encoding="utf-8"))


def test_unified_report_contains_all_six_models_and_agent() -> None:
    report = _load_report()
    model_names = {m["model_name"] for m in report["model_comparison"]}
    assert EXPECTED_MODELS.issubset(model_names)
    assert report["dataset"]["test_rows"] == 7_500
    assert report["agent_evaluation"]["total_queries"] == 20
    assert report["agent_evaluation"]["safety_refusal_rate"] == 1.0


def test_calibration_bins_and_ece_valid() -> None:
    report = _load_report()
    primary = report["calibration"]["primary"]
    assert 0.0 <= primary["raw_brier"] <= 1.0
    assert 0.0 <= primary["calibrated_brier"] <= 1.0
    assert 0.0 <= primary["raw_ece"] <= 1.0
    assert 0.0 <= primary["calibrated_ece"] <= 1.0
    assert len(primary["raw_bins"]) == 10
    assert len(primary["calibrated_bins"]) == 10
    assert sum(b["count"] for b in primary["calibrated_bins"]) == 7_500
    assert sum(b["count"] for b in primary["raw_bins"]) == 7_500


def test_subgroup_audit_totals_match_test_split() -> None:
    report = _load_report()
    audit = report["subgroup_fairness_audit"]
    assert audit["test_rows"] == 7_500
    for slice_name, rows in audit["slices"].items():
        total = sum(r["count"] for r in rows)
        assert total == 7_500, f"Slice '{slice_name}' summed to {total}, expected 7500"
        for r in rows:
            assert r["tp"] + r["fp"] + r["tn"] + r["fn"] == r["count"]
            assert 0.0 <= r["fpr"] <= 1.0
            assert 0.0 <= r["recall"] <= 1.0


def test_threshold_tradeoffs_monotonic_fpr() -> None:
    report = _load_report()
    tradeoffs = report["threshold_tradeoffs"]
    assert len(tradeoffs) >= 5
    for prev, curr in zip(tradeoffs, tradeoffs[1:]):
        assert curr["threshold"] > prev["threshold"]
        assert curr["fpr"] <= prev["fpr"] + 1e-9
        assert curr["flagged_count"] <= prev["flagged_count"]


def test_latency_benchmarks_positive_and_ordered() -> None:
    report = _load_report()
    lat = report["latency_benchmarks"]
    for key in (
        "single_txn_lightgbm_scoring",
        "risk_score_sqlite_lookup",
        "shap_sqlite_lookup",
        "graph_cluster_lookup",
    ):
        stats = lat[key]
        assert stats["iterations"] >= 30
        assert math.isfinite(stats["mean_ms"]) and stats["mean_ms"] > 0.0
        assert stats["p50_ms"] > 0.0
        assert stats["p95_ms"] >= stats["p50_ms"]
