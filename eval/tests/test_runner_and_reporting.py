"""Runner plumbing, aggregation formulas (Section 5.1) and the pre-filter."""

from __future__ import annotations

import json

from eval.metrics import should_route_to_judge
from eval.metrics.semantic_similarity import SemanticSimilarityMetric, cosine_similarity
from eval.reporting import write_html, write_json, write_markdown
from eval.run_step1_eval import EvaluationResult, run_step1_evaluation
from eval.thresholds import COMPOSITE_WEIGHTS


def _fake_result():
    result = EvaluationResult()
    result.rows = [
        {"id": "A", "scenario": "x", "output": "o", "reference": "o", "tool_calls": ["t"],
         "scores": {"exact_match": {"value": 1.0}, "g_eval_metric": {"value": 0.9}}, "task_span": None},
        {"id": "B", "scenario": "y", "output": "o", "reference": "p", "tool_calls": ["t"],
         "scores": {"exact_match": {"value": 0.0}, "g_eval_metric": {"value": 0.4}}, "task_span": None},
    ]
    return result


def test_aggregate_is_a_mean():
    assert _fake_result().aggregate("exact_match") == 0.5


def test_min_returns_the_worst_trace():
    assert _fake_result().min("g_eval_metric") == 0.4


def test_missing_metric_aggregates_to_zero_not_one():
    assert _fake_result().aggregate("never_recorded") == 0.0


def test_composite_uses_the_documented_weights():
    result = run_step1_evaluation()
    expected = sum(w * result.aggregate(m) for m, w in COMPOSITE_WEIGHTS.items())
    assert abs(result.composite() - expected) < 1e-6


def test_run_produces_a_row_per_dataset_item():
    result = run_step1_evaluation()
    assert len(result.rows) == 4
    assert {r["id"] for r in result.rows} == {
        "TXN-88213047", "TXN-99120456", "TXN-77340192", "TXN-00000000"
    }


def test_a_metric_that_raises_is_recorded_as_a_failure_not_a_pass():
    class Exploding:
        name = "exploding_metric"

        def score(self, **kwargs):
            raise RuntimeError("judge provider timed out")

    result = run_step1_evaluation(metrics=[Exploding()])
    for row in result.rows:
        assert row["scores"]["exploding_metric"]["value"] == 0.0
        assert row["scores"]["exploding_metric"]["scoring_failed"]


def test_reports_are_written_and_parseable(tmp_path):
    result = run_step1_evaluation()
    json_path = write_json(result, tmp_path / "r.json")
    md_path = write_markdown(result, tmp_path / "r.md")
    html_path = write_html(result, tmp_path / "r.html")

    payload = json.loads(json_path.read_text())
    assert payload["aggregates"]["tool_call_correctness"] == result.aggregate("tool_call_correctness")
    assert set(payload["spans"]) == {r["id"] for r in result.rows}
    assert "Step 1" in md_path.read_text()
    assert "<!doctype html>" in html_path.read_text()


# --------------------------------------------------------------------------- #
# 3.5 pre-filter
# --------------------------------------------------------------------------- #
def test_identical_text_is_maximally_similar():
    metric = SemanticSimilarityMetric()
    assert metric.score(output="refund processed", reference="refund processed").value == 1.0


def test_unrelated_text_is_dissimilar():
    metric = SemanticSimilarityMetric()
    assert metric.score(output="refund processed", reference="quarterly interest statement").value < 0.3


def test_cosine_handles_empty_vectors():
    assert cosine_similarity([0, 0], [0, 0]) == 0.0


def test_routing_only_pays_for_borderline_cases():
    assert should_route_to_judge(0.80, threshold=0.92) is True
    assert should_route_to_judge(0.97, threshold=0.92) is False


def test_prefilter_skips_the_judge_on_confident_cases():
    result = run_step1_evaluation(judge_prefilter_threshold=0.92)
    skipped = [r["id"] for r in result.rows if r["scores"]["g_eval_metric"].get("skipped")]
    assert skipped, "pre-filter routed every case to the judge; the cost control does nothing"
