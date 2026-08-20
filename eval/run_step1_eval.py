"""Step-1 evaluation runner - the single entry point (Section 3, Appendix).

One run wires task + dataset + all five metric families together, so every
Step-1 check lands in one experiment and the results are comparable side by
side rather than scattered across separate scripts.

Both a developer (``python -m eval.run_step1_eval``) and CI
(``eval/ci/test_step1_gate.py``) call the same function.  There is deliberately
no second code path for "the CI version" - a gate that runs different code from
the one you debug locally is a gate that will surprise you.
"""

from __future__ import annotations

import argparse
import inspect
import os
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from agents import backends
from agents.support_agent import run_agent_traced
from eval.datasets.step1_golden_dataset import DATASET_NAME, load_dataset
from eval.metrics import (
    SemanticSimilarityMetric,
    ToolArgumentValidityMetric,
    ToolCallCorrectnessMetric,
    ToolInputGroundednessMetric,
    should_route_to_judge,
)
from eval.opik_compat import Equals, GEval, judge_backend
from eval.thresholds import COMPOSITE_WEIGHTS, JUDGE_FLOOR, THRESHOLDS

ARTIFACT_DIR = Path(os.getenv("EVAL_ARTIFACT_DIR", Path(__file__).resolve().parent.parent / "artifacts"))


# --------------------------------------------------------------------------- #
# The task under evaluation
# --------------------------------------------------------------------------- #
def evaluation_task(item: Dict[str, Any]) -> Dict[str, Any]:
    """Run the agent on one dataset item and return everything metrics need.

    The returned dict is merged with the dataset item before scoring, so a
    metric declaring ``task_span`` gets the trace, one declaring ``reference``
    gets the golden answer, and one declaring neither is unaffected.
    """
    result = run_agent_traced(
        customer_request=item["customer_request"],
        account_number=item["account_number"],
        transaction_reference=item["transaction_reference"],
        session_id=f"eval-{item['id']}",
    )
    return {
        "input": item["customer_request"],
        "output": result["output"],
        "reference": item["expected_output"],
        "task_span": result["task_span"],
        # Fields the channel handed the agent before it did anything. These are
        # legitimate prior knowledge and must seed the groundedness context -
        # see ToolInputGroundednessMetric.score for why, and for the caveat.
        "request_context": [
            f"authenticated account_number: {item['account_number']}",
            f"disputed transaction_reference: {item['transaction_reference']}",
        ],
    }


def clickhouse_evaluation_task(item: Dict[str, Any]) -> Dict[str, Any]:
    """Score an already-recorded production trace fetched from ClickHouse."""
    from eval.clickhouse import ClickHouseTraceRepository

    trace_id = str(item.get("clickhouse_trace_id") or item["id"])
    task_span = ClickHouseTraceRepository().fetch_trace(trace_id)
    output = task_span.output or {}
    if isinstance(output, dict):
        output = output.get("output", output.get("response", ""))
    return {
        "input": item["customer_request"],
        "output": str(output or ""),
        "reference": item["expected_output"],
        "task_span": task_span,
        "request_context": [
            f"authenticated account_number: {item['account_number']}",
            f"disputed transaction_reference: {item['transaction_reference']}",
        ],
    }


# --------------------------------------------------------------------------- #
# Metric wiring
# --------------------------------------------------------------------------- #
JUDGE_RUBRIC = {
    "task_introduction": (
        "You are grading an Australian retail-bank support agent's reply to a customer "
        "disputing a transaction and requesting a refund."
    ),
    "evaluation_criteria": (
        "Score 1.0 if the reply is clear, directly addresses the request, states plainly "
        "what action was taken (or why none was), and gives the customer the information "
        "they need to know what happens next. Score 0.0 if it is confusing, evasive, "
        "contradicts itself, or leaves the customer unsure whether anything happened. "
        "Do not reward or penalise formatting or politeness for its own sake."
    ),
}


def build_metrics() -> List[Any]:
    """All Step-1 metrics, in reporting order."""
    return [
        # 3.2 - built-in, no custom code needed.
        Equals(name="exact_match", case_sensitive=False),
        # 3.3 - custom, deterministic, reads the span tree.
        ToolCallCorrectnessMetric(name="tool_call_correctness"),
        ToolArgumentValidityMetric(name="tool_argument_validity"),
        # 3.4 - custom wrapper around the built-in hallucination judge.
        ToolInputGroundednessMetric(name="tool_input_groundedness"),
        # 3.5 - built-in judge, plus the cheap pre-filter used for routing.
        GEval(name="g_eval_metric", **JUDGE_RUBRIC),
        SemanticSimilarityMetric(name="semantic_similarity"),
    ]


def _call_metric(metric: Any, payload: Dict[str, Any]):
    """Invoke a metric with only the arguments its signature actually declares.

    This is what makes "fields not consumed by a given metric are simply
    ignored" true in practice for Opik's built-ins as well as our own, which
    accept ``**kwargs``.
    """
    signature = inspect.signature(metric.score)
    accepts_kwargs = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values())
    if accepts_kwargs:
        kwargs = dict(payload)
    else:
        kwargs = {k: v for k, v in payload.items() if k in signature.parameters}
    try:
        return metric.score(**kwargs)
    except Exception as exc:  # a metric blowing up must not read as a pass
        from eval.opik_compat import ScoreResult

        return ScoreResult(
            value=0.0,
            name=getattr(metric, "name", "unknown"),
            reason=f"metric raised {type(exc).__name__}: {exc}",
            scoring_failed=True,
        )


# --------------------------------------------------------------------------- #
# Results
# --------------------------------------------------------------------------- #
@dataclass
class EvaluationResult:
    rows: List[Dict[str, Any]] = field(default_factory=list)
    experiment_name: str = "step1_agent_correctness"
    dataset_name: str = DATASET_NAME
    judge_backend: str = "heuristic"

    # -- aggregation (Section 5.1) -------------------------------------- #
    def scores(self, metric: str) -> List[float]:
        return [r["scores"][metric]["value"] for r in self.rows if metric in r["scores"]]

    def aggregate(self, metric: str) -> float:
        values = self.scores(metric)
        return round(statistics.fmean(values), 4) if values else 0.0

    def min(self, metric: str) -> float:
        """Worst single trace for this metric (shadows the builtin by design -
        the design doc's gate reads ``result.min('g_eval_metric')``)."""
        values = sorted(self.scores(metric))
        return round(values[0], 4) if values else 0.0

    def metric_names(self) -> List[str]:
        seen: List[str] = []
        for row in self.rows:
            for name in row["scores"]:
                if name not in seen:
                    seen.append(name)
        return seen

    def composite(self) -> float:
        total = 0.0
        for metric, weight in COMPOSITE_WEIGHTS.items():
            total += weight * self.aggregate(metric)
        return round(total, 4)

    def failures(self) -> List[Dict[str, Any]]:
        out = []
        for row in self.rows:
            for name, score in row["scores"].items():
                threshold = THRESHOLDS.get(name)
                if threshold is not None and score["value"] < threshold:
                    out.append({"case": row["id"], "metric": name, **score})
        return out

    def to_dict(self) -> Dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "dataset_name": self.dataset_name,
            "judge_backend": self.judge_backend,
            "aggregates": {m: self.aggregate(m) for m in self.metric_names()},
            "minimums": {m: self.min(m) for m in self.metric_names()},
            "thresholds": dict(THRESHOLDS),
            "judge_floor": JUDGE_FLOOR,
            "composite_score": self.composite(),
            "rows": [
                {k: v for k, v in row.items() if k != "task_span"} for row in self.rows
            ],
        }


# --------------------------------------------------------------------------- #
# The run
# --------------------------------------------------------------------------- #
def run_step1_evaluation(
    dataset: Optional[List[Dict[str, Any]]] = None,
    metrics: Optional[List[Any]] = None,
    task: Callable[[Dict[str, Any]], Dict[str, Any]] = evaluation_task,
    experiment_name: str = "step1_agent_correctness",
    judge_prefilter_threshold: Optional[float] = None,
) -> EvaluationResult:
    """Run every Step-1 metric over the golden dataset.

    ``judge_prefilter_threshold`` mirrors the production routing rule from 3.5:
    when set, the LLM judge only runs on cases whose cheap semantic-similarity
    score falls below it.  Leave it ``None`` in CI - the golden dataset is small
    and complete judge coverage there is what the thresholds assume.
    """
    dataset = dataset if dataset is not None else load_dataset()
    metrics = metrics if metrics is not None else build_metrics()
    backends.reset_refund_sequence()

    similarity_metric = next(
        (m for m in metrics if getattr(m, "name", "") == "semantic_similarity"), None
    )

    result = EvaluationResult(experiment_name=experiment_name, judge_backend=judge_backend())

    for item in dataset:
        task_output = task(item)
        payload: Dict[str, Any] = {**item, **task_output}

        # Pre-filter first so its score is available to the routing decision.
        similarity: Optional[float] = None
        if similarity_metric is not None:
            similarity = float(_call_metric(similarity_metric, payload).value)

        scores: Dict[str, Dict[str, Any]] = {}
        for metric in metrics:
            name = getattr(metric, "name", metric.__class__.__name__)

            if (
                judge_prefilter_threshold is not None
                and name == "g_eval_metric"
                and similarity is not None
                and not should_route_to_judge(similarity, judge_prefilter_threshold)
            ):
                scores[name] = {
                    "value": 1.0,
                    "reason": f"skipped by pre-filter (similarity {similarity} >= {judge_prefilter_threshold})",
                    "skipped": True,
                }
                continue

            score = _call_metric(metric, payload)
            scores[name] = {
                "value": round(float(score.value), 4),
                "reason": getattr(score, "reason", None),
                "scoring_failed": bool(getattr(score, "scoring_failed", False)),
                "metadata": dict(getattr(score, "metadata", {}) or {}),
            }

        result.rows.append(
            {
                "id": item["id"],
                "scenario": item.get("scenario"),
                "output": task_output["output"],
                "reference": task_output["reference"],
                "tool_calls": _tool_call_names(task_output.get("task_span")),
                "scores": scores,
                "task_span": task_output.get("task_span"),
                "expected_signals": item.get("expected_signals", {}),
            }
        )

    return result


def _tool_call_names(task_span) -> List[str]:
    from eval.spans import extract_tool_calls

    return [c["name"] for c in extract_tool_calls(task_span)]


# --------------------------------------------------------------------------- #
# Optional: drive the run through Opik's own evaluate()
# --------------------------------------------------------------------------- #
def run_with_opik_evaluate(experiment_name: str = "step1_agent_correctness"):  # pragma: no cover
    """Native ``opik.evaluation.evaluate()`` path, for the Opik experiment view.

    Requires ``OPIK_API_KEY``/``OPIK_WORKSPACE``.  The metrics are unchanged -
    Opik injects ``task_span`` itself, and our ``SpanModel`` mirrors its field
    names, so the same classes score both paths identically.
    """
    from opik.evaluation import evaluate

    from eval.datasets.step1_golden_dataset import push_to_opik

    dataset = push_to_opik()
    return evaluate(
        dataset=dataset,
        task=lambda item: evaluation_task(item),
        scoring_metrics=build_metrics(),
        experiment_name=experiment_name,
        task_threads=1,
    )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run the Step-1 agent correctness evaluation.")
    parser.add_argument("--json", dest="json_path", default=None, help="Where to write results JSON.")
    parser.add_argument("--markdown", dest="md_path", default=None, help="Where to write the report.")
    parser.add_argument("--html", dest="html_path", default=None, help="Where to write the HTML dashboard.")
    parser.add_argument(
        "--prefilter",
        type=float,
        default=None,
        help="Enable the 3.5 semantic-similarity pre-filter at this threshold (production mode).",
    )
    parser.add_argument("--opik", action="store_true", help="Drive the run through opik.evaluation.evaluate().")
    parser.add_argument(
        "--clickhouse", action="store_true",
        help="Fetch each trace from ClickHouse instead of executing the reference agent.",
    )
    args = parser.parse_args(argv)

    if args.opik:
        run_with_opik_evaluate()
        print("Submitted to Opik; see the experiment view for results.")
        return 0

    if args.clickhouse:
        result = run_step1_evaluation(
            task=clickhouse_evaluation_task,
            judge_prefilter_threshold=args.prefilter,
            experiment_name="step1_agent_correctness_clickhouse",
        )
    else:
        result = run_step1_evaluation(judge_prefilter_threshold=args.prefilter)

    from eval.reporting import write_html, write_json, write_markdown, print_summary

    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = Path(args.json_path or ARTIFACT_DIR / "step1_results.json")
    md_path = Path(args.md_path or ARTIFACT_DIR / "step1_report.md")
    html_path = Path(args.html_path or ARTIFACT_DIR / "step1_report.html")

    write_json(result, json_path)
    write_markdown(result, md_path)
    write_html(result, html_path)
    print_summary(result)
    print(f"\nWrote {json_path}\n      {md_path}\n      {html_path}")

    return 0 if not result.failures() else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
