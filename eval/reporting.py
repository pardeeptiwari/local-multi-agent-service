"""Turning an evaluation run into something a human and a CI job can both read.

Three outputs, all written to ``artifacts/``:

* ``step1_results.json`` - machine-readable, the thing to diff between runs and
  to feed Step-3 regression comparisons.
* ``step1_report.md``    - what gets posted on a PR.
* ``step1_report.html``  - a self-contained page to upload as a CI artifact.

Per-case rows come first and aggregates second, on purpose.  An aggregate tells
you the build failed; only the per-case row tells you which customer scenario
broke and why.
"""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any, Dict, List

from eval.thresholds import COMPOSITE_WEIGHTS, JUDGE_DEPENDENT, JUDGE_FLOOR, THRESHOLDS

REPORTED_METRICS = [
    "exact_match",
    "tool_call_correctness",
    "tool_argument_validity",
    "tool_input_groundedness",
    "g_eval_metric",
    "semantic_similarity",
]


def _fmt(value: float) -> str:
    return f"{value:.2f}"


def _status(metric: str, value: float, judge_real: bool) -> str:
    threshold = THRESHOLDS.get(metric)
    if threshold is None:
        return "info"
    if metric in JUDGE_DEPENDENT and not judge_real:
        return "not-gating"
    return "pass" if value >= threshold else "FAIL"


# --------------------------------------------------------------------------- #
def write_json(result, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = result.to_dict()
    payload["spans"] = {
        row["id"]: row["task_span"].to_dict()
        for row in result.rows
        if hasattr(row.get("task_span"), "to_dict")
    }
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
def write_markdown(result, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    judge_real = not result.judge_backend.startswith("heuristic")
    metrics = [m for m in REPORTED_METRICS if m in result.metric_names()]

    lines: List[str] = [
        "# Step 1 - Agent Correctness Evaluation",
        "",
        f"- **Experiment:** `{result.experiment_name}`",
        f"- **Dataset:** `{result.dataset_name}` ({len(result.rows)} cases)",
        f"- **LLM judge backend:** `{result.judge_backend}`"
        + ("" if judge_real else "  _(placeholder - judge thresholds are reported but not gating)_"),
        f"- **Composite readiness score:** **{_fmt(result.composite())}** "
        f"(weights: {', '.join(f'{k}={v}' for k, v in COMPOSITE_WEIGHTS.items())})",
        "",
        "> The composite is a dashboard summary only. Individual thresholds below are the gate,",
        "> because averaging can mask one badly-failing category behind three passing ones.",
        "",
        "## Per-case results",
        "",
        "| Case | Scenario | " + " | ".join(metrics) + " |",
        "| --- | --- | " + " | ".join("---" for _ in metrics) + " |",
    ]

    for row in result.rows:
        cells = [_fmt(row["scores"][m]["value"]) if m in row["scores"] else "-" for m in metrics]
        lines.append(f"| `{row['id']}` | {row.get('scenario', '')} | " + " | ".join(cells) + " |")

    lines += ["", "## Why each non-perfect score happened", ""]
    any_detail = False
    for row in result.rows:
        details = [
            (name, score)
            for name, score in row["scores"].items()
            if score["value"] < 1.0 and name in metrics
        ]
        if not details:
            continue
        any_detail = True
        lines.append(f"**`{row['id']}` - {row.get('scenario', '')}**")
        lines.append("")
        for name, score in details:
            lines.append(f"- `{name}` = {_fmt(score['value'])} - {score.get('reason')}")
        lines.append("")
    if not any_detail:
        lines += ["Every metric scored 1.00 on every case.", ""]

    lines += ["## Aggregates vs. gate", "", "| Metric | Score | Threshold | Status |", "| --- | --- | --- | --- |"]
    for metric in metrics:
        value = result.aggregate(metric)
        threshold = THRESHOLDS.get(metric)
        lines.append(
            f"| {metric} | {_fmt(value)} | "
            f"{'-' if threshold is None else _fmt(threshold)} | "
            f"{_status(metric, value, judge_real)} |"
        )
    if "g_eval_metric" in metrics:
        floor = result.min("g_eval_metric")
        lines.append(
            f"| g_eval_metric (worst case) | {_fmt(floor)} | {_fmt(JUDGE_FLOOR)} | "
            f"{_status('g_eval_metric', floor if floor >= JUDGE_FLOOR else 0.0, judge_real)} |"
        )

    lines += ["", "## Trajectories observed", ""]
    for row in result.rows:
        lines.append(f"- `{row['id']}`: {' -> '.join(row['tool_calls']) or '(no tool calls)'}")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
_HTML_TEMPLATE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Step 1 - Agent Correctness</title>
<style>
  :root {{ color-scheme: light dark; --bg:#0f1115; --fg:#e6e8ee; --mut:#9aa3b2;
           --card:#171a21; --line:#262b36; --ok:#3fb950; --bad:#f85149; --warn:#d29922; }}
  @media (prefers-color-scheme: light) {{
    :root {{ --bg:#f7f8fa; --fg:#1c2027; --mut:#5b6472; --card:#fff; --line:#e3e6ec;
             --ok:#1a7f37; --bad:#cf222e; --warn:#9a6700; }} }}
  body {{ margin:0; padding:2rem 1.25rem; background:var(--bg); color:var(--fg);
          font:15px/1.55 ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif; }}
  main {{ max-width: 1000px; margin: 0 auto; }}
  h1 {{ font-size:1.5rem; margin:0 0 .25rem; letter-spacing:-.01em; }}
  .sub {{ color:var(--mut); margin:0 0 1.5rem; font-size:.9rem; }}
  .cards {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:.75rem; margin-bottom:1.5rem; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:.85rem .95rem; }}
  .card .k {{ color:var(--mut); font-size:.72rem; text-transform:uppercase; letter-spacing:.06em; }}
  .card .v {{ font-size:1.5rem; font-variant-numeric:tabular-nums; margin-top:.2rem; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card);
           border:1px solid var(--line); border-radius:10px; overflow:hidden; margin-bottom:1.5rem; }}
  th,td {{ padding:.55rem .7rem; text-align:left; border-bottom:1px solid var(--line); font-size:.87rem; }}
  th {{ color:var(--mut); font-weight:600; font-size:.72rem; text-transform:uppercase; letter-spacing:.06em; }}
  tr:last-child td {{ border-bottom:none; }}
  td.num {{ font-variant-numeric:tabular-nums; }}
  .ok {{ color:var(--ok); }} .bad {{ color:var(--bad); font-weight:600; }} .warn {{ color:var(--warn); }}
  code {{ font:13px ui-monospace,SFMono-Regular,Menlo,monospace; }}
  .why {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:1rem; margin-bottom:1.5rem; }}
  .why p {{ margin:.35rem 0; font-size:.87rem; }}
  h2 {{ font-size:1rem; margin:1.75rem 0 .6rem; }}
  .note {{ color:var(--mut); font-size:.82rem; }}
</style></head><body><main>
<h1>Step 1 &mdash; Agent Correctness</h1>
<p class="sub">{sub}</p>
<div class="cards">{cards}</div>
<h2>Per-case results</h2>
{case_table}
<h2>Aggregates vs. gate</h2>
{agg_table}
<h2>Why each non-perfect score happened</h2>
<div class="why">{why}</div>
<p class="note">The composite score is a dashboard summary only &mdash; the per-metric thresholds are the gate.</p>
</main></body></html>
"""


def write_html(result, path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    judge_real = not result.judge_backend.startswith("heuristic")
    metrics = [m for m in REPORTED_METRICS if m in result.metric_names()]

    failures = result.failures()
    cards = "".join(
        f'<div class="card"><div class="k">{html.escape(k)}</div>'
        f'<div class="v {cls}">{v}</div></div>'
        for k, v, cls in [
            ("Composite", _fmt(result.composite()), ""),
            ("Cases", str(len(result.rows)), ""),
            ("Failing checks", str(len(failures)), "bad" if failures else "ok"),
            ("Judge backend", html.escape(result.judge_backend), "" if judge_real else "warn"),
        ]
    )

    head = "".join(f"<th>{html.escape(m)}</th>" for m in metrics)
    body = ""
    for row in result.rows:
        cells = ""
        for m in metrics:
            score = row["scores"].get(m)
            if score is None:
                cells += '<td class="num">&ndash;</td>'
                continue
            threshold = THRESHOLDS.get(m)
            cls = "ok"
            if threshold is not None and score["value"] < threshold:
                cls = "warn" if (m in JUDGE_DEPENDENT and not judge_real) else "bad"
            cells += f'<td class="num {cls}" title="{html.escape(str(score.get("reason") or ""))}">{_fmt(score["value"])}</td>'
        body += (
            f"<tr><td><code>{html.escape(row['id'])}</code></td>"
            f"<td>{html.escape(str(row.get('scenario') or ''))}</td>{cells}</tr>"
        )
    case_table = f"<table><thead><tr><th>Case</th><th>Scenario</th>{head}</tr></thead><tbody>{body}</tbody></table>"

    agg_rows = ""
    for m in metrics:
        value = result.aggregate(m)
        threshold = THRESHOLDS.get(m)
        status = _status(m, value, judge_real)
        cls = {"pass": "ok", "FAIL": "bad", "not-gating": "warn"}.get(status, "")
        agg_rows += (
            f"<tr><td>{html.escape(m)}</td><td class='num'>{_fmt(value)}</td>"
            f"<td class='num'>{'&ndash;' if threshold is None else _fmt(threshold)}</td>"
            f"<td class='{cls}'>{status}</td></tr>"
        )
    agg_table = (
        "<table><thead><tr><th>Metric</th><th>Score</th><th>Threshold</th><th>Status</th></tr>"
        f"</thead><tbody>{agg_rows}</tbody></table>"
    )

    why_parts = []
    for row in result.rows:
        for name, score in row["scores"].items():
            if name in metrics and score["value"] < 1.0:
                why_parts.append(
                    f"<p><code>{html.escape(row['id'])}</code> &middot; "
                    f"<strong>{html.escape(name)}</strong> = {_fmt(score['value'])} &mdash; "
                    f"{html.escape(str(score.get('reason') or ''))}</p>"
                )
    why = "".join(why_parts) or "<p>Every metric scored 1.00 on every case.</p>"

    sub = (
        f"{html.escape(result.experiment_name)} &middot; dataset "
        f"<code>{html.escape(result.dataset_name)}</code>"
    )

    path.write_text(
        _HTML_TEMPLATE.format(sub=sub, cards=cards, case_table=case_table, agg_table=agg_table, why=why),
        encoding="utf-8",
    )
    return path


# --------------------------------------------------------------------------- #
def print_summary(result) -> None:
    judge_real = not result.judge_backend.startswith("heuristic")
    print(f"\nStep 1 evaluation - {len(result.rows)} cases - judge backend: {result.judge_backend}")
    print("-" * 78)
    for row in result.rows:
        print(f"{row['id']:<16} {row.get('scenario', '')}")
        for name in REPORTED_METRICS:
            score = row["scores"].get(name)
            if score is None:
                continue
            mark = "ok  " if score["value"] >= (THRESHOLDS.get(name) or 0.0) else "FAIL"
            print(f"    {mark} {name:<26} {score['value']:.2f}  {score.get('reason') or ''}"[:150])
        print()
    print("-" * 78)
    for metric in REPORTED_METRICS:
        if metric not in result.metric_names():
            continue
        value = result.aggregate(metric)
        threshold = THRESHOLDS.get(metric)
        suffix = "" if threshold is None else f" (threshold {threshold:.2f}) {_status(metric, value, judge_real)}"
        print(f"{metric:<28} {value:.2f}{suffix}")
    print(f"{'composite_score':<28} {result.composite():.2f}")


def summary_dict(result) -> Dict[str, Any]:
    return result.to_dict()
