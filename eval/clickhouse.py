"""ClickHouse-backed trace source for the correctness evaluator.

The metrics consume a nested span tree, while observability tables normally
store one flat row per span.  This module is the boundary between those two
shapes: it fetches JSONEachRow over ClickHouse's HTTP API and rebuilds the tree.
"""

from __future__ import annotations

import base64
import json
import os
import ssl
import urllib.parse
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from agents.observability import SpanModel


def _json(value: Any, default: Any) -> Any:
    if value is None or value == "":
        return default
    if isinstance(value, (dict, list)):
        return value
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def _timestamp(value: Any) -> Optional[float]:
    if value is None or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        text = str(value).strip().replace(" ", "T")
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        parsed = datetime.fromisoformat(text)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.timestamp()


@dataclass
class ClickHouseConfig:
    url: str = "http://localhost:8123"
    database: str = "default"
    table: str = "agent_spans"
    user: str = "default"
    password: str = ""
    verify_tls: bool = True
    timeout: float = 15.0

    @classmethod
    def from_env(cls) -> "ClickHouseConfig":
        return cls(
            url=os.getenv("CLICKHOUSE_URL", "http://localhost:8123"),
            database=os.getenv("CLICKHOUSE_DATABASE", "default"),
            table=os.getenv("CLICKHOUSE_SPANS_TABLE", "agent_spans"),
            user=os.getenv("CLICKHOUSE_USER", "default"),
            password=os.getenv("CLICKHOUSE_PASSWORD", ""),
            verify_tls=os.getenv("CLICKHOUSE_VERIFY_TLS", "1").lower() not in {"0", "false", "no"},
            timeout=float(os.getenv("CLICKHOUSE_TIMEOUT", "15")),
        )


class ClickHouseTraceRepository:
    """Read trace rows and reconstruct the shape expected by existing metrics."""

    COLUMNS = (
        "trace_id, span_id, parent_span_id, name, type, input, output, metadata, "
        "tags, start_time, end_time, error_info"
    )

    def __init__(self, config: Optional[ClickHouseConfig] = None) -> None:
        self.config = config or ClickHouseConfig.from_env()

    @staticmethod
    def _identifier(value: str) -> str:
        parts = value.split(".")
        if not parts or any(not p.replace("_", "").isalnum() for p in parts):
            raise ValueError(f"unsafe ClickHouse identifier: {value!r}")
        return ".".join(f"`{p}`" for p in parts)

    def fetch_trace(self, trace_id: str) -> SpanModel:
        table = self._identifier(self.config.table)
        query = (
            f"SELECT {self.COLUMNS} FROM {table} "
            "WHERE trace_id = {trace_id:String} ORDER BY start_time FORMAT JSONEachRow"
        )
        rows = self._query(query, {"param_trace_id": trace_id})
        if not rows:
            raise LookupError(f"no ClickHouse spans found for trace_id={trace_id!r}")
        return self._build_tree(rows, trace_id)

    def _query(self, query: str, params: Dict[str, str]) -> List[Dict[str, Any]]:
        url_params = {"database": self.config.database, **params}
        url = self.config.url.rstrip("/") + "/?" + urllib.parse.urlencode(url_params)
        request = urllib.request.Request(url, data=query.encode("utf-8"), method="POST")
        token = base64.b64encode(f"{self.config.user}:{self.config.password}".encode()).decode()
        request.add_header("Authorization", f"Basic {token}")
        request.add_header("Content-Type", "text/plain; charset=utf-8")
        context = None
        if url.startswith("https://") and not self.config.verify_tls:
            context = ssl._create_unverified_context()  # explicitly configured for local/self-signed deployments
        try:
            with urllib.request.urlopen(request, timeout=self.config.timeout, context=context) as response:
                body = response.read().decode("utf-8")
        except Exception as exc:
            raise ConnectionError(f"ClickHouse query failed at {self.config.url}: {exc}") from exc
        return [json.loads(line) for line in body.splitlines() if line.strip()]

    @classmethod
    def _build_tree(cls, rows: List[Dict[str, Any]], trace_id: str) -> SpanModel:
        nodes: Dict[str, SpanModel] = {}
        parents: Dict[str, Optional[str]] = {}
        for row in rows:
            span_id = str(row["span_id"])
            nodes[span_id] = SpanModel(
                id=span_id,
                name=str(row.get("name") or "<unnamed>"),
                type=str(row.get("type") or "general"),
                input=_json(row.get("input"), {}),
                output=_json(row.get("output"), None),
                metadata=_json(row.get("metadata"), {}),
                tags=_json(row.get("tags"), []),
                start_time=_timestamp(row.get("start_time")) or 0.0,
                end_time=_timestamp(row.get("end_time")),
                error_info=_json(row.get("error_info"), None),
            )
            parents[span_id] = str(row["parent_span_id"]) if row.get("parent_span_id") else None

        roots: List[SpanModel] = []
        for span_id, node in nodes.items():
            parent_id = parents[span_id]
            if parent_id and parent_id in nodes:
                nodes[parent_id].spans.append(node)
            else:
                roots.append(node)
        for node in nodes.values():
            node.spans.sort(key=lambda span: span.start_time)
        if len(roots) != 1:
            raise ValueError(f"trace {trace_id!r} has {len(roots)} root spans; expected exactly one")
        return roots[0]
