from eval.clickhouse import ClickHouseTraceRepository
from eval.spans import extract_tool_calls


def test_clickhouse_rows_are_reconstructed_as_a_nested_trace():
    rows = [
        {
            "trace_id": "trace-1", "span_id": "root", "parent_span_id": "",
            "name": "support_agent", "type": "general", "input": "{}",
            "output": '{"output":"done"}', "metadata": '{"model_version":"v1"}',
            "tags": "[]", "start_time": 1, "end_time": 4, "error_info": "",
        },
        {
            "trace_id": "trace-1", "span_id": "tool-1", "parent_span_id": "root",
            "name": "lookup_transaction", "type": "tool",
            "input": '{"transaction_reference":"TXN-1"}',
            "output": '{"found":true}', "metadata": "{}", "tags": "[]",
            "start_time": 2, "end_time": 3, "error_info": "",
        },
    ]
    root = ClickHouseTraceRepository._build_tree(rows, "trace-1")
    assert root.name == "support_agent"
    assert root.output == {"output": "done"}
    assert root.metadata["model_version"] == "v1"
    calls = extract_tool_calls(root)
    assert [call["name"] for call in calls] == ["lookup_transaction"]
    assert calls[0]["input"]["transaction_reference"] == "TXN-1"


def test_clickhouse_trace_requires_one_root():
    rows = [
        {"trace_id": "t", "span_id": "a", "name": "a", "type": "general", "start_time": 1},
        {"trace_id": "t", "span_id": "b", "name": "b", "type": "general", "start_time": 2},
    ]
    try:
        ClickHouseTraceRepository._build_tree(rows, "t")
    except ValueError as exc:
        assert "2 root spans" in str(exc)
    else:
        raise AssertionError("expected malformed trace to be rejected")
