"""Deterministic correctness checks for agent outputs and trajectories."""

from __future__ import annotations

from math import isclose
from typing import Iterable

from a2a_agents.models import ConvertedSalesSnapshot, SalesSnapshot

from .golden_cases import ALLOWED_DESTINATIONS


def validate_sales_snapshot(snapshot: SalesSnapshot, *, tolerance: float = 0.01) -> None:
    """Raise AssertionError when a POS snapshot is internally inconsistent."""
    assert snapshot.transactions == sum(row.transactions for row in snapshot.categories)
    assert snapshot.items_sold == sum(row.items_sold for row in snapshot.categories)
    assert isclose(
        snapshot.total_sales,
        sum(row.total_sales for row in snapshot.categories),
        abs_tol=tolerance,
    )
    assert snapshot.currency and len(snapshot.currency) == 3


def validate_converted_snapshot(
    snapshot: ConvertedSalesSnapshot,
    *,
    tolerance: float = 0.02,
) -> None:
    """Check source totals, conversions, category totals, and metadata."""
    assert snapshot.source_currency != snapshot.target_currency
    assert snapshot.rate > 0
    assert snapshot.rate_date
    assert snapshot.transactions == sum(row.transactions for row in snapshot.categories)
    assert snapshot.items_sold == sum(row.items_sold for row in snapshot.categories)
    assert isclose(
        snapshot.total_sales,
        sum(row.total_sales for row in snapshot.categories),
        abs_tol=tolerance,
    )
    assert isclose(
        snapshot.converted_total_sales,
        snapshot.total_sales * snapshot.rate,
        abs_tol=tolerance,
    )
    for row in snapshot.categories:
        assert isclose(row.converted_sales, row.total_sales * snapshot.rate, abs_tol=tolerance)
    assert isclose(
        snapshot.converted_total_sales,
        sum(row.converted_sales for row in snapshot.categories),
        abs_tol=tolerance * max(1, len(snapshot.categories)),
    )


def category_shares(snapshot: SalesSnapshot | ConvertedSalesSnapshot) -> list[float]:
    if not snapshot.total_sales:
        return [0.0 for _ in snapshot.categories]
    return [row.total_sales / snapshot.total_sales * 100 for row in snapshot.categories]


def cumulative_shares(snapshot: SalesSnapshot | ConvertedSalesSnapshot) -> list[float]:
    total = 0.0
    values = []
    for share in category_shares(snapshot):
        total += share
        values.append(min(total, 100.0))
    return values


def validate_shares(snapshot: SalesSnapshot | ConvertedSalesSnapshot) -> None:
    shares = category_shares(snapshot)
    if snapshot.total_sales:
        assert isclose(sum(shares), 100.0, abs_tol=0.1)
    cumulative = cumulative_shares(snapshot)
    assert cumulative == sorted(cumulative)
    if cumulative and snapshot.total_sales:
        assert isclose(cumulative[-1], 100.0, abs_tol=0.1)


def validate_route(intent: str, destinations: Iterable[str]) -> None:
    """Enforce the allow-list so unrelated agents cannot be selected."""
    assert intent in ALLOWED_DESTINATIONS, f"Unknown intent: {intent}"
    selected = set(destinations)
    unexpected = selected - ALLOWED_DESTINATIONS[intent]
    assert not unexpected, f"{intent} selected disallowed destinations: {sorted(unexpected)}"


def validate_reporting_trajectory(destinations: Iterable[str], *, converted: bool) -> None:
    """Validate the required A2A collaborators for a management report."""
    path = list(destinations)
    assert path[:2] == ["reporting_agent", "pos_agent"]
    assert "weather" not in path
    if converted:
        assert "exchange_rate" in path
        assert "calculator_agent" in path
        assert path.index("exchange_rate") < path.index("calculator_agent")

