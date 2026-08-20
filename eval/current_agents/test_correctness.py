import pytest

from a2a_agents.models import ConvertedSalesSnapshot, SalesSnapshot
from pos_agent.database import initialize_database, reporting_snapshot

from .correctness import (
    validate_converted_snapshot,
    validate_reporting_trajectory,
    validate_route,
    validate_sales_snapshot,
    validate_shares,
)


def test_real_seed_snapshot_satisfies_report_invariants(tmp_path):
    database = tmp_path / "pos.db"
    initialize_database(database)
    snapshot = SalesSnapshot.model_validate(reporting_snapshot(database))
    validate_sales_snapshot(snapshot)
    validate_shares(snapshot)


def converted_fixture() -> ConvertedSalesSnapshot:
    return ConvertedSalesSnapshot.model_validate({
        "source_currency": "INR",
        "target_currency": "USD",
        "rate": 0.0125,
        "rate_date": "2026-08-18",
        "transactions": 3,
        "items_sold": 6,
        "total_sales": 1000.0,
        "converted_total_sales": 12.5,
        "categories": [
            {"category": "Food", "transactions": 2, "items_sold": 4, "total_sales": 600.0, "converted_sales": 7.5},
            {"category": "Bakery", "transactions": 1, "items_sold": 2, "total_sales": 400.0, "converted_sales": 5.0},
        ],
    })


def test_converted_snapshot_satisfies_currency_invariants():
    snapshot = converted_fixture()
    validate_converted_snapshot(snapshot)
    validate_shares(snapshot)


def test_invented_converted_total_is_rejected():
    data = converted_fixture().model_dump()
    data["converted_total_sales"] = 999.0
    with pytest.raises(AssertionError):
        validate_converted_snapshot(ConvertedSalesSnapshot.model_validate(data))


@pytest.mark.parametrize(
    "intent,destinations",
    [
        ("conversation", []),
        ("calculator", ["calculator"]),
        ("weather", ["weather"]),
        ("pos_analysis", ["pos_agent"]),
        ("currency_exchange", ["pos_agent"]),
        ("reporting", ["reporting_agent"]),
    ],
)
def test_allowed_routes(intent, destinations):
    validate_route(intent, destinations)


def test_weather_is_rejected_from_reporting_route():
    with pytest.raises(AssertionError):
        validate_route("reporting", ["weather"])


def test_converted_report_requires_ordered_collaboration():
    validate_reporting_trajectory(
        ["reporting_agent", "pos_agent", "exchange_rate", "calculator_agent"],
        converted=True,
    )
    with pytest.raises(AssertionError):
        validate_reporting_trajectory(
            ["reporting_agent", "pos_agent", "calculator_agent", "exchange_rate"],
            converted=True,
        )
