from pos_agent.database import initialize_database, reporting_snapshot
from a2a_agents.models import SalesSnapshot


def test_reporting_snapshot_is_valid_and_complete(tmp_path):
    db = tmp_path / "pos.db"
    initialize_database(db)
    snapshot = SalesSnapshot.model_validate(reporting_snapshot(db))
    assert snapshot.transactions == 100
    assert sum(category.total_sales for category in snapshot.categories) == snapshot.total_sales
    assert {category.category for category in snapshot.categories} == {"Beverages", "Food", "Bakery"}
