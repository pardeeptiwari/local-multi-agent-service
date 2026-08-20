"""SQLite POS store and deterministic 100-row sample dataset."""

from __future__ import annotations

import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "pos.db"
PRODUCTS = [
    ("Masala Chai", "Beverages", 45.0),
    ("Cold Coffee", "Beverages", 120.0),
    ("Veg Sandwich", "Food", 150.0),
    ("Paneer Wrap", "Food", 210.0),
    ("Chocolate Muffin", "Bakery", 95.0),
]


def connect(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(db_path)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database(db_path: Path = DEFAULT_DB_PATH) -> int:
    """Create the schema and seed exactly 100 rows when the table is empty."""
    with connect(db_path) as connection:
        connection.execute(
            """CREATE TABLE IF NOT EXISTS sales (
                id INTEGER PRIMARY KEY,
                sold_at TEXT NOT NULL,
                product TEXT NOT NULL,
                category TEXT NOT NULL,
                quantity INTEGER NOT NULL CHECK (quantity > 0),
                unit_price REAL NOT NULL CHECK (unit_price >= 0),
                currency TEXT NOT NULL
            )"""
        )
        count = connection.execute("SELECT COUNT(*) FROM sales").fetchone()[0]
        if count == 0:
            start = date(2026, 7, 1)
            rows = []
            for index in range(100):
                product, category, base_price = PRODUCTS[index % len(PRODUCTS)]
                rows.append((
                    index + 1,
                    (start + timedelta(days=index % 31)).isoformat(),
                    product,
                    category,
                    (index % 4) + 1,
                    base_price + (index % 3) * 5,
                    "INR",
                ))
            connection.executemany("INSERT INTO sales VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        return connection.execute("SELECT COUNT(*) FROM sales").fetchone()[0]


def sales_summary(
    db_path: Path = DEFAULT_DB_PATH,
    product: str | None = None,
    category: str | None = None,
) -> dict[str, Any]:
    initialize_database(db_path)
    clauses, parameters = [], []
    if product:
        clauses.append("LOWER(product) = LOWER(?)")
        parameters.append(product)
    if category:
        clauses.append("LOWER(category) = LOWER(?)")
        parameters.append(category)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = f"""SELECT COUNT(*) AS transactions,
                     COALESCE(SUM(quantity), 0) AS items_sold,
                     COALESCE(SUM(quantity * unit_price), 0) AS total_sales,
                     currency
              FROM sales {where} GROUP BY currency"""
    with connect(db_path) as connection:
        rows = [dict(row) for row in connection.execute(sql, parameters).fetchall()]
    return {"filters": {"product": product, "category": category}, "summaries": rows}


def reporting_snapshot(db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Return a structured overall and category snapshot for peer agents."""
    initialize_database(db_path)
    with connect(db_path) as connection:
        overall = dict(connection.execute(
            """SELECT COUNT(*) AS transactions, SUM(quantity) AS items_sold,
                      SUM(quantity * unit_price) AS total_sales, currency
               FROM sales GROUP BY currency"""
        ).fetchone())
        categories = [dict(row) for row in connection.execute(
            """SELECT category, COUNT(*) AS transactions, SUM(quantity) AS items_sold,
                      SUM(quantity * unit_price) AS total_sales
               FROM sales GROUP BY category ORDER BY total_sales DESC"""
        ).fetchall()]
    return {**overall, "categories": categories}


def add_dummy_sales(count: int, db_path: Path = DEFAULT_DB_PATH) -> dict[str, Any]:
    """Append a bounded number of deterministic dummy sales rows."""
    if count < 1 or count > 10_000:
        raise ValueError("Dummy row count must be between 1 and 10,000")
    initialize_database(db_path)
    with connect(db_path) as connection:
        start_id = connection.execute("SELECT COALESCE(MAX(id), 0) FROM sales").fetchone()[0]
        rows = []
        start_date = date(2026, 8, 1)
        for offset in range(count):
            sequence = start_id + offset
            product, category, base_price = PRODUCTS[sequence % len(PRODUCTS)]
            rows.append((
                sequence + 1,
                (start_date + timedelta(days=sequence % 31)).isoformat(),
                product,
                category,
                (sequence % 4) + 1,
                base_price + (sequence % 3) * 5,
                "INR",
            ))
        connection.executemany("INSERT INTO sales VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
        total = connection.execute("SELECT COUNT(*) FROM sales").fetchone()[0]
    return {"rows_added": count, "total_rows": total, "currency": "INR"}
