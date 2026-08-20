"""Validated application payloads carried inside A2A artifacts."""

from typing import Literal

from pydantic import BaseModel, Field


class CalculationRequest(BaseModel):
    expression: str = Field(min_length=1, max_length=200)


class CalculationResult(BaseModel):
    expression: str
    result: float


class StockQuoteRequest(BaseModel):
    query: str = Field(min_length=1, max_length=100)


class StockQuoteResult(BaseModel):
    symbol: str
    price: float
    change: float
    change_percent: float
    high: float
    low: float
    open: float
    previous_close: float
    provider_timestamp: str
    quote_age_seconds: int = Field(ge=0)
    is_fresh: bool
    provider: str
    matched_name: str | None = None
    currency: str | None = None
    market_state: str | None = None


class SalesSnapshotRequest(BaseModel):
    operation: Literal["sales_snapshot"] = "sales_snapshot"


class SalesCategory(BaseModel):
    category: str
    transactions: int
    items_sold: int
    total_sales: float


class SalesSnapshot(BaseModel):
    currency: str
    transactions: int
    items_sold: int
    total_sales: float
    categories: list[SalesCategory]


class ConvertedSalesSnapshotRequest(BaseModel):
    operation: Literal["converted_sales_snapshot"] = "converted_sales_snapshot"
    target_currency: str = Field(pattern=r"^[A-Z]{3}$")


class ConvertedSalesCategory(SalesCategory):
    converted_sales: float


class ConvertedSalesSnapshot(BaseModel):
    source_currency: str
    target_currency: str
    rate: float
    rate_date: str
    transactions: int
    items_sold: int
    total_sales: float
    converted_total_sales: float
    categories: list[ConvertedSalesCategory]
