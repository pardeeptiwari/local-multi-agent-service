"""Deterministic stock quote agent backed by Finnhub."""

from __future__ import annotations

import json
import csv
import io
import os
import re
from difflib import SequenceMatcher
from functools import lru_cache
from datetime import datetime, timezone
from typing import Any
from urllib.parse import urlencode
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from live_observability import operation
from ollama_tool_agent.tracing import traceable


SYMBOL_PATTERN = re.compile(r"^[A-Z0-9.:-]{1,20}$")
QUERY_PATTERN = re.compile(r"^[A-Za-z0-9 .&():_-]{1,100}$")
NSE_CATALOG_URL = "https://archives.nseindia.com/content/equities/EQUITY_L.csv"
BSE_CATALOG_URL = (
    "https://api.bseindia.com/BseIndiaAPI/api/ListofScripData/w?"
    "Group=&Scripcode=&industry=&segment=Equity&status=Active"
)
NAME_STOP_WORDS = {"LIMITED", "LTD", "THE", "OF", "AND", "CORPORATION", "COMPANY", "CO", "INDIA"}
ACRONYM_STOP_WORDS = {"LIMITED", "LTD", "THE", "OF", "AND", "CO", "INDIA"}


def _name_tokens(value: str) -> list[str]:
    return [token for token in re.findall(r"[A-Z0-9]+", value.upper()) if token not in NAME_STOP_WORDS]


def resolve_exact_listed_company(query: str) -> tuple[str, str] | None:
    """Resolve only strong catalog identities suitable for routing correction."""
    requested = query.strip().upper()
    query_tokens = _name_tokens(requested)
    compact_query = "".join(re.findall(r"[A-Z0-9]+", requested))
    matches: list[tuple[int, str, str]] = []
    for provider_symbol, company_name, exchange in _indian_equity_catalog():
        base_symbol = provider_symbol.rsplit(".", 1)[0]
        name_tokens = _name_tokens(company_name)
        acronym_tokens = [
            token for token in re.findall(r"[A-Z0-9]+", company_name.upper())
            if token not in ACRONYM_STOP_WORDS
        ]
        acronym = "".join(token[0] for token in acronym_tokens if token)
        exact = requested in {base_symbol, provider_symbol}
        exact_name = bool(query_tokens) and query_tokens == name_tokens
        exact_acronym = len(compact_query) >= 2 and compact_query == acronym
        if exact or exact_name or exact_acronym:
            matches.append((1 if exchange == "NSE" else 0, provider_symbol, company_name))
    if not matches:
        return None
    matches.sort(reverse=True)
    _, symbol, name = matches[0]
    return symbol, name


@lru_cache(maxsize=1)
def _indian_equity_catalog() -> tuple[tuple[str, str, str], ...]:
    """Load official NSE/BSE identity data once per Stock Agent process."""
    entries: list[tuple[str, str, str]] = []
    headers = {"User-Agent": "Mozilla/5.0 ollama-stock-agent/1.0"}
    try:
        with urlopen(Request(NSE_CATALOG_URL, headers=headers), timeout=30) as response:
            text = response.read().decode("utf-8-sig", errors="replace")
        for row in csv.DictReader(io.StringIO(text)):
            symbol = str(row.get("SYMBOL") or "").strip().upper()
            name = str(row.get("NAME OF COMPANY") or "").strip()
            if symbol and name:
                entries.append((f"{symbol}.NS", name, "NSE"))
    except Exception:
        pass
    try:
        request = Request(BSE_CATALOG_URL, headers={**headers, "Referer": "https://www.bseindia.com/"})
        with urlopen(request, timeout=30) as response:
            rows = json.load(response)
        for row in rows if isinstance(rows, list) else []:
            code = str(row.get("SCRIP_CD") or "").strip()
            name = str(row.get("Scrip_Name") or "").strip()
            if code.isdigit() and name:
                entries.append((f"{code}.BO", name, "BSE"))
    except Exception:
        pass
    return tuple(entries)


class StockAgent:
    def __init__(self, api_key: str | None = None, timeout: float | None = None) -> None:
        self.api_key = api_key or os.getenv("FINNHUB_API_KEY")
        self.timeout = timeout if timeout is not None else float(os.getenv("STOCK_API_TIMEOUT", "15"))

    @traceable(name="get_stock_quote", run_type="tool")
    def get_quote(self, query: str) -> dict[str, Any]:
        query = query.strip()
        if not QUERY_PATTERN.fullmatch(query):
            raise ValueError("Stock query contains unsupported characters")
        if not self.api_key:
            raise RuntimeError(
                "FINNHUB_API_KEY is not configured. Create a free Finnhub API key and add it to .env."
            )
        requested = query.upper()
        candidates: list[tuple[str, str | None]] = []
        if SYMBOL_PATTERN.fullmatch(requested):
            candidates.append((requested, None))
        seen: set[str] = set()
        for symbol, description in candidates:
            if symbol in seen:
                continue
            seen.add(symbol)
            data = self._try_quote(symbol)
            if data is None:
                continue
            price = float(data.get("c") or 0)
            timestamp = int(data.get("t") or 0)
            if price > 0 and timestamp > 0:
                return self._quote_result(symbol, description, data)
        # Direct tickers take one request. Symbol search is only used when a
        # direct quote fails or the user supplied a company name.
        for symbol, description in self._catalog_candidates(query):
            if symbol in seen:
                continue
            seen.add(symbol)
            data = self._try_quote(symbol)
            if data is None:
                continue
            price = float(data.get("c") or 0)
            timestamp = int(data.get("t") or 0)
            if price > 0 and timestamp > 0:
                return self._quote_result(symbol, description, data)
        for symbol, description in self._search_symbols(query):
            if symbol in seen:
                continue
            seen.add(symbol)
            data = self._try_quote(symbol)
            if data is None:
                continue
            price = float(data.get("c") or 0)
            timestamp = int(data.get("t") or 0)
            if price > 0 and timestamp > 0:
                return self._quote_result(symbol, description, data)
        raise ValueError(f"No quote was found for stock query {query}")

    def _try_quote(self, symbol: str) -> dict[str, Any] | None:
        try:
            return self._fetch_available_quote(symbol)
        except Exception:
            return None

    def _catalog_candidates(self, query: str) -> list[tuple[str, str | None]]:
        """Rank exact tickers and company names from official NSE/BSE lists."""
        requested = query.strip().upper()
        query_tokens = _name_tokens(requested)
        compact_query = "".join(query_tokens)
        scored: list[tuple[float, str, str]] = []
        for provider_symbol, company_name, exchange in _indian_equity_catalog():
            base_symbol = provider_symbol.rsplit(".", 1)[0]
            name_upper = company_name.upper()
            name_tokens = _name_tokens(name_upper)
            if requested in {base_symbol, provider_symbol}:
                score = 200.0
            else:
                overlap = len(set(query_tokens) & set(name_tokens))
                coverage = overlap / max(1, len(set(query_tokens)))
                similarity = SequenceMatcher(None, " ".join(query_tokens), " ".join(name_tokens)).ratio()
                acronym_tokens = [
                    token for token in re.findall(r"[A-Z0-9]+", name_upper)
                    if token not in ACRONYM_STOP_WORDS
                ]
                acronym = "".join(token[0] for token in acronym_tokens if token)
                score = coverage * 100 + similarity * 40
                acronym_match = compact_query == acronym
                if acronym_match:
                    score += 120
                if not acronym_match and coverage < 0.5 and similarity < 0.55:
                    continue
            # Prefer NSE when the same company is listed on both exchanges.
            score += 2 if exchange == "NSE" else 0
            scored.append((score, provider_symbol, company_name))
        scored.sort(reverse=True)
        return [(symbol, name) for _, symbol, name in scored[:10]]

    def _fetch_available_quote(self, symbol: str) -> dict[str, Any]:
        """Use Finnhub first and a no-key chart endpoint when access is denied."""
        try:
            data = self._fetch_quote(symbol)
            if float(data.get("c") or 0) > 0 and int(data.get("t") or 0) > 0:
                data["_provider"] = "Finnhub"
                return data
        except HTTPError as exc:
            if exc.code not in {403, 404, 422, 429}:
                raise
        return self._fetch_yahoo_quote(symbol)

    def _fetch_quote(self, symbol: str) -> dict[str, Any]:
        query = urlencode({"symbol": symbol})
        request = Request(
            f"https://finnhub.io/api/v1/quote?{query}",
            headers={"X-Finnhub-Token": self.api_key, "User-Agent": "ollama-stock-agent/1.0"},
        )
        with operation("stock", "get_stock_quote", details={"symbol": symbol}):
            with urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        if data.get("error"):
            raise RuntimeError(f"Stock provider rejected symbol {symbol}: {data['error']}")
        return data

    def _search_symbols(self, query: str) -> list[tuple[str, str | None]]:
        request = Request(
            f"https://finnhub.io/api/v1/search?{urlencode({'q': query})}",
            headers={"X-Finnhub-Token": self.api_key or "", "User-Agent": "ollama-stock-agent/1.0"},
        )
        with operation("stock", "resolve_stock_symbol", details={"query": query}):
            with urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        results = data.get("result") or []

        def score(item: dict[str, Any]) -> tuple[int, int]:
            description = str(item.get("description") or "").lower()
            symbol = str(item.get("symbol") or "").upper()
            query_words = set(query.lower().split())
            word_matches = sum(word in description for word in query_words)
            india_bonus = int("india" in query_words and (symbol.endswith(".NS") or "india" in description))
            return india_bonus, word_matches

        ordered = sorted(results, key=score, reverse=True)
        return [
            (str(item["symbol"]).upper(), str(item.get("description") or "") or None)
            for item in ordered[:10]
            if item.get("symbol") and SYMBOL_PATTERN.fullmatch(str(item["symbol"]).upper())
        ]

    def _fetch_yahoo_quote(self, symbol: str) -> dict[str, Any]:
        """Fetch latest chart metadata without an API key as a fallback."""
        url = (
            "https://query1.finance.yahoo.com/v8/finance/chart/"
            f"{symbol}?{urlencode({'interval': '1m', 'range': '1d'})}"
        )
        request = Request(url, headers={"User-Agent": "Mozilla/5.0 ollama-stock-agent/1.0"})
        with operation("stock", "get_stock_quote_fallback", details={"symbol": symbol}):
            with urlopen(request, timeout=self.timeout) as response:
                payload = json.load(response)
        result = (payload.get("chart", {}).get("result") or [{}])[0]
        meta = result.get("meta") or {}
        price = float(meta.get("regularMarketPrice") or 0)
        previous = float(meta.get("previousClose") or meta.get("chartPreviousClose") or 0)
        change = price - previous if price and previous else 0.0
        return {
            "c": price,
            "d": change,
            "dp": change / previous * 100 if previous else 0.0,
            "h": float(meta.get("regularMarketDayHigh") or 0),
            "l": float(meta.get("regularMarketDayLow") or 0),
            "o": float(meta.get("regularMarketOpen") or 0),
            "pc": previous,
            "t": int(meta.get("regularMarketTime") or 0),
            "_provider": "Yahoo Finance chart",
            "_currency": meta.get("currency"),
            "_market_state": meta.get("marketState"),
        }

    def _quote_result(self, symbol: str, description: str | None, data: dict[str, Any]) -> dict[str, Any]:
        price = float(data.get("c") or 0)
        timestamp = int(data.get("t") or 0)
        quote_time = datetime.fromtimestamp(timestamp, tz=timezone.utc)
        now = datetime.now(timezone.utc)
        age_seconds = max(0, int((now - quote_time).total_seconds()))
        return {
            "symbol": symbol,
            "price": price,
            "change": float(data.get("d") or 0),
            "change_percent": float(data.get("dp") or 0),
            "high": float(data.get("h") or 0),
            "low": float(data.get("l") or 0),
            "open": float(data.get("o") or 0),
            "previous_close": float(data.get("pc") or 0),
            "provider_timestamp": quote_time.isoformat(),
            "quote_age_seconds": age_seconds,
            "is_fresh": age_seconds <= int(os.getenv("STOCK_QUOTE_FRESH_SECONDS", "300")),
            "provider": str(data.get("_provider") or "Finnhub"),
            "matched_name": description,
            "currency": data.get("_currency"),
            "market_state": data.get("_market_state"),
        }

    @traceable(name="stock_agent", run_type="chain")
    def run(self, query: str) -> str:
        quote = self.get_quote(query)
        freshness = "fresh" if quote["is_fresh"] else f"{quote['quote_age_seconds']:,} seconds old"
        company = f" ({quote['matched_name']})" if quote.get("matched_name") else ""
        currency = f" {quote['currency']}" if quote.get("currency") else ""
        return (
            f"{quote['symbol']}{company} quote: {quote['price']:,.2f}{currency}. "
            f"Change: {quote['change']:+,.2f} ({quote['change_percent']:+.2f}%). "
            f"Open: {quote['open']:,.2f}; high: {quote['high']:,.2f}; low: {quote['low']:,.2f}; "
            f"previous close: {quote['previous_close']:,.2f}. "
            f"Provider timestamp: {quote['provider_timestamp']} ({freshness}). Source: {quote['provider']}."
        )
