"""Minimal .env loading without an additional dependency."""

from __future__ import annotations

import os
import re
from pathlib import Path
from urllib.parse import urlsplit

from .errors import UserFacingError

_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_DEFAULT_SERVICE_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def load_dotenv(path: Path | None = None) -> Path | None:
    """Load KEY=VALUE entries, without overriding the process environment."""
    env_path = path or Path(__file__).resolve().parent.parent / ".env"
    if not env_path.is_file():
        return None

    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        if key.startswith("export "):
            key = key[7:].strip()
        if not _ENV_KEY_RE.fullmatch(key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        os.environ.setdefault(key, value)
    return env_path


def positive_float(value: str | float, *, name: str) -> float:
    """Parse a finite, positive configuration value."""
    try:
        parsed = float(value)
    except (TypeError, ValueError) as exc:
        raise UserFacingError(f"{name} must be a positive number") from exc
    if not 0 < parsed < float("inf"):
        raise UserFacingError(f"{name} must be a positive number")
    return parsed


def validate_service_url(value: str, *, name: str) -> str:
    """Allow HTTP(S) service endpoints only on explicitly trusted hosts."""
    parsed = urlsplit(value)
    allowed = {
        host.strip().lower()
        for host in os.getenv("AGENT_ALLOWED_SERVICE_HOSTS", "").split(",")
        if host.strip()
    } or set(_DEFAULT_SERVICE_HOSTS)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        raise UserFacingError(f"{name} must be an http(s) URL")
    if parsed.username or parsed.password:
        raise UserFacingError(f"{name} must not contain credentials")
    if parsed.hostname.lower() not in allowed:
        raise UserFacingError(
            f"{name} host is not allowed; configure AGENT_ALLOWED_SERVICE_HOSTS to trust it"
        )
    return value.rstrip("/")
