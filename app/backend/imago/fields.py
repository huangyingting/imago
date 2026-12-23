"""The fields requests and settings accept: text trimmed, bounded and valid
Unicode; numbers finite and within their range; booleans; and the UTC
timestamps stored records carry."""

from __future__ import annotations

import math
from datetime import datetime, timezone
from numbers import Real


def text_field(
    value: object,
    field: str,
    maximum: int | None = None,
    *,
    error: type[Exception],
    allow_empty: bool = False,
) -> str:
    """``value`` stripped of surrounding whitespace; ``error`` names ``field``
    when it is not a string, is empty (unless ``allow_empty``), is longer than
    ``maximum`` characters or holds text UTF-8 cannot encode."""
    if not isinstance(value, str):
        raise error(f"{field} must be a string")
    normalized = value.strip()
    if not normalized and not allow_empty:
        raise error(f"{field} must not be empty")
    if maximum is not None and len(normalized) > maximum:
        raise error(f"{field} must be at most {maximum} characters")
    try:
        normalized.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise error(f"{field} must contain valid Unicode") from exc
    return normalized


def number_field(
    value: object,
    field: str,
    bounds: tuple[float, float],
    *,
    error: type[Exception] = ValueError,
) -> float:
    """``value`` as a float; ``error`` names ``field`` when it is not a finite
    number within ``bounds`` (inclusive)."""
    low, high = bounds
    if (
        isinstance(value, bool)
        or not isinstance(value, Real)
        or not math.isfinite(value)
        or not low <= value <= high
    ):
        raise error(f"{field} must be between {low:g} and {high:g}")
    return float(value)


def bool_field(
    value: object, field: str, *, default: bool = False, error: type[Exception] = ValueError,
) -> bool:
    """``value`` as a boolean, ``default`` when absent; ``error`` names
    ``field`` when it is anything else."""
    if value is None:
        return default
    if not isinstance(value, bool):
        raise error(f"{field} must be a boolean")
    return value


def int_field(
    value: object, field: str, *, minimum: int = 1, maximum: int = 10_000, error: type[Exception] = ValueError,
) -> int:
    """``value`` as an integer within ``minimum``..``maximum``; ``error``
    names ``field`` otherwise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise error(f"{field} must be an integer")
    if not minimum <= value <= maximum:
        raise error(f"{field} must be between {minimum} and {maximum}")
    return value


def utc_now() -> str:
    """The current time as an ISO 8601 UTC timestamp, as stored records keep it."""
    return datetime.now(tz=timezone.utc).isoformat()
