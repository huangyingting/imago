"""The fields requests and settings accept: text trimmed, bounded and valid
Unicode; numbers finite and within their range."""

from __future__ import annotations

import math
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
