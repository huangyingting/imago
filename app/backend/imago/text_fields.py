"""The text fields request stores accept: trimmed, bounded, valid Unicode."""

from __future__ import annotations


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
