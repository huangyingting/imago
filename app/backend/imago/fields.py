"""The fields requests and settings accept: text trimmed, bounded and valid
Unicode; numbers finite and within their range; booleans; seeds;
identifiers; and the UTC timestamps stored records carry."""

from __future__ import annotations

import math
import secrets
from datetime import datetime, timezone
from numbers import Real

from .limits import ID_RE

#: The token a seed field takes for a seed drawn when the value is read.
RANDOM_SEED = "random"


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
    bounds: tuple[float, float] | None = None,
    *,
    error: type[Exception] = ValueError,
) -> float:
    """``value`` as a float; ``error`` names ``field`` when it is not a finite
    number, or not within ``bounds`` (inclusive) when given."""
    finite = not isinstance(value, bool) and isinstance(value, Real) and math.isfinite(value)
    if bounds is None:
        if not finite:
            raise error(f"{field} must be a finite number")
    elif not finite or not bounds[0] <= value <= bounds[1]:
        raise error(f"{field} must be between {bounds[0]:g} and {bounds[1]:g}")
    return float(value)


def bool_field(
    value: object, field: str, *, default: bool | None = False, error: type[Exception] = ValueError,
) -> bool:
    """``value`` as a boolean, ``default`` when absent; ``error`` names
    ``field`` when it is anything else, or absent without a ``default``."""
    if value is None and default is not None:
        return default
    if not isinstance(value, bool):
        raise error(f"{field} must be a boolean")
    return value


def int_field(
    value: object,
    field: str,
    *,
    minimum: int | None = 1,
    maximum: int | None = 10_000,
    error: type[Exception] = ValueError,
) -> int:
    """``value`` as an integer within ``minimum``..``maximum`` (either may be
    None for no bound); ``error`` names ``field`` otherwise."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise error(f"{field} must be an integer")
    if minimum is not None and maximum is not None and not minimum <= value <= maximum:
        raise error(f"{field} must be between {minimum} and {maximum}")
    if minimum is not None and value < minimum:
        raise error(f"{field} must be at least {minimum}")
    if maximum is not None and value > maximum:
        raise error(f"{field} must be at most {maximum}")
    return value


def is_random_seed(value: object) -> bool:
    """Whether ``value`` is the :data:`RANDOM_SEED` token (any case, trimmed)."""
    return isinstance(value, str) and value.strip().casefold() == RANDOM_SEED


def seed_field(
    value: object,
    field: str,
    *,
    maximum: int,
    allow_random: bool = False,
    error: type[Exception] = ValueError,
) -> int:
    """``value`` as a seed from 0 to ``maximum`` (an all-ones bit mask): an
    integer or a string of decimal digits, or with ``allow_random`` the
    :data:`RANDOM_SEED` token, which draws one. ``error`` names ``field``
    otherwise."""
    if allow_random and is_random_seed(value):
        return secrets.randbits(maximum.bit_length())
    if isinstance(value, str) and value.strip().isdecimal():
        value = int(value.strip())
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= maximum:
        alternative = f" or {RANDOM_SEED!r}" if allow_random else ""
        raise error(f"{field} must be an unsigned {maximum.bit_length()}-bit integer{alternative}")
    return value


def identifier_field(
    value: object,
    field: str,
    maximum: int | None = None,
    *,
    error: type[Exception] = ValueError,
) -> str:
    """``value`` as an identifier: non-empty ASCII letters, digits, ``-`` and
    ``_``, at most ``maximum`` characters; ``error`` names ``field`` otherwise."""
    if (
        not isinstance(value, str)
        or not value
        or not value.isascii()
        or (maximum is not None and len(value) > maximum)
        or not all(character.isalnum() or character in "-_" for character in value)
    ):
        raise error(f"{field} is invalid")
    return value


def utc_now() -> str:
    """The current time as an ISO 8601 UTC timestamp, as stored records keep it."""
    return datetime.now(tz=timezone.utc).isoformat()


def reference_id_field(value: object, field: str, *, error: type[Exception]) -> str:
    """``value`` as an uploaded reference's ID (32 lowercase hex digits);
    ``error`` names ``field`` otherwise."""
    reference_id = text_field(value, field, 64, error=error)
    if not ID_RE.fullmatch(reference_id):
        raise error(f"{field} must be a valid reference ID")
    return reference_id
