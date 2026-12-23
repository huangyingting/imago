"""Weighted negative-prompt parsing and exact token mapping."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence


_NEGATIVE_WEIGHT = re.compile(
    r"(?<!\\)\("
    r"(?P<text>(?:\\.|[^()])*?):\s*"
    r"(?P<weight>-(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*\)"
)
_POSITIVE_WEIGHT = re.compile(
    r"(?<!\\)\("
    r"(?P<text>(?:\\.|[^()])*?):\s*"
    r"(?P<weight>\+?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)"
    r"\s*\)"
)


@dataclass(frozen=True)
class WeightedSpan:
    """One weighted phrase in cleaned negative-prompt text."""

    start: int
    end: int
    weight: float
    precedence: int = field(default=0, compare=False, repr=False)


@dataclass(frozen=True)
class ParsedPrompt:
    """Negative-prompt text with weighted syntax removed."""

    text: str
    spans: tuple[WeightedSpan, ...] = ()


@dataclass(frozen=True)
class TokenWeight:
    """A full-sequence token index and its conditioning magnitude."""

    index: int
    weight: float


def parse_weighted_negative_prompt(prompt: str) -> ParsedPrompt:
    """Remove ``(concept:weight)`` syntax and retain positive magnitudes."""
    if not isinstance(prompt, str):
        raise TypeError("prompt must be a string")

    pieces: list[str] = []
    spans: list[WeightedSpan] = []
    source_end = 0
    output_length = 0
    for match in _top_level_matches(prompt, _POSITIVE_WEIGHT):
        prefix = prompt[source_end : match.start()]
        phrase = match.group("text")
        if not phrase.strip():
            raise ValueError("weighted negative concept must not be empty")
        weight = float(match.group("weight"))
        if not math.isfinite(weight) or not 0 < weight <= 8:
            raise ValueError(
                "negative-prompt weights must be greater than 0 and at most 8"
            )

        pieces.extend((prefix, phrase))
        output_length += len(prefix)
        phrase_start = len(phrase) - len(phrase.lstrip())
        phrase_end = len(phrase.rstrip())
        spans.append(
            WeightedSpan(
                start=output_length + phrase_start,
                end=output_length + phrase_end,
                weight=weight,
            )
        )
        output_length += len(phrase)
        source_end = match.end()

    if not spans:
        return ParsedPrompt(prompt)
    pieces.append(prompt[source_end:])
    return ParsedPrompt("".join(pieces), tuple(spans))


def has_weighted_concepts(prompt: str) -> bool:
    """Whether ``prompt`` uses ``(concept:weight)`` syntax (any sign)."""
    return any(
        True
        for pattern in (_POSITIVE_WEIGHT, _NEGATIVE_WEIGHT)
        for _match in _top_level_matches(prompt, pattern)
    )


def validate_negative_prompt(prompt: str) -> None:
    """Validate comma-delimited plain or positively weighted concepts."""
    if tuple(_top_level_matches(prompt, _NEGATIVE_WEIGHT)):
        raise ValueError(
            "negative-prompt uses positive weights such as (concept:1.5)"
        )
    for match in re.finditer(r"[^,;，；\n]+", prompt):
        raw = match.group().strip()
        if not raw:
            continue
        parsed = parse_weighted_negative_prompt(raw)
        if not parsed.spans:
            continue
        if len(parsed.spans) != 1:
            raise ValueError(
                "each weighted negative concept must use one weight"
            )
        span = parsed.spans[0]
        leading = len(parsed.text) - len(parsed.text.lstrip())
        trailing = len(parsed.text.rstrip())
        if span.start != leading or span.end != trailing:
            raise ValueError(
                "weight must wrap the complete negative concept"
            )


def _top_level_matches(
    prompt: str,
    pattern: re.Pattern[str],
):
    depth = 0
    index = 0
    while index < len(prompt):
        character = prompt[index]
        if character == "\\":
            index += 2
            continue
        if character == "(":
            if depth == 0:
                match = pattern.match(prompt, index)
                if match is not None:
                    yield match
                    index = match.end()
                    continue
            depth += 1
        elif character == ")" and depth:
            depth -= 1
        index += 1


def map_token_weights(
    tokenizer: Any,
    conversation: str,
    tokens: Sequence[int],
    parsed: ParsedPrompt,
    prompt_start: int,
) -> tuple[TokenWeight, ...]:
    """Map weighted spans using the exact production conversation."""
    if not parsed.spans:
        return ()
    if prompt_start < 0 or conversation[prompt_start:].find(parsed.text) != 0:
        raise ValueError("cleaned prompt is not at the supplied conversation offset")

    encoded = tokenizer(
        conversation,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )
    fast_tokens = encoded["input_ids"]
    if list(fast_tokens) != list(tokens):
        raise RuntimeError(
            "fast and production Qwen tokenizers disagree on the prompt"
        )
    offsets = encoded["offset_mapping"]
    mapped: dict[int, tuple[float, int]] = {}
    for span in parsed.spans:
        start = prompt_start + span.start
        end = prompt_start + span.end
        matched = False
        for index, (token_start, token_end) in enumerate(offsets):
            if token_end <= token_start:
                continue
            if token_end > start and token_start < end:
                previous = mapped.get(index)
                matched = True
                if previous is not None:
                    previous_weight, previous_precedence = previous
                    if span.precedence < previous_precedence:
                        continue
                    if (
                        span.precedence == previous_precedence
                        and previous_weight != span.weight
                    ):
                        raise ValueError(
                            "overlapping weighted phrases assign conflicting token weights"
                        )
                mapped[index] = (span.weight, span.precedence)
        if not matched:
            phrase = parsed.text[span.start : span.end]
            raise ValueError(
                f"weighted negative concept did not map to a token: {phrase!r}"
            )

    return tuple(
        TokenWeight(index=index, weight=value[0])
        for index, value in sorted(mapped.items())
    )
