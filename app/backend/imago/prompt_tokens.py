"""``{{token}}`` placeholders in prompts, as workflow templates and Chat
Edit instructions write them."""

from __future__ import annotations

import re
from collections.abc import Mapping

_CONDITIONAL_BLOCK = re.compile(r"\{\{#([a-z][a-z0-9_]{0,31})\}\}(.*?)\{\{/\1\}\}", re.DOTALL)
_PLACEHOLDER = re.compile(r"\{\{\s*([a-z][a-z0-9_]{0,31})\s*\}\}")


def render_prompt_tokens(text: str, tokens: Mapping[str, str]) -> str:
    """Resolve ``{{#token}}...{{/token}}`` blocks (kept when ``token`` is
    bound to text) and ``{{token}}`` placeholders; an unbound placeholder
    stays as written. Spaces left by omitted clauses collapse."""
    rendered = _CONDITIONAL_BLOCK.sub(lambda match: match.group(2) if tokens.get(match.group(1)) else "", text)
    rendered = _PLACEHOLDER.sub(lambda match: tokens.get(match.group(1), match.group(0)), rendered)
    rendered = re.sub(r"[ \t]{2,}", " ", rendered)
    rendered = re.sub(r"\s+([,.;:])", r"\1", rendered)
    return rendered.strip()
