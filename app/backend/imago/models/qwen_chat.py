"""The Qwen ChatML conversation shape every Qwen3-VL caller formats.

Kept free of torch and transformers so model contracts can build their
templates without loading the encoder.
"""

from __future__ import annotations

VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PAD = "<|image_pad|>"
#: One image's place in a conversation; the encoder expands its pad to the
#: image's tokens.
IMAGE_SLOT = f"{VISION_START}{IMAGE_PAD}{VISION_END}"
#: The ``<|im_start|>`` token id.
IM_START = 151644


def chat_conversation(
    user: str,
    *,
    system: str | None = None,
    images: int = 0,
    generation_prompt: bool = True,
) -> str:
    """One ChatML exchange: an optional system turn, the user turn (``images``
    image slots, then ``user``) and, with ``generation_prompt``, the opened
    assistant turn."""
    if images < 0:
        raise ValueError("image count must not be negative")
    text = "" if system is None else f"<|im_start|>system\n{system}<|im_end|>\n"
    text += f"<|im_start|>user\n{IMAGE_SLOT * images}{user}<|im_end|>\n"
    if generation_prompt:
        text += "<|im_start|>assistant\n"
    return text


def _literal(text: str) -> str:
    return text.replace("{", "{{").replace("}", "}}")


def chat_template(
    *,
    system: str | None = None,
    images: int = 0,
    user_prefix: str = "",
    generation_prompt: bool = True,
) -> str:
    """:func:`chat_conversation` as a ``str.format`` template whose one
    ``{}`` slot takes the user's text after ``user_prefix``; braces in
    ``system`` and ``user_prefix`` are kept literally."""
    return chat_conversation(
        _literal(user_prefix) + "{}",
        system=None if system is None else _literal(system),
        images=images,
        generation_prompt=generation_prompt,
    )
