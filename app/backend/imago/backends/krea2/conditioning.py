"""Krea 2 text conditioning on its Qwen3-VL 4B encoder.

Krea 2 reads the outputs of :data:`TEXT_DECODER_LAYERS` stacked per token,
without the system turn and the ``<|im_start|>user\\n`` header, flattened to
``(B, seq, layers * hidden)``. It reads ``(concept:weight)`` negatives by
moving each weighted token's outputs from a content-free reference toward
(or past) its own.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from ..base import model_grad_mode
from ...models.qwen_chat import IM_START, IMAGE_PAD
from ...negative_prompt import TokenWeight, map_token_weights, parse_weighted_negative_prompt
from ..krea2_contract import PROMPT_TEMPLATE, TEXT_DECODER_LAYERS

if TYPE_CHECKING:
    # Imported where used: the encoder module loads transformers.
    from ...models.text_encoder import Qwen3VLTextEncoder

TOKEN_USER = 872
TOKEN_NEWLINE = 198


def template_end(tokens: Sequence[int]) -> int:
    """The index of the first token after the system turn and the user
    header, which Krea 2's conditioning drops."""
    end = -1
    count_im_start = 0
    for i, tok in enumerate(tokens):
        if tok == IM_START and count_im_start < 2:
            end = i
            count_im_start += 1
    if len(tokens) > (end + 3):
        if tokens[end + 1] == TOKEN_USER and tokens[end + 2] == TOKEN_NEWLINE:
            end += 3
    return end


def flatten_conditioning(stacked: Tensor, end: int) -> Tensor:
    """``(B, seq, layers, hidden)`` from token ``end`` on, as ``(B, seq, layers * hidden)``."""
    stacked = stacked[:, end:]
    b, seq, n, h = stacked.shape
    return stacked.reshape(b, seq, n * h)


def apply_token_magnitudes(
    stacked: Tensor,
    neutral: Tensor | None,
    token_weights: tuple[TokenWeight, ...],
) -> Tensor:
    """Move each weighted token from ``neutral`` toward ``stacked`` by its magnitude."""
    weighted = [item for item in token_weights if not math.isclose(abs(item.weight), 1.0)]
    if not weighted:
        return stacked
    if neutral is None or neutral.shape != stacked.shape:
        raise ValueError("neutral conditioning must match weighted conditioning")
    indices = torch.tensor([item.index for item in weighted], device=stacked.device, dtype=torch.long)
    magnitudes = torch.tensor(
        [abs(item.weight) for item in weighted], device=stacked.device, dtype=stacked.dtype,
    ).view(1, -1, 1, 1)
    changed = stacked.clone()
    reference = neutral.index_select(1, indices)
    current = stacked.index_select(1, indices)
    changed[:, indices] = torch.lerp(reference, current, magnitudes)
    return changed


def format_prompt_template(template: str, prompt: str) -> tuple[str, int, str]:
    """``template`` with ``prompt`` in its last ``{}``: the conversation, the
    prompt's offset and the text after it."""
    prefix, marker, suffix = template.rpartition("{}")
    if not marker:
        raise ValueError("prompt template has no insertion marker")
    return prefix + prompt + suffix, len(prefix), suffix


def _stack(outputs: Sequence[Tensor]) -> Tensor:
    return torch.stack(tuple(outputs), dim=2)


@model_grad_mode()
def encode(
    encoder: Qwen3VLTextEncoder,
    prompt: str,
    template: str = PROMPT_TEMPLATE,
    *,
    images: Sequence[Tensor] = (),
    grounding_px: int = 0,
    reference_keys: tuple[str, ...] | None = None,
    weighted: bool = False,
) -> Tensor:
    """``prompt`` in the chat ``template`` (one ``{}`` slot; ``images`` fill
    its image slots) as Krea 2 conditioning ``(1, seq, layers * hidden)``.
    ``weighted`` reads ``(concept:weight)`` negative syntax."""
    parsed = parse_weighted_negative_prompt(prompt) if weighted else None
    if parsed is None or not parsed.spans:
        result = encoder.layer_outputs(
            template.format(prompt), TEXT_DECODER_LAYERS,
            images=images, grounding_px=grounding_px, reference_keys=reference_keys,
        )
        return flatten_conditioning(_stack(result.outputs), template_end(result.tokens))

    conversation, _, suffix = format_prompt_template(template, parsed.text)
    if IMAGE_PAD in suffix:
        raise ValueError("weighted prompts must follow the template's image slots")
    result = encoder.layer_outputs(
        conversation, TEXT_DECODER_LAYERS,
        images=images, grounding_px=grounding_px, reference_keys=reference_keys,
        neutral=any(not math.isclose(abs(span.weight), 1.0) for span in parsed.spans),
    )
    end = template_end(result.tokens)
    token_weights = map_token_weights(
        encoder.tokenizer,
        result.conversation,
        parsed,
        len(result.conversation) - len(suffix) - len(parsed.text),
    )
    if any(item.index < end for item in token_weights):
        raise ValueError("weighted negative concept mapped into the stripped chat prefix")
    stacked = apply_token_magnitudes(
        _stack(result.outputs),
        None if result.neutral is None else _stack(result.neutral),
        token_weights,
    )
    return flatten_conditioning(stacked, end)
