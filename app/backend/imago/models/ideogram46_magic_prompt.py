"""Ideogram 4.6 Magic Prompt expansion using Qwen3-VL-8B + Magic Prompt LoRA.

Implements the exact two-stage text-to-image (brief -> JSON caption) and
single-stage multimodal edit (reference images -> ``instruction_caption`` JSON)
protocol that ``qwen3vl_8b_ideogram_4.6_magic_prompt_lora_bf16.safetensors``
was trained with.

The LoRA is applied temporarily via forward hooks during generation only; the
resulting minified JSON string is then encoded by the base Qwen3-VL-8B encoder
with the LoRA detached.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch import Tensor

# System prompts the Ideogram 4.6 Magic Prompt LoRA was trained with, verbatim.
MAGIC_PROMPT_T2I_BRIEF = (
    'You receive short prompts and expand them into structured image-generation '
    'briefs. Output raw JSON only — no fences, no preamble:\n\n'
    '{\n'
    '  "aspect_ratio": "<W:H>",\n'
    '  "prompt": "<YAML-style structured brief, multi-line string>"\n'
    '}\n\n'
    '`aspect_ratio` uses colon notation (`1:1`, `16:9`, `9:16`, `4:5`, `3:2`, '
    'etc.); never `"auto"`. The `prompt` value is one YAML-style string with '
    'these sections in order, joined by `\\n`:\n\n'
    '```\n'
    'medium: <photograph | illustration | 3D render | graphic design>\n'
    'scene: <one sentence — setting, atmosphere, mood>\n'
    'elements:\n'
    '  - <subject 1 with key modifiers>\n'
    '  - <subject 2 ...>\n'
    'text:\n'
    '  - text: \'<exact characters>\'\n'
    '    position: \'<placement>\'\n'
    'description: <prose visual treatment — composition, palette, lighting, materials>\n'
    '```\n\n'
    '`scene`, `elements`, `position` and `description` are always English; only '
    '`text:` entry strings follow the brief\'s language and script. Use `text: []` '
    'only when the scene genuinely has none.'
)

MAGIC_PROMPT_T2I_CAPTION = (
    'You are a v4 JSON composer for image generation. Given a brief and an aspect '
    'ratio, emit a single bare minified JSON object with these top-level fields '
    'in this order:\n\n'
    '{\n'
    '  "aspect_ratio": "<W:H>",\n'
    '  "high_level_description": "...",\n'
    '  "compositional_deconstruction": {\n'
    '    "background": "...",\n'
    '    "elements": [{"type": "obj"|"text", "text": "..."?, "desc": "..."}]\n'
    '  }\n'
    '}\n\n'
    'JSON only — no fences, no extra keys, no bbox field. If the input aspect '
    'ratio is a specific `X:Y`, echo it. If it is `auto`, pick one for the brief '
    '(default `1:1` when nothing argues for a specific frame; never emit `"auto"`). '
    '`background` is the scene shell plus atmospheric and ground-surface context; '
    'distinct subjects, products, signs, props, and figures live in `elements`. '
    'Single subject = single element. On-object text is its own `text` element. '
    'Translate, don\'t elaborate.'
)

MAGIC_PROMPT_EDIT = (
    'You are an image editing instruction assistant. Given one or more reference '
    'images — the\n'
    'first is the image being edited — their aspect ratios, and a user\'s edit '
    'request, generate\n'
    'the edit specification as a single JSON object. Emit "target_canvas" first, '
    'as one aspect\n'
    'ratio string "W:H": two positive integers reduced to lowest terms, with width '
    'divided by\n'
    'height between 1/6 and 6 inclusive. The user turn lists each reference\'s '
    'ratio in that form;\n'
    'when the canvas is a reference\'s shape, copy that reference\'s listed ratio '
    'exactly, and only\n'
    'clamp it to 1:6 or 6:1 if it lies outside the range; do not round it or '
    'replace it\n'
    'with a more familiar ratio. Choose a ratio yourself only when the\n'
    'requested shape comes from no reference. Then emit "instruction_caption" '
    'containing a\n'
    'high_level_instruction string and four lists: content_change_instructions,\n'
    'content_that_stay_the_same, style_change_instructions, and '
    'style_that_stay_the_same. Each\n'
    'list element gives a type and a description. Never emit a bounding box or any '
    'coordinate\n'
    'field; state position in words. Describe only the edit the request asks for; '
    'you cannot see\n'
    'the edited result.\n'
)

# Canonical key orders matching Ideogram 4.6's DiT caption training format.
ELEMENT_KEYS: tuple[str, ...] = ("type", "text", "desc", "color_palette")
INSTRUCTION_KEYS: tuple[str, ...] = (
    "high_level_instruction",
    "content_change_instructions",
    "content_that_stay_the_same",
    "style_change_instructions",
    "style_that_stay_the_same",
)

DEFAULT_MAX_NEW_TOKENS = 2048
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_K = 20
DEFAULT_TOP_P = 0.8


def magic_prompt_aspect_ratio(width: int, height: int) -> str:
    """Return ``width:height`` reduced to lowest terms, clamped to ``1:6..6:1``."""
    if width <= 0 or height <= 0:
        raise ValueError(f"aspect ratio dimensions must be positive (got {width}x{height})")
    if width > 6 * height:
        return "6:1"
    if height > 6 * width:
        return "1:6"
    divisor = math.gcd(width, height)
    return f"{width // divisor}:{height // divisor}"


def prepare_magic_prompt_reference(image: Tensor) -> Tensor:
    """Shrink references > 1024 px on the long side and re-encode JPEG quality 90.

    Matches the exact reference preprocessing used during Magic Prompt LoRA
    training. Input and output are BHWC float tensors in ``[0, 1]``.
    """
    if image.ndim != 4 or image.shape[0] < 1 or image.shape[-1] < 3:
        raise ValueError("Magic Prompt reference must be a BHWC RGB tensor")
    single = image[:1, :, :, :3]
    if max(single.shape[1], single.shape[2]) <= 1024:
        return single
    rgb_u8 = single[0].mul(255).round().clamp(0, 255).to(torch.uint8).cpu().numpy()
    pil = Image.fromarray(rgb_u8)
    pil.thumbnail((1024, 1024))
    buffer = BytesIO()
    pil.save(buffer, format="JPEG", quality=90)
    buffer.seek(0)
    decoded = np.array(Image.open(buffer).convert("RGB"))
    return torch.from_numpy(decoded).float().div(255.0).unsqueeze(0)


def extract_first_json_object(text: str) -> dict[str, Any] | None:
    """Extract the top-level JSON object from model output text.

    Decodes strictly from the first outermost ``{`` so a truncated outer JSON
    object is rejected instead of silently returning an arbitrary nested dict.
    """
    stripped = text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        stripped = "\n".join(lines).strip()
    start = stripped.find("{")
    if start < 0:
        return None
    try:
        obj, _ = json.JSONDecoder().raw_decode(stripped, start)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


_BRIEF_REQUIRED_KEYS: tuple[str, ...] = (
    "medium:",
    "scene:",
    "elements:",
    "description:",
)


def is_magic_prompt_brief(prompt: str) -> bool:
    """Return True if ``prompt`` is already a Stage-1 YAML-style Magic Prompt brief."""
    lines = [line.lstrip() for line in prompt.strip().splitlines()]
    if not lines or not lines[0].startswith("medium:"):
        return False
    return all(any(line.startswith(key) for line in lines) for key in _BRIEF_REQUIRED_KEYS)


def is_magic_prompt_caption(prompt: str) -> bool:
    """Return True if ``prompt`` is already an Ideogram 4.6 structured JSON caption."""
    stripped = prompt.strip()
    if not (stripped.startswith("{") and stripped.endswith("}")):
        return False
    try:
        parsed = json.loads(stripped)
    except json.JSONDecodeError:
        return False
    if not isinstance(parsed, dict):
        return False
    return (
        "high_level_description" in parsed
        or "compositional_deconstruction" in parsed
        or "instruction_caption" in parsed
    )


def _normalize_t2i_caption(caption: dict[str, Any]) -> dict[str, Any]:
    hld = caption.get("high_level_description")
    if not isinstance(hld, str) or not hld.strip():
        raise ValueError(
            "Magic Prompt T2I caption response is missing non-empty 'high_level_description'"
        )
    cleaned = dict(caption)
    cleaned.pop("aspect_ratio", None)
    composition = cleaned.get("compositional_deconstruction")
    if composition is not None and not isinstance(composition, dict):
        raise ValueError(
            "Magic Prompt T2I caption 'compositional_deconstruction' must be a JSON object"
        )
    if isinstance(composition, dict) and isinstance(composition.get("elements"), list):
        composition = dict(composition)
        normalized_elements = []
        for entry in composition["elements"]:
            if not isinstance(entry, dict):
                continue
            ordered_keys = list(dict.fromkeys([*ELEMENT_KEYS, *entry.keys()]))
            normalized_elements.append(
                {k: entry[k] for k in ordered_keys if k in entry and k != "bbox"}
            )
        composition["elements"] = normalized_elements
        cleaned["compositional_deconstruction"] = composition
    return cleaned


def _normalize_edit_caption(payload: dict[str, Any]) -> dict[str, Any]:
    instruction = payload.get("instruction_caption")
    if not isinstance(instruction, dict):
        raise ValueError(
            "Magic Prompt edit response is missing 'instruction_caption' object"
        )
    normalized: dict[str, Any] = {}
    for key in INSTRUCTION_KEYS:
        if key not in instruction:
            continue
        value = instruction[key]
        if isinstance(value, list):
            normalized[key] = [
                {field: entry[field] for field in ("type", "desc") if field in entry}
                for entry in value
                if isinstance(entry, dict)
            ]
        else:
            normalized[key] = value
    return {"instruction_caption": normalized}


def expand_magic_prompt(
    text_encoder: Any,
    lora_path: str | Path,
    prompt: str,
    *,
    width: int | None = None,
    height: int | None = None,
    references: Sequence[Tensor] = (),
    seed: int = 0,
    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
    temperature: float = DEFAULT_TEMPERATURE,
    top_k: int = DEFAULT_TOP_K,
    top_p: float = DEFAULT_TOP_P,
) -> str:
    """Expand a user prompt into the minified JSON caption Ideogram 4.6 expects.

    If ``prompt`` is already a structured Ideogram 4.6 JSON caption, returns it
    unchanged without invoking the LoRA.
    """
    if not prompt or not prompt.strip():
        return prompt
    if is_magic_prompt_caption(prompt):
        return prompt.strip()

    refs = [ref[:1, :, :, :3] for ref in references]
    has_refs = len(refs) > 0

    def _generate_json(
        system_prompt: str,
        user_text: str,
        images: Sequence[Tensor],
    ) -> dict[str, Any]:
        raw = text_encoder.generate_chat(
            user_text,
            system_prompt=system_prompt,
            images=images,
            grounding_px=0,
            max_new_tokens=max_new_tokens,
            seed=seed,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=1.0,
        )
        parsed = extract_first_json_object(raw)
        if parsed is None:
            raise ValueError(
                "Magic Prompt returned no valid JSON; try another seed or higher "
                f"max_new_tokens: {raw[:500]}"
            )
        return parsed

    with text_encoder.temporary_lora_adapters(lora_path, include_visual=has_refs):
        if has_refs:
            ratios = "\n".join(
                f"  image {idx}: {magic_prompt_aspect_ratio(int(im.shape[2]), int(im.shape[1]))}"
                for idx, im in enumerate(refs, start=1)
            )
            prepared_refs = [prepare_magic_prompt_reference(im) for im in refs]
            out = _generate_json(
                MAGIC_PROMPT_EDIT,
                f"REFERENCE IMAGE ASPECT RATIOS:\n{ratios}\n\nUSER PROMPT:\n{prompt}",
                prepared_refs,
            )
            caption = _normalize_edit_caption(out)
        else:
            ratio = (
                "auto"
                if width is None or height is None
                else magic_prompt_aspect_ratio(int(width), int(height))
            )
            if is_magic_prompt_brief(prompt):
                brief = prompt.strip()
            else:
                brief_obj = _generate_json(
                    MAGIC_PROMPT_T2I_BRIEF,
                    f"Aspect ratio: {ratio}\nPrompt: {prompt}",
                    (),
                )
                brief = brief_obj.get("prompt")
                if not isinstance(brief, str) or not brief.strip():
                    raise ValueError(
                        f"Magic Prompt brief stage returned no 'prompt' string: {brief_obj!r}"
                    )
            caption_raw = _generate_json(
                MAGIC_PROMPT_T2I_CAPTION,
                f"Aspect ratio: {ratio}\nPrompt: {brief}",
                (),
            )
            caption = _normalize_t2i_caption(caption_raw)

    return json.dumps(caption, ensure_ascii=False, separators=(",", ":"))
