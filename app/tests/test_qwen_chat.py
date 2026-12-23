"""The shared Qwen ChatML builder reproduces every family's template exactly."""

from __future__ import annotations

import pytest

from imago.backends import ideogram46, qwen_image
from imago.backends.krea2_contract import IDENTITY_EDIT_SYSTEM_PROMPT, PROMPT_TEMPLATE
from imago.backends.krea2_pipeline import edit_template, style_reference_template
from imago.models.qwen_chat import IMAGE_SLOT, chat_conversation, chat_template
from imago.models.text_encoder import image_analysis_template

SLOT = "<|vision_start|><|image_pad|><|vision_end|>"
KREA2_SYSTEM = (
    "Describe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:"
)


def _chat(system: str, user: str) -> str:
    """The templates as each family wrote them before the shared builder."""
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    )


def test_every_template_is_the_literal_chat_string():
    assert IMAGE_SLOT == SLOT
    assert PROMPT_TEMPLATE == _chat(KREA2_SYSTEM, "{}")
    assert edit_template(1) == _chat(IDENTITY_EDIT_SYSTEM_PROMPT, SLOT + "{}")
    assert edit_template(2, " Keep the face. ") == _chat("Keep the face.", SLOT * 2 + "{}")
    assert style_reference_template(1) == _chat(KREA2_SYSTEM, f"Picture 1: {SLOT}" + "{}")
    assert style_reference_template(2) == _chat(
        KREA2_SYSTEM, f"Picture 1: {SLOT}Picture 2: {SLOT}" + "{}",
    )
    assert image_analysis_template(3, " Describe. ") == _chat("Describe.", SLOT * 3 + "{}")
    assert qwen_image.PROMPT_TEMPLATE == _chat("Comprehend and analyze the provided prompt.", "{}")
    assert qwen_image.prompt_template(0) == qwen_image.PROMPT_TEMPLATE
    assert qwen_image.prompt_template(2) == _chat(
        "Comprehend and analyze the provided prompt.", f"<image1>{SLOT} <image2>{SLOT}" + "{}",
    )
    assert ideogram46.prompt_text("a poster") == "<|im_start|>user\na poster<|im_end|>\n<|im_start|>assistant\n"
    assert ideogram46.prompt_text("a poster", add_generation_prompt=False) == (
        "<|im_start|>user\na poster<|im_end|>\n"
    )
    assert chat_conversation("theme", system="Expand.", images=1) == _chat("Expand.", SLOT + "theme")


def test_templates_keep_braces_in_their_fixed_text():
    template = chat_template(system="Use {curly} words.", user_prefix="{x} ")
    assert template.format("a fox") == _chat("Use {curly} words.", "{x} a fox")
    assert edit_template(1, "Keep {this}.").format("p") == _chat("Keep {this}.", SLOT + "p")
    with pytest.raises(ValueError):
        chat_conversation("user", images=-1)
