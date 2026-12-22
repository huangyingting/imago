"""Krea 2 text conditioning: Qwen3-VL-4B with a 12-layer hidden-state tap.

* prompt is wrapped in the Krea2 chat template (system + user, no ``<think>`` block),
* hidden states ``[2, 5, 8, ..., 35]`` are stacked (12 layers),
* the ``<|im_start|>system ... <|im_start|>user\\n`` prefix is stripped,
* the stack is flattened to ``(B, seq, 12*2560)`` which is what the DiT consumes.

Both ``model.language_model.*`` and compact ``model.*`` checkpoint key layouts
are supported, including embedded ``.comfy_quant`` scale metadata.
"""

from __future__ import annotations

import os
import re
import math
import threading
from collections import OrderedDict
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file
# Imported from its submodule: resolving names through the lazy top-level
# ``transformers`` module raced with other threads importing it at startup.
from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer

from ..negative_prompt import (
    TokenWeight,
    map_token_weights,
    parse_weighted_negative_prompt,
)
from ..prompting import EXPANSION_SYSTEM_PROMPT
from ..image_ops import fit_area_pixels

TOKENIZER_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "qwen_tokenizer")

KREA2_TAP_LAYERS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)

KREA2_TEMPLATE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)

IDENTITY_EDIT_SYSTEM_PROMPT = (
    "Focus exclusively on the reference person's stable facial identity features: "
    "facial structure and proportions, face shape, eyes, eyebrows, nose, lips, "
    "jawline, skin tone, and distinctive facial details. Ignore expression, gaze, "
    "hairstyle, hair color, hair accessories, makeup, jewelry, pose, body, clothing, "
    "background, lighting, camera angle, and composition. Follow the user's generation "
    "prompt for everything except facial identity."
)
IMAGE_ANALYSIS_SYSTEM_PROMPT = (
    "You are an extremely conservative severe-anatomy detector. Flag an image only "
    "when one clearly identifiable person or humanlike figure has one of these "
    "visible defects: more than two arms connected to the same torso, more than two "
    "legs connected to the same torso, or more than one head connected to the same "
    "body; or an entire arm or leg is unmistakably absent. A missing limb is proven "
    "only when the complete shoulder or hip and the full expected limb region are "
    "inside the frame, unobstructed, and show an obvious stump, abrupt anatomical "
    "termination, or exposed attachment point with no limb. Also flag an isolated "
    "human head only when the complete head and surrounding area are visible, there is "
    "clearly no neck or body connection, and it cannot belong to a cropped or obscured "
    "person. Finally, flag a major external organ only when a continuous skin connection "
    "clearly proves it grows from a grossly impossible body region, such as external "
    "genitalia attached to the chest, upper abdomen, arm, or leg instead of the pelvis, "
    "or a complete face growing from the torso. The person's torso, pelvis, organ, and "
    "point of origin must all be unobstructed. Specifically, flag a penis only when its "
    "visible root continuously emerges from a clearly non-groin location such as the "
    "chest, upper abdomen, arm, knee, or outer thigh. A penis whose root is hidden by "
    "legs, clothing, pose, or another person's overlapping body must pass. First "
    "separate every "
    "person by head and torso, especially in crowded or "
    "overlapping scenes. Count a limb only when its continuous physical attachment from "
    "shoulder or hip to that same torso is clearly visible; proximity, overlap, or a "
    "floating hand or foot is not evidence. Do not flag multiple normal people whose "
    "bodies overlap. Never infer a missing limb merely because it is not visible: a "
    "limb behind the body, outside the frame, covered by clothing, or obscured by "
    "another person or object must pass. Do not flag unusual poses, bent joints, hands, "
    "fingers, feet, ordinary facial details, normal genital shape, body shape, "
    "perspective, blur, clothing, or any other issue. Another person's overlapping "
    "anatomy, a print, tattoo, reflection, statue, prop, or unclear origin must pass. "
    "If attachment, ownership, or visibility is ambiguous, always pass. Return exactly "
    "'RESULT: PASS' unless an allowed severe defect is proven. For a proven defect, "
    "return 'RESULT: FLAG', then "
    "'SEVERE ANATOMY:' and one concise bullet stating the person location, exact "
    "extra-part count and same-body attachment, or the visible stump/termination that "
    "proves an entire limb is absent, or the unobstructed impossible connection or "
    "detachment. Return no other text."
)
ANATOMY_VERIFICATION_SYSTEM_PROMPT = (
    "You are a skeptical false-positive reviewer for severe anatomy detection. "
    "Review only the candidate finding supplied by the user; do not search for new "
    "issues. Your job is to disprove the candidate whenever overlap, occlusion, "
    "cropping, pose, perspective, clothing, another person's body, or uncertain "
    "ownership could explain it. Confirm extra limbs or heads only when every counted "
    "part has a continuous visible attachment to the same unobstructed torso or body. "
    "Confirm a missing limb only when the full attachment region and expected limb area "
    "are visible and an unmistakable stump or abrupt termination is present. Confirm a "
    "detached head only when the complete head and surrounding area prove there is no "
    "neck or body. Confirm a displaced penis only when the same person's torso, pelvis, "
    "penis, and continuous root are all visible and the root unmistakably emerges from "
    "a non-groin region; reject when bodies overlap or the root is hidden. A plausible "
    "alternative explanation requires rejection. Return exactly 'VERIFICATION: "
    "CONFIRMED' only when the candidate is proven beyond reasonable visual ambiguity. "
    "Otherwise return exactly 'VERIFICATION: REJECTED'. Return no other text."
)
#: Head-to-body proportion check.
#:
#: The conservative detector above cannot see this defect class: asked directly,
#: and even told an error was present, the model reports normal proportions and
#: will confabulate an unrelated finding rather than locate it. A short forced
#: binary judgement on one view does surface it, so this prompt is deliberately
#: narrow and is only trustworthy as a unanimous vote across several views --
#: see ``imago.anatomy_review.review_head_match``.
HEAD_MATCH_SYSTEM_PROMPT = (
    "You are a meticulous anatomy proofreader for AI-generated images. "
    "Describe only anatomical structure and proportion, never clothing or "
    "sexual content. Answer in at most 40 words."
)

#: System prompt for the thigh census in ``imago.anatomy_review``.
#:
#: The census asks for a bare digit, so this prompt exists to keep the reply
#: free of the prose the other checks want, and to hold the model's attention
#: on structure rather than on the scene.
LIMB_CENSUS_SYSTEM_PROMPT = (
    "You are a careful observer of human anatomy in photographs. "
    "Answer only about bodies: how many limbs there are and which body each "
    "one is attached to. Never mention clothing, identity, or sexual content. "
    "Obey the answer format exactly and add nothing else."
)
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PAD = "<|image_pad|>"

IM_START = 151644
TOKEN_USER = 872
TOKEN_NEWLINE = 198

# Qwen/Qwen3-VL-4B-Instruct config.json
QWEN3VL_4B_CONFIG = {
    "architectures": ["Qwen3VLForConditionalGeneration"],
    "image_token_id": 151655,
    "model_type": "qwen3_vl",
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 2560,
        "initializer_range": 0.02,
        "intermediate_size": 9728,
        "max_position_embeddings": 262144,
        "model_type": "qwen3_vl_text",
        "num_attention_heads": 32,
        "num_hidden_layers": 36,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_scaling": {"mrope_interleaved": True, "mrope_section": [24, 20, 20], "rope_type": "default"},
        "rope_theta": 5000000,
        "tie_word_embeddings": True,
        "use_cache": False,
        "vocab_size": 151936,
    },
    "tie_word_embeddings": True,
    "video_token_id": 151656,
    "vision_config": {
        "deepstack_visual_indexes": [5, 11, 17],
        "depth": 24,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1024,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4096,
        "model_type": "qwen3_vl",
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 2560,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
    "vision_end_token_id": 151653,
    "vision_start_token_id": 151652,
}


QWEN_IMAGE21_SYSTEM_PROMPT = "Comprehend and analyze the provided prompt."
QWEN_IMAGE21_TEMPLATE = (
    f"<|im_start|>system\n{QWEN_IMAGE21_SYSTEM_PROMPT}<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)

IDEOGRAM46_TAP_LAYERS: tuple[int, ...] = (
    0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35,
)
IDEOGRAM46_MAX_TEXT_TOKENS = 2048


def ideogram46_prompt_text(prompt: str, *, add_generation_prompt: bool = True) -> str:
    """Format a user prompt with Qwen3-VL chat markers for Ideogram 4.6.

    Text-to-image uses ``add_generation_prompt=True`` (trailing assistant turn
    opener); reference-image editing uses ``add_generation_prompt=False``.
    """
    text = f"<|im_start|>user\n{prompt}<|im_end|>\n"
    if add_generation_prompt:
        text += "<|im_start|>assistant\n"
    return text

# Qwen/Qwen3-VL-8B-Instruct config.json
QWEN3VL_8B_CONFIG = {
    "architectures": ["Qwen3VLForConditionalGeneration"],
    "image_token_id": 151655,
    "model_type": "qwen3_vl",
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": 151643,
        "eos_token_id": 151645,
        "head_dim": 128,
        "hidden_act": "silu",
        "hidden_size": 4096,
        "initializer_range": 0.02,
        "intermediate_size": 12288,
        "max_position_embeddings": 262144,
        "model_type": "qwen3_vl_text",
        "num_attention_heads": 32,
        "num_hidden_layers": 36,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-06,
        "rope_scaling": {"mrope_interleaved": True, "mrope_section": [24, 20, 20], "rope_type": "default"},
        "rope_theta": 5000000,
        "tie_word_embeddings": False,
        "use_cache": False,
        "vocab_size": 151936,
    },
    "tie_word_embeddings": False,
    "video_token_id": 151656,
    "vision_config": {
        "deepstack_visual_indexes": [8, 16, 24],
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4304,
        "model_type": "qwen3_vl",
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 4096,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
    "vision_end_token_id": 151653,
    "vision_start_token_id": 151652,
}


#: Loader name of the shared Qwen3-VL 8B encoder: backends that load it
#: through :func:`load_qwen3vl_8b` share one copy (see ``imago.components``).
QWEN3VL_8B_LOADER = "qwen3-vl-8b"


def load_qwen3vl_8b(
    checkpoint: str | Path, *, device: str, dtype: torch.dtype,
    fp8_backend: str, int8_backend: str,
) -> Qwen3VLTextEncoder:
    """The Qwen3-VL 8B encoder as every backend that conditions on it loads it."""
    return Qwen3VLTextEncoder(
        str(checkpoint),
        device=device,
        dtype=dtype,
        keep_loaded=True,
        fp8_backend=fp8_backend,
        int8_backend=int8_backend,
        model_config=QWEN3VL_8B_CONFIG,
    )


def qwen_image21_template(image_count: int) -> str:
    """Build the Qwen-Image-2.1 chat template with ``<image1>...<imageN>`` slots."""
    if image_count <= 0:
        return QWEN_IMAGE21_TEMPLATE
    refs = " ".join(
        f"<image{index}>{VISION_START}{IMAGE_PAD}{VISION_END}"
        for index in range(1, image_count + 1)
    )
    return QWEN_IMAGE21_TEMPLATE.replace("{}", refs + "{}", 1)


def krea2_edit_template(image_count: int, system_prompt: str = "") -> str:
    """Build the grounded edit chat template."""
    if image_count < 1:
        raise ValueError("grounded edit conditioning requires at least one image")
    system = system_prompt.strip() or IDENTITY_EDIT_SYSTEM_PROMPT
    vision = f"{VISION_START}{IMAGE_PAD}{VISION_END}" * image_count
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{vision}"
        "{}<|im_end|>\n<|im_start|>assistant\n"
    )


#: Pixel budget for each image the vision tower reads.
VLM_MAX_PIXELS = 384 * 384


def krea2_style_reference_template(image_count: int) -> str:
    """Build the Ostris style-reference prompt inside Krea's T2I template."""
    if not 1 <= image_count <= 2:
        raise ValueError("style reference requires one or two images")
    vision = "".join(
        f"Picture {index}: {VISION_START}{IMAGE_PAD}{VISION_END}"
        for index in range(1, image_count + 1)
    )
    return KREA2_TEMPLATE.format(vision + "{}")


def image_analysis_template(image_count: int, system_prompt: str = "") -> str:
    """Build a Qwen3-VL image-analysis chat template."""
    if image_count < 1:
        raise ValueError("image analysis requires at least one image")
    system = system_prompt.strip() or IMAGE_ANALYSIS_SYSTEM_PROMPT
    vision = f"{VISION_START}{IMAGE_PAD}{VISION_END}" * image_count
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{vision}"
        "{}<|im_end|>\n<|im_start|>assistant\n"
    )


@dataclass(frozen=True)
class _MultimodalPrompt:
    conversation: str
    tokens: list[int]
    input_ids: torch.Tensor
    inputs_embeds: torch.Tensor
    attention_mask: torch.Tensor | None
    position_ids: torch.Tensor
    visual_positions: torch.Tensor
    deepstack_visual_embeds: list[torch.Tensor]
    next_position: int


def prepare_grounding_image(
    image: torch.Tensor,
    grounding_px: int = 768,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Prepare one BHWC image for Qwen3-VL grounding."""
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] < 3:
        raise ValueError("each grounding reference must be one BHWC RGB image")
    samples = image[..., :3].movedim(-1, 1).float()
    height, width = samples.shape[-2:]
    if grounding_px and max(height, width) > grounding_px:
        scale = grounding_px / max(height, width)
        samples = F.interpolate(
            samples,
            size=(round(height * scale), round(width * scale)),
            mode="area",
        )
        height, width = samples.shape[-2:]

    patch_size = 16
    temporal_patch_size = 2
    merge_size = 2
    factor = patch_size * merge_size
    min_pixels = 3136
    max_pixels = 12845056
    resized_height = round(height / factor) * factor
    resized_width = round(width / factor) * factor
    if resized_height * resized_width > max_pixels:
        scale = math.sqrt((height * width) / max_pixels)
        resized_height = max(
            factor,
            math.floor(height / scale / factor) * factor,
        )
        resized_width = max(
            factor,
            math.floor(width / scale / factor) * factor,
        )
    elif resized_height * resized_width < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        resized_height = math.ceil(height * scale / factor) * factor
        resized_width = math.ceil(width * scale / factor) * factor

    samples = F.interpolate(
        samples,
        size=(resized_height, resized_width),
        mode="bilinear",
        align_corners=False,
    )[0]
    samples = samples * 2.0 - 1.0
    grid_height = resized_height // patch_size
    grid_width = resized_width // patch_size
    grid = torch.tensor(
        [[1, grid_height, grid_width]],
        dtype=torch.long,
        device="cpu",
    )

    patches = samples.unsqueeze(0).repeat(temporal_patch_size, 1, 1, 1)
    patches = patches.reshape(
        1,
        temporal_patch_size,
        3,
        grid_height // merge_size,
        merge_size,
        patch_size,
        grid_width // merge_size,
        merge_size,
        patch_size,
    )
    patches = patches.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    patches = patches.reshape(
        grid_height * grid_width,
        3 * temporal_patch_size * patch_size * patch_size,
    )
    return patches, grid


def multimodal_position_ids(
    input_ids: torch.Tensor,
    image_grids: Sequence[torch.Tensor],
    image_token_id: int,
    spatial_merge_size: int = 2,
) -> torch.Tensor:
    """Build Qwen3-VL 3-axis MRoPE positions for one multimodal prompt."""
    if input_ids.ndim != 2 or input_ids.shape[0] != 1:
        raise ValueError("grounded conditioning currently supports one prompt")
    tokens = input_ids[0]
    parts: list[torch.Tensor] = []
    start = 0
    for grid in image_grids:
        matches = torch.nonzero(
            tokens[start:] == image_token_id,
            as_tuple=True,
        )[0]
        if matches.numel() == 0:
            raise ValueError("grounded prompt is missing an image token span")
        image_start = start + int(matches[0])
        time, height, width = (
            int(grid[0, 0]),
            int(grid[0, 1]) // spatial_merge_size,
            int(grid[0, 2]) // spatial_merge_size,
        )
        image_length = time * height * width
        if not torch.all(
            tokens[image_start : image_start + image_length] == image_token_id
        ):
            raise ValueError("grounded prompt image-token count does not match its grid")

        offset = int(parts[-1].max()) + 1 if parts else 0
        text_length = image_start - start
        if text_length:
            parts.append(
                torch.arange(
                    text_length,
                    device=tokens.device,
                    dtype=torch.long,
                ).view(1, -1).expand(3, -1)
                + offset
            )
            offset += text_length
        time_ids = (
            torch.arange(time, device=tokens.device)
            .view(-1, 1)
            .expand(-1, height * width)
            .flatten()
        )
        height_ids = (
            torch.arange(height, device=tokens.device)
            .view(1, -1, 1)
            .expand(time, -1, width)
            .flatten()
        )
        width_ids = (
            torch.arange(width, device=tokens.device)
            .view(1, 1, -1)
            .expand(time, height, -1)
            .flatten()
        )
        parts.append(
            torch.stack([time_ids, height_ids, width_ids]).long() + offset
        )
        start = image_start + image_length

    offset = int(parts[-1].max()) + 1 if parts else 0
    if start < tokens.numel():
        parts.append(
            torch.arange(
                tokens.numel() - start,
                device=tokens.device,
                dtype=torch.long,
            ).view(1, -1).expand(3, -1)
            + offset
        )
    positions = torch.cat(parts, dim=1)
    if positions.shape[1] != input_ids.shape[1]:
        raise ValueError("grounded position IDs do not cover the full prompt")
    return positions.unsqueeze(1)


class Qwen3VLTextEncoder(torch.nn.Module):
    def __init__(self, checkpoint: str, device="cuda", dtype=torch.bfloat16,
                 tap_layers=KREA2_TAP_LAYERS, keep_loaded: bool = True,
                 fp8_backend: str = "auto", int8_backend: str = "auto",
                 model_config: dict | None = None):
        super().__init__()
        from transformers import Qwen3VLConfig, Qwen3VLTextModel

        self.tap_layers = tuple(tap_layers)
        self.device = torch.device(device)
        self.dtype = dtype
        self.tokenizer = Qwen2Tokenizer.from_pretrained(TOKENIZER_DIR)
        self._offset_tokenizer = None
        self.lm_head = None
        self._lm_head_lock = threading.Lock()
        self.checkpoint = checkpoint
        self._fp8_backend = fp8_backend
        self._int8_backend = int8_backend
        self.config = Qwen3VLConfig(**(model_config or QWEN3VL_4B_CONFIG))
        self._visual = None
        self._visual_on_device = False
        self._visual_lock = threading.Lock()
        self._visual_features: OrderedDict[tuple, tuple] = OrderedDict()
        self._visual_features_lock = threading.Lock()

        with torch.device("meta"):
            model = Qwen3VLTextModel(self.config.text_config)
        model = model.to(dtype)

        from .. import loaders
        from ..marlin import (
            MarlinFP8Linear,
            ScaledFP8Embedding,
            convert_fp8_linears,
            dequantize_fp8_weight,
        )
        from ..native_fp8 import NativeFP8Linear, convert_native_fp8_linears
        from ..quantization import (
            FLOAT8_DTYPES,
            parse_quantized_checkpoint,
            try_reserve_conversion,
        )
        from ..int8 import (
            convert_int8_linears,
            dequantize_int8_convrot,
            resolve_int8_backend,
        )

        checkpoint_state = parse_quantized_checkpoint(
            loaders.attach_checkpoint_metadata(checkpoint, load_file(checkpoint)),
            label="Qwen",
            allow_mixed=True,
        )
        prefix = (
            "model.language_model."
            if any(
                key.startswith("model.language_model.")
                for key in checkpoint_state.state
            )
            else "model."
            if any(key.startswith("model.") for key in checkpoint_state.state)
            else ""
        )
        expected_keys = set(model.state_dict())
        checkpoint_state = checkpoint_state.select_prefix(
            prefix,
            expected_keys,
            label="Qwen",
        )
        text_sd = checkpoint_state.state
        text_int8_specs = checkpoint_state.int8_specs
        text_scales = checkpoint_state.fp8_scales
        uses_float8 = checkpoint_state.kind == "fp8"
        converted_bytes = checkpoint_state.converted_nbytes(dtype)
        selected_int8_backend = (
            resolve_int8_backend(int8_backend, self.device, dtype)
            if text_int8_specs
            else None
        )
        native_auto = (
            uses_float8
            and fp8_backend == "auto"
            and loaders._resolve_weight_only_fp8_backend(
                fp8_backend,
                self.device,
                dtype,
                converted_bytes,
                available_bytes=0,
            )
            == "native"
        )
        reservation = (
            try_reserve_conversion(self.device, converted_bytes)
            if (
                (
                    selected_int8_backend == "convert"
                    and int8_backend == "auto"
                )
                or (
                    uses_float8
                    and fp8_backend == "auto"
                    and not native_auto
                )
            )
            else None
        )
        self._conversion_reservation = reservation
        if text_int8_specs:
            assert selected_int8_backend is not None
            backend = selected_int8_backend
        else:
            backend = (
                "convert"
                if reservation is not None
                else loaders._resolve_weight_only_fp8_backend(
                    fp8_backend,
                    self.device,
                    dtype,
                    converted_bytes,
                    available_bytes=0 if fp8_backend == "auto" else None,
                )
                if uses_float8
                else "convert"
            )
        converted = {}
        for key, value in text_sd.items():
            if key in text_int8_specs and backend == "convert":
                converted[key] = dequantize_int8_convrot(
                    value,
                    text_int8_specs[key],
                    dtype,
                    self.device,
                )
            elif key in text_int8_specs:
                converted[key] = value.to(self.device)
            elif (
                value.dtype in FLOAT8_DTYPES
                and backend in {"native", "marlin"}
            ):
                converted[key] = value.to(self.device)
            elif value.dtype in FLOAT8_DTYPES:
                converted[key] = dequantize_fp8_weight(
                    value,
                    text_scales.get(key),
                    dtype,
                )
            else:
                converted[key] = value.to(
                    device=(
                        self.device
                        if backend in {"native", "marlin"} or text_int8_specs
                        else "cpu"
                    ),
                    dtype=dtype,
                )
        model.requires_grad_(False)
        missing, unexpected = model.load_state_dict(
            converted,
            strict=False,
            assign=True,
        )
        missing = [m for m in missing if "rotary_emb.inv_freq" not in m]
        if missing or unexpected:
            raise RuntimeError(f"text encoder weight mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        del checkpoint_state, text_sd, converted

        if text_int8_specs and backend == "kernel":
            converted_count = convert_int8_linears(
                model,
                text_int8_specs,
                dtype,
            )
            if not converted_count:
                raise RuntimeError(
                    "INT8 ConvRot selected but no compatible Qwen linear "
                    "layers were found"
                )
            self._on_device = True
        elif backend in {"native", "marlin"}:
            embedding = model.embed_tokens
            embedding_scale = text_scales.get("embed_tokens.weight")
            if embedding.weight.dtype in FLOAT8_DTYPES:
                if getattr(self.config.text_config, "tie_word_embeddings", True):
                    linear_type = (
                        NativeFP8Linear if backend == "native" else MarlinFP8Linear
                    )
                    self.lm_head = linear_type.from_weight(
                        embedding.weight,
                        dtype,
                        weight_scale=embedding_scale,
                    )
                model.embed_tokens = ScaledFP8Embedding(
                    embedding.weight,
                    embedding_scale,
                    dtype,
                )
            conversion = (
                convert_native_fp8_linears(model, dtype, text_scales)
                if backend == "native"
                else convert_fp8_linears(model, dtype, text_scales)
            )
            if (
                conversion.converted == 0
                and not (
                    backend == "native"
                    and (
                        conversion.skipped
                        or isinstance(self.lm_head, NativeFP8Linear)
                    )
                )
            ):
                raise RuntimeError(
                    f"{backend} FP8 selected but no compatible Qwen linear "
                    "layers were found"
                )
            self._on_device = True
        else:
            model = model.to(dtype=dtype)
            self._on_device = bool(text_int8_specs)
        # Non-persistent RoPE buffers stay on meta after assign loading.
        model.rotary_emb = type(model.rotary_emb)(self.config.text_config)
        if backend in {"native", "marlin"} or text_int8_specs:
            model.rotary_emb.to(self.device)
        meta = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
        if meta:
            raise RuntimeError(f"text encoder tensors left on meta device: {meta[:5]}")

        self.model = model.eval().requires_grad_(False)
        self.keep_loaded = keep_loaded
        if text_int8_specs and reservation is not None:
            reservation.release()
            self._conversion_reservation = None

    def _load_visual(self):
        if self._visual is not None:
            return self._visual
        with self._visual_lock:
            if self._visual is not None:
                return self._visual
            from transformers.models.qwen3_vl.modeling_qwen3_vl import (
                Qwen3VLVisionModel,
            )

            from ..loaders import attach_checkpoint_metadata
            from ..quantization import parse_quantized_checkpoint

            with torch.device("meta"):
                visual = Qwen3VLVisionModel(self.config.vision_config)
            visual = visual.to(self.dtype)
            expected_keys = set(visual.state_dict())
            with safe_open(self.checkpoint, framework="pt", device="cpu") as handle:
                all_keys = tuple(handle.keys())
                visual_prefix = (
                    "model.visual."
                    if any(key.startswith("model.visual.") for key in all_keys)
                    else "visual."
                )
                visual_raw = {
                    key: handle.get_tensor(key)
                    for key in all_keys
                    if key.startswith(visual_prefix)
                }
            checkpoint = parse_quantized_checkpoint(
                attach_checkpoint_metadata(self.checkpoint, visual_raw),
                label="Qwen",
                allow_mixed=True,
            ).select_prefix(
                visual_prefix,
                expected_keys,
                label="Qwen vision tower",
            )
            if checkpoint.kind != "compute":
                raise ValueError(
                    "grounded editing currently requires compute-dtype Qwen "
                    "vision weights"
                )
            converted = {
                key: value.to(dtype=self.dtype)
                for key, value in checkpoint.state.items()
            }
            missing, unexpected = visual.load_state_dict(
                converted,
                strict=False,
                assign=True,
            )
            if missing or unexpected:
                raise RuntimeError(
                    "Qwen vision weight mismatch: "
                    f"missing={missing[:5]} unexpected={unexpected[:5]}"
                )
            if hasattr(visual, "rotary_emb"):
                visual.rotary_emb = type(visual.rotary_emb)(self.config.vision_config)
            elif hasattr(visual, "rotary_pos_emb"):
                head_dim = (
                    self.config.vision_config.hidden_size
                    // self.config.vision_config.num_heads
                )
                visual.rotary_pos_emb = type(visual.rotary_pos_emb)(
                    head_dim // 2
                )
            meta = [
                name
                for name, tensor in (
                    list(visual.named_parameters())
                    + list(visual.named_buffers())
                )
                if tensor.is_meta
            ]
            if meta:
                raise RuntimeError(
                    f"Qwen vision tensors left on meta device: {meta[:5]}"
                )
            self._visual = visual.eval().requires_grad_(False)
            return self._visual

    def _ensure_lm_head(self):
        """Lazily load an untied ``lm_head.weight`` from the checkpoint when required."""
        lm_head = getattr(self, "lm_head", None)
        if lm_head is not None:
            return lm_head
        config = getattr(self, "config", None)
        text_config = getattr(config, "text_config", None) if config is not None else None
        if getattr(text_config, "tie_word_embeddings", True):
            return None
        with self._lm_head_lock:
            if self.lm_head is not None:
                return self.lm_head
            from ..int8 import dequantize_int8_convrot
            from ..loaders import attach_checkpoint_metadata
            from ..marlin import dequantize_fp8_weight
            from ..quantization import FLOAT8_DTYPES, parse_quantized_checkpoint

            with safe_open(self.checkpoint, framework="pt", device="cpu") as handle:
                all_keys = tuple(handle.keys())
                head_prefix = (
                    "lm_head."
                    if any(key.startswith("lm_head.") for key in all_keys)
                    else "model.lm_head."
                    if any(key.startswith("model.lm_head.") for key in all_keys)
                    else None
                )
                if head_prefix is None:
                    raise RuntimeError(
                        "Qwen3-VL checkpoint uses untied embeddings but has no "
                        f"lm_head.weight tensor: {self.checkpoint}"
                    )
                head_raw = {
                    key: handle.get_tensor(key)
                    for key in all_keys
                    if key.startswith(head_prefix)
                }
            parsed = parse_quantized_checkpoint(
                attach_checkpoint_metadata(self.checkpoint, head_raw),
                label="Qwen",
                allow_mixed=True,
            )
            weight_key = f"{head_prefix}weight"
            if weight_key not in parsed.state:
                raise RuntimeError(
                    f"Qwen3-VL checkpoint is missing {weight_key}: {self.checkpoint}"
                )
            raw_weight = parsed.state[weight_key]
            target_device = self.device if self._on_device else torch.device("cpu")
            if weight_key in parsed.int8_specs:
                weight = dequantize_int8_convrot(
                    raw_weight,
                    parsed.int8_specs[weight_key],
                    self.dtype,
                    self.device,
                ).to(device=target_device, dtype=self.dtype)
            elif raw_weight.dtype in FLOAT8_DTYPES:
                weight = dequantize_fp8_weight(
                    raw_weight,
                    parsed.fp8_scales.get(weight_key),
                    self.dtype,
                ).to(device=target_device, dtype=self.dtype)
            else:
                weight = raw_weight.to(device=target_device, dtype=self.dtype)
            out_features, in_features = weight.shape
            with torch.device("meta"):
                head = torch.nn.Linear(in_features, out_features, bias=False)
            head.weight = torch.nn.Parameter(weight, requires_grad=False)
            self.lm_head = head.eval().requires_grad_(False)
            return self.lm_head

    @contextmanager
    def temporary_lora_adapters(
        self,
        lora_path: str | Path,
        *,
        include_visual: bool = False,
    ) -> Iterator[int]:
        """Temporarily attach rank-decomposed LoRA forward hooks without mutating weights.

        Works uniformly across BF16 ``nn.Linear``, INT8 ConvRot, and FP8 linears
        and always detaches every hook on exit so base encoding stays bit-exact.
        """
        raw = load_file(str(lora_path))
        pairs: dict[str, dict[str, torch.Tensor]] = {}
        for key, tensor in raw.items():
            if key.endswith(".lora_A.weight"):
                pairs.setdefault(key[: -len(".lora_A.weight")], {})["a"] = tensor
            elif key.endswith(".lora_down.weight"):
                pairs.setdefault(key[: -len(".lora_down.weight")], {})["a"] = tensor
            elif key.endswith(".lora_B.weight"):
                pairs.setdefault(key[: -len(".lora_B.weight")], {})["b"] = tensor
            elif key.endswith(".lora_up.weight"):
                pairs.setdefault(key[: -len(".lora_up.weight")], {})["b"] = tensor
            elif key.endswith(".alpha"):
                pairs.setdefault(key[: -len(".alpha")], {})["alpha"] = tensor

        text_prefixes = (
            "text_encoders.transformer.model.",
            "model.language_model.",
            "language_model.",
            "model.",
        )
        visual_prefixes = (
            "text_encoders.transformer.visual.",
            "model.visual.",
            "visual.",
        )

        visual = self._load_visual() if include_visual else None
        self.to_device()

        def _make_hook(lora_a: torch.Tensor, lora_b: torch.Tensor, scale: float):
            def _hook(_module, inputs, output):
                x = inputs[0]
                delta = F.linear(F.linear(x.to(lora_a.dtype), lora_a), lora_b)
                if scale != 1.0:
                    delta = delta * scale
                return output + delta.to(output.dtype)

            return _hook

        handles: list[torch.utils.hooks.RemovableHandle] = []
        hook_tensors: list[torch.Tensor] = []
        try:
            for base_key, entry in pairs.items():
                if "a" not in entry or "b" not in entry:
                    continue
                target_root = None
                subpath = None
                for prefix in visual_prefixes:
                    if base_key.startswith(prefix):
                        if not include_visual or visual is None:
                            target_root = None
                            subpath = ""
                            break
                        target_root = visual
                        subpath = base_key[len(prefix) :]
                        break
                if subpath is None:
                    for prefix in text_prefixes:
                        if base_key.startswith(prefix):
                            target_root = self.model
                            subpath = base_key[len(prefix) :]
                            break
                if target_root is None or not subpath:
                    continue
                try:
                    module = target_root.get_submodule(subpath)
                except AttributeError:
                    continue
                lora_a = entry["a"]
                lora_b = entry["b"]
                if lora_a.ndim != 2 or lora_b.ndim != 2 or lora_a.shape[0] != lora_b.shape[1]:
                    raise ValueError(
                        f"invalid LoRA shapes for {base_key}: "
                        f"A={tuple(lora_a.shape)}, B={tuple(lora_b.shape)}"
                    )
                rank = float(lora_a.shape[0])
                alpha = entry.get("alpha")
                scale = float(alpha.item()) / rank if alpha is not None else 1.0
                a_dev = lora_a.to(device=self.device, dtype=self.dtype)
                b_dev = lora_b.to(device=self.device, dtype=self.dtype)
                hook_tensors.extend((a_dev, b_dev))
                handles.append(module.register_forward_hook(_make_hook(a_dev, b_dev, scale)))

            if not handles:
                raise ValueError(
                    f"LoRA {lora_path!s} matched zero Qwen3-VL target modules"
                )
            yield len(handles)
        finally:
            for handle in handles:
                handle.remove()
            handles.clear()
            hook_tensors.clear()
            raw.clear()
            if self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()

    def to_device(self):
        if not self._on_device:
            try:
                self.model.to(self.device)
                if (lm_head := getattr(self, "lm_head", None)) is not None:
                    lm_head.to(self.device)
                self._on_device = True
            finally:
                reservation = getattr(
                    self,
                    "_conversion_reservation",
                    None,
                )
                if reservation is not None:
                    reservation.release()
                    self._conversion_reservation = None
        visual = getattr(self, "_visual", None)
        if visual is not None and not getattr(
            self,
            "_visual_on_device",
            False,
        ):
            visual.to(self.device)
            self._visual_on_device = True

    def offload(self):
        if self._on_device and not self.keep_loaded:
            self.model.to("cpu")
            if (lm_head := getattr(self, "lm_head", None)) is not None:
                lm_head.to("cpu")
            torch.cuda.empty_cache()
            self._on_device = False
        if (
            getattr(self, "_visual", None) is not None
            and getattr(self, "_visual_on_device", False)
            and not self.keep_loaded
        ):
            self._visual.to("cpu")
            self._visual_on_device = False
        if not self.keep_loaded:
            with self._visual_features_lock:
                self._visual_features.clear()

    def tokenize(self, prompt: str) -> list[int]:
        return self.tokenizer(KREA2_TEMPLATE.format(prompt), add_special_tokens=False)["input_ids"]

    @property
    def offset_tokenizer(self):
        if self._offset_tokenizer is None:
            # The tokenizers-backed class provides offset mappings.
            self._offset_tokenizer = Qwen2Tokenizer.from_pretrained(
                TOKENIZER_DIR
            )
        return self._offset_tokenizer

    @staticmethod
    def _template_end(tokens: list[int]) -> int:
        """Encode text and remove the fixed chat-template prefix."""
        template_end = -1
        count_im_start = 0
        for i, tok in enumerate(tokens):
            if tok == IM_START and count_im_start < 2:
                template_end = i
                count_im_start += 1
        if len(tokens) > (template_end + 3):
            if tokens[template_end + 1] == TOKEN_USER and tokens[template_end + 2] == TOKEN_NEWLINE:
                template_end += 3
        return template_end

    @torch.no_grad()
    def encode(self, prompt: str) -> torch.Tensor:
        """Returns conditioning of shape (1, seq, len(tap_layers) * hidden_size)."""
        self.to_device()
        tokens = self.tokenize(prompt)
        try:
            stacked = self._encode_text_tokens(tokens)
            return self._flatten_conditioning(
                stacked,
                self._template_end(tokens),
            )
        finally:
            self.offload()

    @torch.no_grad()
    def encode_weighted(self, prompt: str) -> torch.Tensor:
        """Encode CFG text with ``(concept:weight)`` token magnitudes."""
        parsed = parse_weighted_negative_prompt(prompt)
        if not parsed.spans:
            return self.encode(prompt)
        conversation, prompt_start, _ = self._format_prompt_template(
            KREA2_TEMPLATE,
            parsed.text,
        )
        tokens = self.tokenizer(
            conversation,
            add_special_tokens=False,
        )["input_ids"]
        template_end = self._template_end(tokens)
        token_weights = self._token_weights(
            conversation,
            tokens,
            parsed,
            prompt_start,
        )
        if any(item.index < template_end for item in token_weights):
            raise ValueError(
                "weighted negative concept mapped into the stripped chat prefix"
            )

        self.to_device()
        try:
            stacked = self._encode_text_tokens(tokens)
            neutral = None
            if any(not math.isclose(abs(item.weight), 1.0) for item in token_weights):
                pad = self.tokenizer.pad_token_id
                if pad is None:
                    pad = self.config.text_config.bos_token_id
                neutral = self._encode_text_tokens([pad] * len(tokens))
            stacked = self._apply_token_magnitudes(
                stacked,
                neutral,
                token_weights,
            )
            return self._flatten_conditioning(stacked, template_end)
        finally:
            self.offload()

    def _encode_text_tokens(self, tokens: list[int]) -> torch.Tensor:
        input_ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
        out = self.model(
            input_ids=input_ids,
            # Omitting this mask changes real BF16 Qwen conditioning.
            attention_mask=torch.ones_like(input_ids),
            output_hidden_states=True,
            use_cache=False,
        )
        stacked = torch.stack([out.hidden_states[i] for i in self.tap_layers], dim=2)  # (B, seq, n, dim)
        del out
        return stacked

    @staticmethod
    def _flatten_conditioning(
        stacked: torch.Tensor,
        template_end: int,
    ) -> torch.Tensor:
        stacked = stacked[:, template_end:]
        b, seq, n, h = stacked.shape
        return stacked.reshape(b, seq, n * h)

    @staticmethod
    def _apply_token_magnitudes(
        stacked: torch.Tensor,
        neutral: torch.Tensor | None,
        token_weights: tuple[TokenWeight, ...],
    ) -> torch.Tensor:
        weighted = [
            item
            for item in token_weights
            if not math.isclose(abs(item.weight), 1.0)
        ]
        if not weighted:
            return stacked
        if neutral is None or neutral.shape != stacked.shape:
            raise ValueError(
                "neutral conditioning must match weighted conditioning"
            )
        indices = torch.tensor(
            [item.index for item in weighted],
            device=stacked.device,
            dtype=torch.long,
        )
        magnitudes = torch.tensor(
            [abs(item.weight) for item in weighted],
            device=stacked.device,
            dtype=stacked.dtype,
        ).view(1, -1, 1, 1)
        changed = stacked.clone()
        reference = neutral.index_select(1, indices)
        current = stacked.index_select(1, indices)
        changed[:, indices] = torch.lerp(reference, current, magnitudes)
        return changed

    @staticmethod
    def _format_prompt_template(
        template: str,
        prompt: str,
    ) -> tuple[str, int, str]:
        prefix, marker, suffix = template.rpartition("{}")
        if not marker:
            raise ValueError("prompt template has no insertion marker")
        return prefix + prompt + suffix, len(prefix), suffix

    def _token_weights(
        self,
        conversation: str,
        tokens: list[int],
        parsed,
        prompt_start: int,
    ) -> tuple[TokenWeight, ...]:
        return map_token_weights(
            self.offset_tokenizer,
            conversation,
            tokens,
            parsed,
            prompt_start,
        )

    def _reference_features(
        self,
        visual,
        image: torch.Tensor,
        grounding_px: int,
        reference_key: str | None,
    ):
        # The image shape is part of the key: callers may resize the same
        # source (e.g. Qwen edit resolution) and grounding_px=0 keeps that size.
        key = (reference_key, grounding_px, tuple(image.shape), str(self.device), self.dtype)
        if reference_key is not None:
            with self._visual_features_lock:
                cached = self._visual_features.get(key)
                if cached is not None:
                    self._visual_features.move_to_end(key)
                    return cached
        patches, grid = prepare_grounding_image(image, grounding_px)
        patches = patches.to(self.device, dtype=next(visual.parameters()).dtype)
        vis_out = visual(patches, grid_thw=grid.to(self.device))
        if hasattr(vis_out, "pooler_output") and hasattr(vis_out, "deepstack_features"):
            merged, deepstack = vis_out.pooler_output, vis_out.deepstack_features
        else:
            merged, deepstack = vis_out
        features = (merged, deepstack, grid)
        if reference_key is not None:
            def nbytes(entry):
                merged, deepstack, grid = entry
                return sum(
                    tensor.numel() * tensor.element_size()
                    for tensor in (merged, *deepstack, grid)
                )
            with self._visual_features_lock:
                self._visual_features[key] = features
                self._visual_features.move_to_end(key)
                size = sum(nbytes(entry) for entry in self._visual_features.values())
                while self._visual_features and (
                    len(self._visual_features) > 8 or size > 128 * 1024**2
                ):
                    _, removed = self._visual_features.popitem(last=False)
                    size -= nbytes(removed)
        return features

    def _prepare_multimodal_prompt(
        self,
        conversation: str,
        images: Sequence[torch.Tensor],
        grounding_px: int,
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> _MultimodalPrompt:
        if not images:
            raise ValueError("multimodal prompting requires at least one image")
        if conversation.count(IMAGE_PAD) != len(images):
            raise ValueError(
                "multimodal prompt must contain exactly one image slot per image"
            )
        if reference_keys is not None and len(reference_keys) != len(images):
            raise ValueError("reference keys must match the reference image count")

        visual = self._load_visual()
        self.to_device()
        image_features: list[torch.Tensor] = []
        image_grids: list[torch.Tensor] = []
        deepstack_features: list[list[torch.Tensor]] = []
        image_lengths: list[int] = []
        for index, image in enumerate(images):
            merged, deepstack, grid = self._reference_features(
                visual, image, grounding_px,
                reference_keys[index] if reference_keys is not None else None,
            )
            image_features.append(merged)
            image_grids.append(grid)
            deepstack_features.append(deepstack)
            image_lengths.append(
                int(grid.prod())
                // self.config.vision_config.spatial_merge_size**2
            )

        placeholder = "<|krea2_image_placeholder|>"
        for image_length in image_lengths:
            conversation = conversation.replace(
                IMAGE_PAD,
                placeholder * image_length,
                1,
            )
        conversation = conversation.replace(placeholder, IMAGE_PAD)
        tokens = self.tokenizer(
            conversation,
            add_special_tokens=False,
        )["input_ids"]
        cpu_ids = torch.tensor([tokens], dtype=torch.long, device="cpu")
        position_ids = multimodal_position_ids(
            cpu_ids,
            image_grids,
            self.config.image_token_id,
            self.config.vision_config.spatial_merge_size,
        )
        next_position = int(position_ids.max()) + 1
        input_ids = cpu_ids.to(self.device)
        image_mask = input_ids == self.config.image_token_id
        merged_features = torch.cat(image_features, dim=0).to(
            self.device,
            self.dtype,
        )
        if tokens.count(self.config.image_token_id) != merged_features.shape[0]:
            raise ValueError(
                "Qwen image features and image-token placeholders do not match"
            )

        inputs_embeds = self.model.embed_tokens(input_ids)
        inputs_embeds = inputs_embeds.masked_scatter(
            image_mask.unsqueeze(-1).expand_as(inputs_embeds),
            merged_features,
        )
        deepstack = [
            torch.cat(
                [features[index] for features in deepstack_features],
                dim=0,
            ).to(self.device, self.dtype)
            for index in range(len(deepstack_features[0]))
        ]
        # Without a mask Qwen treats repeated MRoPE positions as packed sequences.
        return _MultimodalPrompt(
            conversation=conversation,
            tokens=tokens,
            input_ids=input_ids,
            inputs_embeds=inputs_embeds,
            attention_mask=torch.ones_like(input_ids),
            position_ids=position_ids.to(self.device),
            visual_positions=image_mask,
            deepstack_visual_embeds=deepstack,
            next_position=next_position,
        )

    def _encode_multimodal_tokens(
        self,
        prepared: _MultimodalPrompt,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        output = self.model(
            input_ids=None,
            inputs_embeds=(
                prepared.inputs_embeds
                if inputs_embeds is None
                else inputs_embeds
            ),
            attention_mask=prepared.attention_mask,
            position_ids=prepared.position_ids,
            visual_pos_masks=prepared.visual_positions,
            deepstack_visual_embeds=prepared.deepstack_visual_embeds,
            output_hidden_states=True,
            use_cache=False,
        )
        stacked = torch.stack(
            [output.hidden_states[index] for index in self.tap_layers],
            dim=2,
        )
        del output
        return stacked

    @torch.no_grad()
    def encode_grounded(
        self,
        prompt: str,
        images: Sequence[torch.Tensor],
        grounding_px: int = 768,
        system_prompt: str = "",
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> torch.Tensor:
        """Encode an edit instruction together with one or two source images."""
        if not images:
            return self.encode(prompt)
        if len(images) > 2:
            raise ValueError("identity edit supports at most two reference images")

        template = krea2_edit_template(len(images), system_prompt)
        prepared = self._prepare_multimodal_prompt(
            template.format(prompt),
            images,
            grounding_px,
            reference_keys=reference_keys,
        )
        try:
            stacked = self._encode_multimodal_tokens(prepared)
            return self._flatten_conditioning(
                stacked,
                self._template_end(prepared.tokens),
            )
        finally:
            self.offload()

    @torch.no_grad()
    def encode_style_references(
        self,
        prompt: str,
        images: Sequence[torch.Tensor],
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> torch.Tensor:
        """Encode references with the protocol used by Ostris style LoRAs."""
        if not 1 <= len(images) <= 2:
            raise ValueError("style reference requires one or two images")
        fitted = [
            fit_area_pixels(image, VLM_MAX_PIXELS)
            for image in images
        ]
        prepared = self._prepare_multimodal_prompt(
            krea2_style_reference_template(len(fitted)).format(prompt),
            fitted,
            0,
            reference_keys=reference_keys,
        )
        try:
            stacked = self._encode_multimodal_tokens(prepared)
            return self._flatten_conditioning(
                stacked,
                self._template_end(prepared.tokens),
            )
        finally:
            self.offload()

    @torch.no_grad()
    def encode_qwen_image21(
        self,
        prompt: str,
        images: Sequence[torch.Tensor] = (),
        *,
        keep_vision: bool = False,
        reference_keys: tuple[str, ...] | None = None,
    ) -> tuple[torch.Tensor, list[int]]:
        """Encode Qwen-Image-2.1 prompt + optional reference images.

        Follows the Qwen-Image-2.1 text-encoder conditioning contract:
        * Uses the last decoder layer output BEFORE final RMSNorm.
        * Drops the system turn (everything before the second ``<|im_start|>``).
        * Drops ``<|image_pad|>`` vision spans and records their splice indices
          in ``image_slots`` so the DiT inserts reference VAE latents between
          ``<|vision_start|>`` and ``<|vision_end|>``.
        """
        effective_prompt = prompt if prompt else " "
        captured: list[torch.Tensor] = []

        def _capture_last_layer(_module, _inputs, output):
            hidden = output[0] if isinstance(output, tuple) else output
            captured.append(hidden)

        hook = self.model.layers[-1].register_forward_hook(_capture_last_layer)
        try:
            if not images:
                self.to_device()
                conversation = qwen_image21_template(0).format(effective_prompt)
                tokens = self.tokenizer(conversation, add_special_tokens=False)["input_ids"]
                input_ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
                self.model(
                    input_ids=input_ids,
                    attention_mask=torch.ones_like(input_ids),
                    use_cache=False,
                )
            else:
                conversation = qwen_image21_template(len(images)).format(effective_prompt)
                prepared = self._prepare_multimodal_prompt(
                    conversation,
                    images,
                    0,
                    reference_keys=reference_keys,
                )
                tokens = prepared.tokens
                self.model(
                    input_ids=None,
                    inputs_embeds=prepared.inputs_embeds,
                    attention_mask=prepared.attention_mask,
                    position_ids=prepared.position_ids,
                    visual_pos_masks=prepared.visual_positions,
                    deepstack_visual_embeds=prepared.deepstack_visual_embeds,
                    use_cache=False,
                )
            if not captured:
                raise RuntimeError("Qwen3-VL last decoder layer produced no output")
            out = captured[-1]
            im_starts = [i for i, tok in enumerate(tokens) if tok == IM_START]
            keep = torch.ones(out.shape[1], dtype=torch.bool)
            if len(im_starts) > 1:
                keep[: im_starts[1]] = False

            slots: list[int] = []
            if images and not keep_vision:
                image_token = self.config.image_token_id
                i = 0
                total = len(tokens)
                while i < total:
                    if tokens[i] == image_token:
                        start = i
                        while i < total and tokens[i] == image_token:
                            i += 1
                        keep[start:i] = False
                        slots.append(int(keep[:start].sum()))
                    else:
                        i += 1

            return out[:, keep.to(out.device)].contiguous(), slots
        finally:
            hook.remove()
            self.offload()

    @torch.no_grad()
    def encode_ideogram46(
        self,
        prompt: str,
        *,
        add_generation_prompt: bool = True,
    ) -> torch.Tensor:
        """Encode a prompt for Ideogram 4.6 by tapping 13 Qwen3-VL-8B decoder layers.

        Captures raw decoder-layer outputs (before the final RMSNorm) at
        ``IDEOGRAM46_TAP_LAYERS`` and interleaves them as ``(1, L, 4096 * 13)``
        in ``(B, L, hidden, layer)`` order matching ``ideogram-oss/ideogram4.6``.
        """
        conversation = ideogram46_prompt_text(
            prompt, add_generation_prompt=add_generation_prompt,
        )
        tokens = self.tokenizer(conversation, add_special_tokens=False)["input_ids"]
        if len(tokens) > IDEOGRAM46_MAX_TEXT_TOKENS:
            raise ValueError(
                f"Ideogram 4.6 prompt exceeds {IDEOGRAM46_MAX_TEXT_TOKENS} tokens "
                f"(got {len(tokens)})"
            )
        captured: dict[int, torch.Tensor] = {}
        hooks = []
        for idx in IDEOGRAM46_TAP_LAYERS:
            def _make_hook(layer_idx: int):
                def _hook(_module, _inputs, output):
                    hidden = output[0] if isinstance(output, tuple) else output
                    captured[layer_idx] = hidden
                return _hook
            hooks.append(self.model.layers[idx].register_forward_hook(_make_hook(idx)))
        try:
            self.to_device()
            input_ids = torch.tensor([tokens], dtype=torch.long, device=self.device)
            self.model(
                input_ids=input_ids,
                attention_mask=torch.ones_like(input_ids),
                use_cache=False,
            )
            if len(captured) != len(IDEOGRAM46_TAP_LAYERS):
                missing = [i for i in IDEOGRAM46_TAP_LAYERS if i not in captured]
                raise RuntimeError(
                    f"Qwen3-VL did not produce Ideogram 4.6 activations for layers {missing}"
                )
            stacked = torch.stack([captured[idx] for idx in IDEOGRAM46_TAP_LAYERS], dim=0)
            bsz, seq_len = stacked.shape[1], stacked.shape[2]
            return stacked.permute(1, 2, 3, 0).contiguous().view(bsz, seq_len, -1)
        finally:
            for hook in hooks:
                hook.remove()
            self.offload()

    @torch.no_grad()
    def encode_grounded_weighted(
        self,
        prompt: str,
        images: Sequence[torch.Tensor],
        grounding_px: int = 768,
        system_prompt: str = "",
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> torch.Tensor:
        """Encode grounded CFG text with positive token magnitudes."""
        if not images:
            return self.encode_weighted(prompt)
        if len(images) > 2:
            raise ValueError("identity edit supports at most two reference images")
        parsed = parse_weighted_negative_prompt(prompt)
        if not parsed.spans:
            return self.encode_grounded(
                prompt,
                images,
                grounding_px,
                system_prompt,
                reference_keys=reference_keys,
            )

        template = krea2_edit_template(len(images), system_prompt)
        conversation, _, suffix = self._format_prompt_template(
            template,
            parsed.text,
        )
        prepared = self._prepare_multimodal_prompt(
            conversation,
            images,
            grounding_px,
            reference_keys=reference_keys,
        )
        template_end = self._template_end(prepared.tokens)
        token_weights = self._token_weights(
            prepared.conversation,
            prepared.tokens,
            parsed,
            len(prepared.conversation) - len(suffix) - len(parsed.text),
        )
        if any(item.index < template_end for item in token_weights):
            raise ValueError(
                "weighted negative concept mapped into the stripped chat prefix"
            )

        try:
            stacked = self._encode_multimodal_tokens(prepared)
            neutral = None
            if any(not math.isclose(abs(item.weight), 1.0) for item in token_weights):
                pad = self.tokenizer.pad_token_id
                if pad is None:
                    pad = self.config.text_config.bos_token_id
                neutral_ids = torch.full_like(prepared.input_ids, pad)
                neutral_embeds = self.model.embed_tokens(neutral_ids)
                neutral_embeds = torch.where(
                    prepared.visual_positions.unsqueeze(-1),
                    prepared.inputs_embeds,
                    neutral_embeds,
                )
                neutral = self._encode_multimodal_tokens(prepared, neutral_embeds)
            stacked = self._apply_token_magnitudes(
                stacked,
                neutral,
                token_weights,
            )
            return self._flatten_conditioning(stacked, template_end)
        finally:
            self.offload()

    def _select_token(
        self,
        hidden: torch.Tensor,
        generated: list[int],
        generator: torch.Generator | None,
        temperature: float,
        top_k: int,
        top_p: float,
        repetition_penalty: float,
    ) -> torch.Tensor:
        lm_head = self._ensure_lm_head()
        logits = (
            lm_head(hidden)
            if lm_head is not None
            else F.linear(hidden, self.model.embed_tokens.weight)
        ).float()
        if generated and repetition_penalty != 1.0:
            previous = torch.tensor(
                sorted(set(generated)),
                device=self.device,
                dtype=torch.long,
            )
            scores = logits[:, previous]
            logits[:, previous] = torch.where(
                scores < 0,
                scores * repetition_penalty,
                scores / repetition_penalty,
            )
        if temperature == 0:
            return logits.argmax(dim=-1, keepdim=True)
        logits /= temperature
        if top_k > 0 and top_k < logits.shape[-1]:
            values, indices = torch.topk(logits, top_k, dim=-1)
        else:
            values, indices = torch.sort(logits, descending=True, dim=-1)
        probabilities = torch.softmax(values, dim=-1)
        if top_p < 1.0:
            cumulative = probabilities.cumsum(dim=-1)
            excluded = cumulative > top_p
            excluded[:, 1:] = excluded[:, :-1].clone()
            excluded[:, 0] = False
            probabilities.masked_fill_(excluded, 0)
            probabilities /= probabilities.sum(dim=-1, keepdim=True)
        selected = torch.multinomial(
            probabilities,
            1,
            generator=generator,
        )
        return indices.gather(-1, selected)

    @torch.inference_mode()
    def generate_chat(
        self,
        user_prompt: str,
        *,
        system_prompt: str,
        images: Sequence[torch.Tensor] = (),
        grounding_px: int = 0,
        max_new_tokens: int = 2048,
        seed: int = 0,
        temperature: float = 0.7,
        top_k: int = 20,
        top_p: float = 0.8,
        repetition_penalty: float = 1.0,
    ) -> str:
        """Autoregressively generate an assistant turn (text-only or multimodal).

        Does not read or populate ``_visual_features`` so callers running with
        temporary LoRA adapters never pollute base conditioning caches.
        """
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if top_k < 0:
            raise ValueError("top_k must be non-negative")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")

        self._ensure_lm_head()
        self.to_device()
        generator = (
            torch.Generator(device=self.device).manual_seed(int(seed) & 0xFFFFFFFFFFFFFFFF)
            if temperature > 0
            else None
        )
        eos_ids = {
            token_id
            for token_id in (
                self.tokenizer.eos_token_id,
                getattr(self.config.text_config, "eos_token_id", None),
                getattr(self.config.text_config, "bos_token_id", None),
            )
            if token_id is not None
        }
        generated: list[int] = []
        try:
            if images:
                vision = f"{VISION_START}{IMAGE_PAD}{VISION_END}" * len(images)
                conversation = (
                    f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
                    f"<|im_start|>user\n{vision}{user_prompt}<|im_end|>\n"
                    "<|im_start|>assistant\n"
                )
                prepared = self._prepare_multimodal_prompt(
                    conversation,
                    images,
                    grounding_px,
                    reference_keys=None,
                )
                output = self.model(
                    input_ids=None,
                    inputs_embeds=prepared.inputs_embeds,
                    attention_mask=prepared.attention_mask,
                    position_ids=prepared.position_ids,
                    visual_pos_masks=prepared.visual_positions,
                    deepstack_visual_embeds=prepared.deepstack_visual_embeds,
                    use_cache=True,
                )
                next_position = prepared.next_position
                for _ in range(max_new_tokens):
                    token = self._select_token(
                        output.last_hidden_state[:, -1],
                        generated,
                        generator,
                        temperature,
                        top_k,
                        top_p,
                        repetition_penalty,
                    )
                    token_id = int(token.item())
                    if token_id in eos_ids:
                        break
                    generated.append(token_id)
                    position = next_position + len(generated) - 1
                    output = self.model(
                        input_ids=token,
                        past_key_values=output.past_key_values,
                        position_ids=torch.full(
                            (3, 1, 1),
                            position,
                            dtype=torch.long,
                            device=self.device,
                        ),
                        use_cache=True,
                    )
            else:
                conversation = (
                    f"<|im_start|>system\n{system_prompt}<|im_end|>\n"
                    f"<|im_start|>user\n{user_prompt}<|im_end|>\n"
                    "<|im_start|>assistant\n"
                )
                input_ids = self.tokenizer(
                    conversation,
                    add_special_tokens=False,
                    return_tensors="pt",
                )["input_ids"].to(self.device)
                past_key_values = None
                for _ in range(max_new_tokens):
                    current_ids = input_ids if past_key_values is None else input_ids[:, -1:]
                    output = self.model(
                        input_ids=current_ids,
                        past_key_values=past_key_values,
                        use_cache=True,
                    )
                    past_key_values = output.past_key_values
                    token = self._select_token(
                        output.last_hidden_state[:, -1],
                        generated,
                        generator,
                        temperature,
                        top_k,
                        top_p,
                        repetition_penalty,
                    )
                    token_id = int(token.item())
                    if token_id in eos_ids:
                        break
                    generated.append(token_id)
                    input_ids = token
        finally:
            self.offload()

        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    @torch.inference_mode()
    def analyze_images(
        self,
        images: Sequence[torch.Tensor],
        prompt: str,
        *,
        grounding_px: int = 768,
        max_new_tokens: int = 384,
        seed: int = 0,
        temperature: float = 0.0,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.05,
        system_prompt: str = IMAGE_ANALYSIS_SYSTEM_PROMPT,
    ) -> str:
        """Flag only proven severe extra, missing, detached, or displaced anatomy."""
        if not images:
            raise ValueError("image analysis requires at least one image")
        if len(images) > 4:
            raise ValueError("image analysis supports at most four images")
        if not prompt.strip():
            raise ValueError("analysis prompt must not be empty")
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if temperature < 0:
            raise ValueError("temperature must be non-negative")
        if top_k < 1:
            raise ValueError("top_k must be positive")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be positive")
        if not system_prompt.strip():
            raise ValueError("system prompt must not be empty")

        template = image_analysis_template(len(images), system_prompt)
        prepared = self._prepare_multimodal_prompt(
            template.format(prompt),
            images,
            grounding_px,
        )
        generator = (
            torch.Generator(device=self.device).manual_seed(seed)
            if temperature > 0
            else None
        )
        generated: list[int] = []
        output = self.model(
            input_ids=None,
            inputs_embeds=prepared.inputs_embeds,
            attention_mask=prepared.attention_mask,
            position_ids=prepared.position_ids,
            visual_pos_masks=prepared.visual_positions,
            deepstack_visual_embeds=prepared.deepstack_visual_embeds,
            use_cache=True,
        )
        next_position = prepared.next_position

        try:
            for _ in range(max_new_tokens):
                token = self._select_token(
                    output.last_hidden_state[:, -1],
                    generated,
                    generator,
                    temperature,
                    top_k,
                    top_p,
                    repetition_penalty,
                )
                token_id = int(token.item())
                if token_id == self.tokenizer.eos_token_id:
                    break
                generated.append(token_id)
                position = next_position + len(generated) - 1
                output = self.model(
                    input_ids=token,
                    past_key_values=output.past_key_values,
                    position_ids=torch.full(
                        (3, 1, 1),
                        position,
                        dtype=torch.long,
                        device=self.device,
                    ),
                    use_cache=True,
                )
        finally:
            self.offload()

        text = self.tokenizer.decode(
            generated,
            skip_special_tokens=True,
        ).strip()
        text = re.sub(
            r"<think>.*?</think>",
            "",
            text,
            flags=re.DOTALL,
        ).strip()
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[-1].strip()
        text = "\n".join(
            line.rstrip()
            for line in text.splitlines()
            if line.strip()
        )
        if not text:
            raise RuntimeError("Qwen returned an empty image analysis")
        return text

    @torch.inference_mode()
    def generate_prompt(
        self,
        theme: str,
        seed: int,
        max_new_tokens: int = 192,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.05,
        system_prompt: str = EXPANSION_SYSTEM_PROMPT,
    ) -> str:
        """Expand a theme using the checkpoint's tied token embeddings as its LM head."""
        if not theme.strip():
            raise ValueError("theme must not be empty")
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system prompt must not be empty")
        self.to_device()
        conversation = (
            f"<|im_start|>system\n{system_prompt.strip()}<|im_end|>\n"
            f"<|im_start|>user\n{theme.strip()}<|im_end|>\n"
            "<|im_start|>assistant\n"
        )
        input_ids = self.tokenizer(
            conversation, add_special_tokens=False, return_tensors="pt"
        )["input_ids"].to(self.device)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        generated: list[int] = []
        past_key_values = None

        for _ in range(max_new_tokens):
            current_ids = input_ids if past_key_values is None else input_ids[:, -1:]
            output = self.model(
                input_ids=current_ids,
                past_key_values=past_key_values,
                use_cache=True,
            )
            past_key_values = output.past_key_values
            token = self._select_token(
                output.last_hidden_state[:, -1],
                generated,
                generator,
                temperature,
                top_k,
                top_p,
                repetition_penalty,
            )
            token_id = int(token.item())
            if token_id == self.tokenizer.eos_token_id:
                break
            generated.append(token_id)
            input_ids = token

        text = self.tokenizer.decode(generated, skip_special_tokens=True).strip()
        text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[-1].strip()
        text = " ".join(text.split())
        if not text:
            raise RuntimeError("Qwen returned an empty expanded prompt")
        return text


Krea2TextEncoder = Qwen3VLTextEncoder
