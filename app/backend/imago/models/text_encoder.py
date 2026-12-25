"""Qwen3-VL text and vision-language conditioning shared by the families that
condition on it.

The encoder knows the Qwen3-VL model, not any family's protocol: each family
formats its own conversation (:mod:`.qwen_chat`), picks the decoder layers it
reads and turns their outputs into its conditioning.

* :meth:`Qwen3VLTextEncoder.layer_outputs` (and its short form
  :meth:`Qwen3VLTextEncoder.decoder_layer_outputs`) returns the raw outputs
  (before the final RMSNorm) of any decoder layers for one conversation, and
  optionally the same layers for a content-free reference of that layout.
* :meth:`Qwen3VLTextEncoder.generate_chat`,
  :meth:`Qwen3VLTextEncoder.analyze_images` and
  :meth:`Qwen3VLTextEncoder.generate_prompt` generate text.

Both ``model.language_model.*`` and compact ``model.*`` checkpoint key layouts
are supported, including embedded quantization scale metadata.
"""

from __future__ import annotations

import copy
import functools
import math
import os
import re
import threading
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from .. import cuda_capture
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from safetensors import safe_open
from safetensors.torch import load_file
# Imported from its submodule: resolving names through the lazy top-level
# ``transformers`` module raced with other threads importing it at startup.
from transformers.models.qwen2.tokenization_qwen2 import Qwen2Tokenizer

from ..components import Component
from ..lru import LruCache
from .qwen_chat import IM_START, IMAGE_PAD, chat_conversation, chat_template
from ..loaders import attach_checkpoint_metadata
from ..lora import load_lora_file, lora_pairs, lora_scale
from ..quantization import FLOAT8_DTYPES, FP8_KERNEL_BACKENDS, parse_quantized_checkpoint
from .. import int8, loaders, marlin, native_fp8, quantization
from ..marlin import MarlinFP8Linear, ScaledFP8Embedding
from ..native_fp8 import NativeFP8Linear

TOKENIZER_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "qwen_tokenizer")


#: Attention kernels for autoregressive generation. cuDNN's kernel now and
#: then returned a different single-token decode result for identical
#: inputs, and seeded sampling turned that into a different text (and
#: image) for the same seed; the flash kernel repeats exactly.
_GENERATION_ATTENTION = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH]


def _reproducible_generation(method):
    """Run a token-generating method with :data:`_GENERATION_ATTENTION`."""

    @functools.wraps(method)
    def generate(*args, **kwargs):
        with sdpa_kernel(_GENERATION_ATTENTION):
            return method(*args, **kwargs)

    return generate


def _with_overrides(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """``base`` with ``overrides`` applied, nested mappings merged key by key."""
    merged = copy.deepcopy(base)
    for key, value in overrides.items():
        merged[key] = (
            _with_overrides(merged[key], value)
            if isinstance(value, dict) and isinstance(merged.get(key), dict) else value
        )
    return merged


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


# Qwen/Qwen3-VL-8B-Instruct config.json
QWEN3VL_8B_CONFIG = _with_overrides(QWEN3VL_4B_CONFIG, {
    "text_config": {"hidden_size": 4096, "intermediate_size": 12288, "tie_word_embeddings": False},
    "tie_word_embeddings": False,
    "vision_config": {
        "deepstack_visual_indexes": [8, 16, 24],
        "depth": 27,
        "hidden_size": 1152,
        "intermediate_size": 4304,
        "out_hidden_size": 4096,
    },
})


#: Loader name of the shared Qwen3-VL 8B encoder: backends that load it
#: through :func:`load_qwen3vl_8b` share one copy (see ``imago.components``).
QWEN3VL_8B_LOADER = "qwen3-vl-8b"


def qwen3vl_component(owner: str, models: Any, loader: str = "") -> Component:
    """The Qwen3-VL encoder a runtime's settings name (``text_encoder``,
    device, dtype and backends), loaded by ``loader`` (the owner's own
    loading when empty)."""
    return Component(
        owner, "text_encoder", (models.text_encoder,), (str(models.dtype), models.fp8_backend, models.int8_backend),
        models.device,
        immutable=True, loader=loader,
    )


def qwen3vl_8b_component(owner: str, models: Any) -> Component:
    """The Qwen3-VL 8B encoder: every backend that declares it through here
    shares one copy loaded by :func:`load_qwen3vl_8b_from`."""
    return qwen3vl_component(owner, models, QWEN3VL_8B_LOADER)


def load_qwen3vl_8b_from(models: Any) -> Qwen3VLTextEncoder:
    """Load the encoder :func:`qwen3vl_8b_component` declares for ``models``."""
    return load_qwen3vl_8b(
        models.text_encoder, device=models.device, dtype=models.dtype,
        fp8_backend=models.fp8_backend, int8_backend=models.int8_backend,
    )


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


def image_analysis_template(image_count: int, system_prompt: str = "") -> str:
    """Build a Qwen3-VL image-analysis chat template."""
    if image_count < 1:
        raise ValueError("image analysis requires at least one image")
    return chat_template(system=system_prompt.strip(), images=image_count)


@dataclass(frozen=True)
class LayerOutputs:
    """Decoder-layer outputs for one conversation
    (:meth:`Qwen3VLTextEncoder.layer_outputs`)."""

    #: Each requested layer's raw output (before the final RMSNorm), ``(B, seq, hidden)``.
    outputs: tuple[torch.Tensor, ...]
    #: The conversation's token ids.
    tokens: list[int]
    #: The conversation as tokenized: its image slots expanded to the image's tokens.
    conversation: str
    #: The same layers for the same layout with every text token replaced by
    #: the padding token and the image features kept, when requested.
    neutral: tuple[torch.Tensor, ...] | None = None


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


def _check_token_count(tokens: Sequence[int], max_tokens: int | None) -> None:
    if max_tokens is not None and len(tokens) > max_tokens:
        raise ValueError(f"prompt exceeds {max_tokens} tokens (got {len(tokens)})")


def _without_thinking(text: str) -> str:
    """``text`` without the model's ``<think>`` reasoning, stripped."""
    text = re.sub(r"<think>.*?</think>", "", text.strip(), flags=re.DOTALL).strip()
    if "</think>" in text:
        text = text.rsplit("</think>", 1)[-1].strip()
    return text


class _StaticKeyValues:
    """The key/value cache of one generation in fixed buffers: a prompt's
    cache followed by room for ``max_new_tokens``. The model writes each
    layer's new entry at ``position``, a device tensor, so a captured
    decode step replays at every position."""

    def __init__(self, prompt_cache: Any, max_new_tokens: int):
        layers = prompt_cache.layers
        self.prompt_length = int(layers[0].keys.shape[2])
        self.capacity = self.prompt_length + max_new_tokens
        self.keys: list[torch.Tensor] = []
        self.values: list[torch.Tensor] = []
        for layer in layers:
            for cached, buffers in ((layer.keys, self.keys), (layer.values, self.values)):
                buffer = cached.new_zeros((*cached.shape[:2], self.capacity, cached.shape[3]))
                buffer[:, :, : self.prompt_length] = cached
                buffers.append(buffer)
        # The first free slot, so a warm-up step never overwrites the prompt.
        self.position = torch.full((1,), self.prompt_length, dtype=torch.long, device=self.keys[0].device)

    def update(
        self, keys: torch.Tensor, values: torch.Tensor, layer_idx: int, *_args: Any, **_kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.keys[layer_idx].index_copy_(2, self.position, keys)
        self.values[layer_idx].index_copy_(2, self.position, values)
        return self.keys[layer_idx], self.values[layer_idx]


class Qwen3VLTextEncoder(torch.nn.Module):
    """A Qwen3-VL encoder. Families read it through :meth:`layer_outputs`
    with the decoder layers and conversation format they own."""

    def __init__(self, checkpoint: str, device="cuda", dtype=torch.bfloat16,
                 keep_loaded: bool = True,
                 fp8_backend: str = "auto", int8_backend: str = "auto",
                 model_config: dict | None = None):
        super().__init__()
        from transformers import Qwen3VLConfig, Qwen3VLTextModel

        self.device = torch.device(device)
        self.dtype = dtype
        self.tokenizer = Qwen2Tokenizer.from_pretrained(TOKENIZER_DIR)
        self.lm_head = None
        self._lm_head_lock = threading.Lock()
        self.checkpoint = checkpoint
        self._fp8_backend = fp8_backend
        self._int8_backend = int8_backend
        self.config = Qwen3VLConfig(**(model_config or QWEN3VL_4B_CONFIG))
        self._visual = None
        self._visual_on_device = False
        self._visual_lock = threading.Lock()
        self._visual_features: LruCache[tuple, tuple] = LruCache(8, max_bytes=128 * 1024**2)

        with torch.device("meta"):
            model = Qwen3VLTextModel(self.config.text_config)
        model = model.to(dtype)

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
        text_int8_specs = checkpoint_state.int8_specs
        text_scales = checkpoint_state.fp8_scales
        backend, reservation = self._select_backend(checkpoint_state, fp8_backend, int8_backend)
        self._conversion_reservation = reservation
        converted = self._converted_weights(checkpoint_state, backend)
        model.requires_grad_(False)
        missing, unexpected = model.load_state_dict(
            converted,
            strict=False,
            assign=True,
        )
        missing = [m for m in missing if "rotary_emb.inv_freq" not in m]
        if missing or unexpected:
            raise RuntimeError(f"text encoder weight mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
        del checkpoint_state, converted

        if backend in {"kernel", "native", "marlin"}:
            self._install_quantized_layers(model, backend, text_int8_specs, text_scales)
            self._on_device = True
        else:
            model = model.to(dtype=dtype)
            self._on_device = bool(text_int8_specs)
        # Non-persistent RoPE buffers stay on meta after assign loading.
        model.rotary_emb = type(model.rotary_emb)(self.config.text_config)
        if backend in FP8_KERNEL_BACKENDS or text_int8_specs:
            model.rotary_emb.to(self.device)
        meta = [n for n, t in list(model.named_parameters()) + list(model.named_buffers()) if t.is_meta]
        if meta:
            raise RuntimeError(f"text encoder tensors left on meta device: {meta[:5]}")

        self.model = model.eval().requires_grad_(False)
        self.keep_loaded = keep_loaded
        if text_int8_specs and reservation is not None:
            reservation.release()
            self._conversion_reservation = None

    def _select_backend(
        self, checkpoint_state: Any, fp8_backend: str, int8_backend: str,
    ) -> tuple[str, Any]:
        """The weight backend for ``checkpoint_state`` (``convert``, the INT8
        ``kernel``, or ``native``/``marlin`` FP8) and the device memory an
        ``auto`` conversion reserved, if any."""
        dtype = self.dtype
        text_int8_specs = checkpoint_state.int8_specs
        uses_float8 = checkpoint_state.kind == "fp8"
        converted_bytes = checkpoint_state.converted_nbytes(dtype)
        selected_int8_backend = (
            int8.resolve_int8_backend(int8_backend, self.device, dtype)
            if text_int8_specs
            else None
        )
        native_auto = (
            uses_float8
            and fp8_backend == "auto"
            and loaders.resolve_fp8_backend(fp8_backend, self.device, dtype) == "native"
        )
        reservation = (
            quantization.try_reserve_conversion(self.device, converted_bytes)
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
        if text_int8_specs:
            assert selected_int8_backend is not None
            return selected_int8_backend, reservation
        backend = (
            "convert"
            if reservation is not None
            else loaders.resolve_fp8_backend(fp8_backend, self.device, dtype)
            if uses_float8
            else "convert"
        )
        return backend, reservation

    def _converted_weights(self, checkpoint_state: Any, backend: str) -> dict[str, torch.Tensor]:
        """The checkpoint's tensors as ``backend`` loads them: quantized
        weights kept for a kernel backend, else dequantized to the compute
        dtype; dense weights stage on the CPU unless the encoder stays on
        its device."""
        dtype = self.dtype
        text_int8_specs = checkpoint_state.int8_specs
        converted = {}
        for key, value in checkpoint_state.state.items():
            # A quantized weight stays quantized only for the kernel backend
            # that runs it; any other is dequantized to the compute dtype.
            keeps_quantized = (
                (key in text_int8_specs and backend != "convert")
                or (value.dtype in FLOAT8_DTYPES and backend in FP8_KERNEL_BACKENDS)
            )
            if keeps_quantized:
                converted[key] = value.to(self.device)
            elif (dequantized := loaders.dequantized_tensor(
                checkpoint_state, key, value, dtype, self.device,
            )) is not None:
                converted[key] = dequantized
            else:
                converted[key] = value.to(
                    device=(
                        self.device
                        if backend in FP8_KERNEL_BACKENDS or text_int8_specs
                        else "cpu"
                    ),
                    dtype=dtype,
                )
        return converted

    def _install_quantized_layers(
        self, model: torch.nn.Module, backend: str, int8_specs: Any, fp8_scales: Any,
    ) -> None:
        """Swap ``model``'s linears (and FP8 embedding, plus the tied LM
        head) for ``backend``'s kernel layers."""
        dtype = self.dtype
        if backend == "kernel":
            converted_count = int8.convert_int8_linears(
                model,
                int8_specs,
                dtype,
            )
            if not converted_count:
                raise RuntimeError(
                    "INT8 ConvRot selected but no compatible Qwen linear "
                    "layers were found"
                )
            return
        embedding = model.embed_tokens
        embedding_scale = fp8_scales.get("embed_tokens.weight")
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
            native_fp8.convert_native_fp8_linears(model, dtype, fp8_scales)
            if backend == "native"
            else marlin.convert_fp8_linears(model, dtype, fp8_scales)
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

    def _load_visual(self):
        if self._visual is not None:
            return self._visual
        with self._visual_lock:
            if self._visual is not None:
                return self._visual
            from transformers.models.qwen3_vl.modeling_qwen3_vl import (
                Qwen3VLVisionModel,
            )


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
            dequantized = loaders.dequantized_tensor(parsed, weight_key, raw_weight, self.dtype, self.device)
            weight = (raw_weight if dequantized is None else dequantized).to(
                device=target_device, dtype=self.dtype,
            )
            out_features, in_features = weight.shape
            with torch.device("meta"):
                head = torch.nn.Linear(in_features, out_features, bias=False)
            head.weight = torch.nn.Parameter(weight, requires_grad=False)
            self.lm_head = head.eval().requires_grad_(False)
            return self.lm_head

    #: Adapter key prefixes of the vision tower and the language model, in
    #: match order; their targets are ``visual:<module>`` and ``text:<module>``.
    _LORA_PREFIXES = (
        ("text_encoders.transformer.visual.", "visual"),
        ("model.visual.", "visual"),
        ("visual.", "visual"),
        ("text_encoders.transformer.model.", "text"),
        ("model.language_model.", "text"),
        ("language_model.", "text"),
        ("model.", "text"),
    )

    @classmethod
    def lora_target(cls, stem: str) -> str | None:
        """The ``visual:<module>`` or ``text:<module>`` an adapter stem names."""
        for prefix, root in cls._LORA_PREFIXES:
            if stem.startswith(prefix) and len(stem) > len(prefix):
                return f"{root}:{stem[len(prefix):]}"
        return None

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
        Targets the model lacks are skipped, as is the vision tower unless
        ``include_visual``.
        """

        adapter = load_lora_file(lora_path)
        pairs = lora_pairs(adapter.tensors, self.lora_target, label=f"LoRA {Path(lora_path).name}")
        if any(pair.kind != "lora" for pair in pairs.values()):
            raise ValueError(f"LoRA {lora_path!s} contains LoKR tensors, which the text encoder does not support")

        visual = self._load_visual() if include_visual else None
        self.to_device()

        def _make_hook(lora_a: torch.Tensor, lora_b: torch.Tensor):
            # The scale is folded into ``lora_b``: decoding launches every
            # kernel of every adapted linear per token.
            def _hook(_module, inputs, output):
                return output + F.linear(F.linear(inputs[0].to(lora_a.dtype), lora_a), lora_b).to(output.dtype)

            return _hook

        handles: list[torch.utils.hooks.RemovableHandle] = []
        hook_tensors: list[torch.Tensor] = []
        try:
            for target, pair in pairs.items():
                root, _, subpath = target.partition(":")
                target_root = self.model if root == "text" else visual
                if target_root is None:
                    continue
                try:
                    module = target_root.get_submodule(subpath)
                except AttributeError:
                    continue
                a_dev = pair.a.to(device=self.device, dtype=self.dtype)
                scale = lora_scale(pair, 1.0, adapter.network_alpha)
                b_dev = (pair.b.to(device=self.device, dtype=torch.float32) * scale).to(self.dtype)
                hook_tensors.extend((a_dev, b_dev))
                handles.append(module.register_forward_hook(_make_hook(a_dev, b_dev)))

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
            pairs.clear()
            if self.device.type == "cuda" and torch.cuda.is_available():
                cuda_capture.empty_cache()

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
            cuda_capture.empty_cache()
            self._on_device = False
        if (
            getattr(self, "_visual", None) is not None
            and getattr(self, "_visual_on_device", False)
            and not self.keep_loaded
        ):
            self._visual.to("cpu")
            self._visual_on_device = False
        if not self.keep_loaded:
            self._visual_features.clear()

    def tokenize(self, conversation: str) -> list[int]:
        """The token ids of a formatted ``conversation``."""
        return self.tokenizer(conversation, add_special_tokens=False)["input_ids"]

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
            cached = self._visual_features.get(key)
            if cached is not None:
                return _features_on(cached, self.device)
        patches, grid = prepare_grounding_image(image, grounding_px)
        patches = patches.to(self.device, dtype=next(visual.parameters()).dtype)
        vis_out = visual(patches, grid_thw=grid.to(self.device))
        if hasattr(vis_out, "pooler_output") and hasattr(vis_out, "deepstack_features"):
            merged, deepstack = vis_out.pooler_output, vis_out.deepstack_features
        else:
            merged, deepstack = vis_out
        features = (merged, deepstack, grid)
        if reference_key is not None:
            # Kept on the host: an evicted encoder must not hold GPU memory.
            self._visual_features.put(key, _features_on(features, "cpu"))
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

        placeholder = "<|imago_image_placeholder|>"
        for image_length in image_lengths:
            conversation = conversation.replace(
                IMAGE_PAD,
                placeholder * image_length,
                1,
            )
        conversation = conversation.replace(placeholder, IMAGE_PAD)
        tokens = self.tokenize(conversation)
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

    @torch.no_grad()
    def layer_outputs(
        self,
        conversation: str,
        layers: Sequence[int],
        *,
        images: Sequence[torch.Tensor] = (),
        grounding_px: int = 0,
        reference_keys: tuple[str, ...] | None = None,
        max_tokens: int | None = None,
        neutral: bool = False,
    ) -> LayerOutputs:
        """Run one formatted ``conversation`` (``images`` fill its image slots)
        and return the raw outputs, before the final RMSNorm, of the decoder
        ``layers`` (negative indices count from the last), each
        ``(B, seq, hidden)``. With ``neutral`` the same layers are also run
        for the conversation's layout with every text token replaced by the
        padding token (image features kept): a content-free reference."""
        captured: list[torch.Tensor | None] = [None] * len(layers)

        def _capture(slot: int):
            def _hook(_module, _inputs, output):
                captured[slot] = output[0] if isinstance(output, tuple) else output
            return _hook

        def _collected() -> tuple[torch.Tensor, ...]:
            missing = [index for index, output in zip(layers, captured) if output is None]
            if missing:
                raise RuntimeError(f"Qwen3-VL produced no output for decoder layers {missing}")
            outputs = tuple(captured)
            captured[:] = [None] * len(layers)
            return outputs

        if not images:
            tokens = self.tokenize(conversation)
            _check_token_count(tokens, max_tokens)
        hooks = [
            self.model.layers[index].register_forward_hook(_capture(slot))
            for slot, index in enumerate(layers)
        ]
        try:
            reference = None
            if images:
                prepared = self._prepare_multimodal_prompt(
                    conversation,
                    images,
                    grounding_px,
                    reference_keys=reference_keys,
                )
                tokens, conversation = prepared.tokens, prepared.conversation
                _check_token_count(tokens, max_tokens)

                def run(inputs_embeds: torch.Tensor) -> tuple[torch.Tensor, ...]:
                    self.model(
                        input_ids=None,
                        inputs_embeds=inputs_embeds,
                        attention_mask=prepared.attention_mask,
                        position_ids=prepared.position_ids,
                        visual_pos_masks=prepared.visual_positions,
                        deepstack_visual_embeds=prepared.deepstack_visual_embeds,
                        use_cache=False,
                    )
                    return _collected()

                outputs = run(prepared.inputs_embeds)
                if neutral:
                    padding = self.model.embed_tokens(
                        torch.full_like(prepared.input_ids, self._padding_token())
                    )
                    reference = run(torch.where(
                        prepared.visual_positions.unsqueeze(-1),
                        prepared.inputs_embeds,
                        padding,
                    ))
            else:
                self.to_device()

                def run(ids: list[int]) -> tuple[torch.Tensor, ...]:
                    input_ids = torch.tensor([ids], dtype=torch.long, device=self.device)
                    self.model(
                        input_ids=input_ids,
                        # Omitting this mask changes real BF16 Qwen conditioning.
                        attention_mask=torch.ones_like(input_ids),
                        use_cache=False,
                    )
                    return _collected()

                outputs = run(tokens)
                if neutral:
                    reference = run([self._padding_token()] * len(tokens))
            return LayerOutputs(outputs, tokens, conversation, reference)
        finally:
            for hook in hooks:
                hook.remove()
            self.offload()

    def decoder_layer_outputs(
        self,
        conversation: str,
        layers: Sequence[int],
        *,
        images: Sequence[torch.Tensor] = (),
        grounding_px: int = 0,
        reference_keys: tuple[str, ...] | None = None,
        max_tokens: int | None = None,
    ) -> tuple[tuple[torch.Tensor, ...], list[int]]:
        """:meth:`layer_outputs`' outputs and the conversation's tokens."""
        result = self.layer_outputs(
            conversation, layers, images=images, grounding_px=grounding_px,
            reference_keys=reference_keys, max_tokens=max_tokens,
        )
        return result.outputs, result.tokens

    def _padding_token(self) -> int:
        pad = self.tokenizer.pad_token_id
        return self.config.text_config.bos_token_id if pad is None else pad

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

    def _prefill_prepared(self, prepared: Any) -> Any:
        """The model output of a prepared multimodal prompt, whose image
        tokens carry 3D positions."""
        return self.model(
            input_ids=None,
            inputs_embeds=prepared.inputs_embeds,
            attention_mask=prepared.attention_mask,
            position_ids=prepared.position_ids,
            visual_pos_masks=prepared.visual_positions,
            deepstack_visual_embeds=prepared.deepstack_visual_embeds,
            use_cache=True,
        )

    def _decode(
        self,
        prompt: Any,
        rope_start: int,
        generator: torch.Generator | None,
        sampling: tuple[float, int, float, float],
        stop_ids: Iterable[int],
        max_new_tokens: int,
    ) -> list[int]:
        """Generate after ``prompt`` (the model output of the whole prompt)
        until a ``stop_ids`` token or ``max_new_tokens``, the ``k``-th new
        token at rotary position ``rope_start + k``; ``sampling`` is
        ``_select_token``'s temperature, top-k, top-p and repetition penalty."""
        stop = set(stop_ids)
        generated: list[int] = []
        token = self._select_token(prompt.last_hidden_state[:, -1], generated, generator, *sampling)
        token_id = int(token.item())
        if token_id in stop:
            return generated
        step = self._decode_step(prompt.past_key_values, max_new_tokens)
        while True:
            generated.append(token_id)
            if len(generated) == max_new_tokens:
                return generated
            hidden = step(token, rope_start + len(generated) - 1)
            token = self._select_token(hidden, generated, generator, *sampling)
            token_id = int(token.item())
            if token_id in stop:
                return generated

    def _decode_step(self, prompt_cache: Any, max_new_tokens: int) -> Callable[[torch.Tensor, int], torch.Tensor]:
        """``step(token, rope_position)``: the last hidden state after feeding
        the next ``token``, whose keys and values land in static buffers
        after ``prompt_cache``'s. On CUDA one captured step replays per
        token: decoding launches a graph instead of every kernel of every
        layer (about 5x faster on an H100)."""
        cache = _StaticKeyValues(prompt_cache, max_new_tokens)
        token = torch.zeros((1, 1), dtype=torch.long, device=self.device)
        rope = torch.zeros((3, 1, 1), dtype=torch.long, device=self.device)
        keys = torch.arange(cache.capacity, device=self.device)

        def forward() -> torch.Tensor:
            visible = (keys <= cache.position).view(1, 1, 1, -1)
            return self.model(
                input_ids=token, past_key_values=cache, position_ids=rope, attention_mask=visible, use_cache=True,
            ).last_hidden_state[:, -1]

        graph = None
        if torch.device(self.device).type == "cuda":
            # Warm up on a side stream, then capture. Other threads (a DiT
            # loading meanwhile) may allocate and copy; freeing cached memory
            # and synchronizing wait for the capture (``cuda_capture``).
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                forward()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with cuda_capture.capturing(graph, capture_error_mode="thread_local"):
                hidden = forward()
        written = cache.prompt_length

        def step(next_token: torch.Tensor, rope_position: int) -> torch.Tensor:
            nonlocal written
            cache.position.fill_(written)
            rope.fill_(rope_position)
            token.copy_(next_token)
            written += 1
            if graph is None:
                return forward()
            graph.replay()
            return hidden

        return step

    @_reproducible_generation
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
        sampling = (temperature, top_k, top_p, repetition_penalty)
        try:
            if images:
                conversation = chat_conversation(user_prompt, system=system_prompt, images=len(images))
                prepared = self._prepare_multimodal_prompt(
                    conversation,
                    images,
                    grounding_px,
                    reference_keys=None,
                )
                generated = self._decode(
                    self._prefill_prepared(prepared), prepared.next_position,
                    generator, sampling, eos_ids, max_new_tokens,
                )
            else:
                conversation = chat_conversation(user_prompt, system=system_prompt)
                input_ids = self.tokenizer(
                    conversation,
                    add_special_tokens=False,
                    return_tensors="pt",
                )["input_ids"].to(self.device)
                generated = self._decode(
                    self.model(input_ids=input_ids, use_cache=True), input_ids.shape[1],
                    generator, sampling, eos_ids, max_new_tokens,
                )
        finally:
            self.offload()

        return self.tokenizer.decode(generated, skip_special_tokens=True).strip()

    @_reproducible_generation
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
        system_prompt: str,
    ) -> str:
        """Answer ``prompt`` about one to four images under ``system_prompt``."""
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
        try:
            generated = self._decode(
                self._prefill_prepared(prepared), prepared.next_position,
                generator, (temperature, top_k, top_p, repetition_penalty),
                (self.tokenizer.eos_token_id,), max_new_tokens,
            )
        finally:
            self.offload()

        text = _without_thinking(self.tokenizer.decode(generated, skip_special_tokens=True))
        text = "\n".join(
            line.rstrip()
            for line in text.splitlines()
            if line.strip()
        )
        if not text:
            raise RuntimeError("Qwen returned an empty image analysis")
        return text

    @_reproducible_generation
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
        *,
        system_prompt: str,
    ) -> str:
        """Expand a theme under ``system_prompt`` (the expanding model's
        declared instructions or the operator's own)."""
        if not theme.strip():
            raise ValueError("theme must not be empty")
        if not isinstance(system_prompt, str) or not system_prompt.strip():
            raise ValueError("system prompt must not be empty")
        self.to_device()
        conversation = chat_conversation(theme.strip(), system=system_prompt.strip())
        input_ids = self.tokenizer(
            conversation, add_special_tokens=False, return_tensors="pt"
        )["input_ids"].to(self.device)
        generator = torch.Generator(device=self.device).manual_seed(seed)
        generated = self._decode(
            self.model(input_ids=input_ids, use_cache=True), input_ids.shape[1],
            generator, (temperature, top_k, top_p, repetition_penalty),
            (self.tokenizer.eos_token_id,), max_new_tokens,
        )
        text = _without_thinking(self.tokenizer.decode(generated, skip_special_tokens=True))
        text = " ".join(text.split())
        if not text:
            raise RuntimeError("Qwen returned an empty expanded prompt")
        return text


def _features_on(features: tuple, device: Any) -> tuple:
    """Grounding ``(merged, deepstack, grid)`` features moved to ``device``."""
    merged, deepstack, grid = features
    return merged.to(device), [layer.to(device) for layer in deepstack], grid.to(device)
