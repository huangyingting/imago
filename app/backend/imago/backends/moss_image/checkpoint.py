"""Native and fused-QKV MOSS safetensors, including FP8 and INT8 weights."""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from torch import Tensor

from ...quantization.int8 import (
    ConvRotSpec,
)
from ...models.moss_image import MOSSImageTransformer
from ...quantization import QuantizedCheckpoint, parse_quantized_checkpoint, strip_checkpoint_prefix
from ...loaders import finalize_dit_quantization, load_quantized_into
from ...state import file_identity

logger = logging.getLogger(__name__)
_DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16,
    "BF16": torch.bfloat16, "I8": torch.int8, "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
}


def _split_qkv_scale(scale: Tensor, weight: Tensor) -> tuple[Tensor, ...]:
    rows, columns = weight.shape
    if scale.numel() == 1:
        return (scale,) * 3
    if scale.ndim == 1 and scale.shape[0] == rows:
        return scale.chunk(3)
    if scale.ndim == 2 and all(scale.shape) and rows % scale.shape[0] == 0 and columns % scale.shape[1] == 0:
        if scale.shape[0] == 1:
            return (scale,) * 3
        if scale.shape[0] % 3 == 0:
            return scale.chunk(3)
    raise ValueError(f"Invalid fused MOSS QKV FP8 scale shape: {tuple(scale.shape)}")


def _read(path: Path, *, header_only: bool = False) -> QuantizedCheckpoint:
    state: dict[str, Tensor] = {}
    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for raw_key in handle.keys():
                key = strip_checkpoint_prefix(raw_key)
                if key in state:
                    raise ValueError(f"Duplicate MOSS checkpoint key: {key}")
                item = handle.get_slice(raw_key)
                if key.endswith(".comfy_attention.config"):
                    continue
                if key.endswith(".comfy_quant"):
                    if item.get_dtype() != "U8" or len(item.get_shape()) != 1 or item.get_shape()[0] > 16_384:
                        raise ValueError(f"Invalid MOSS quantization marker: {key}")
                    state[key] = handle.get_tensor(raw_key)
                elif header_only:
                    dtype = _DTYPES.get(item.get_dtype())
                    if dtype is None:
                        raise ValueError(f"Unsupported MOSS tensor dtype: {key}: {item.get_dtype()}")
                    state[key] = torch.empty(item.get_shape(), device="meta", dtype=dtype)
                else:
                    state[key] = handle.get_tensor(raw_key)
            checkpoint = parse_quantized_checkpoint(
                state, label="MOSS", metadata=handle.metadata(),
            )
    except (SafetensorError, RuntimeError) as exc:
        raise ValueError(f"Invalid MOSS checkpoint {path}: {exc}") from exc
    if checkpoint.kind not in {"compute", "fp8", "int8"}:
        raise ValueError("MOSS single-file weights must use compute dtype, FP8 or INT8 ConvRot")
    state, specs = dict(checkpoint.state), dict(checkpoint.int8_specs)
    fp8_scales = dict(checkpoint.fp8_scales)
    for key in tuple(state):
        if not re.fullmatch(r"layers\.\d+\.proj\.qkv\.weight", key):
            continue
        weight = state.pop(key)
        if weight.ndim != 2 or weight.shape[0] != 3 * weight.shape[1]:
            raise ValueError(f"Invalid fused MOSS QKV shape: {key}: {tuple(weight.shape)}")
        spec = specs.pop(key, None)
        scale = fp8_scales.pop(key, None)
        scales = _split_qkv_scale(scale, weight) if scale is not None else (None,) * 3
        for index, (name, part) in enumerate(zip(("q", "k", "v"), weight.chunk(3))):
            target = key.replace(".qkv.", f".{name}.")
            if target in state:
                raise ValueError(f"Conflicting fused and separate MOSS QKV tensors: {target}")
            state[target] = part
            if spec is not None:
                specs[target] = ConvRotSpec(
                    spec.scale.reshape(-1, 1).chunk(3)[index],
                    spec.group_size,
                    convrot=spec.convrot,
                )
            if scales[index] is not None:
                fp8_scales[target] = scales[index]
    return replace(checkpoint, state=state, int8_specs=specs, fp8_scales=fp8_scales)


def _model(checkpoint: QuantizedCheckpoint) -> MOSSImageTransformer:
    shapes = {key: tuple(value.shape) for key, value in checkpoint.state.items()}
    try:
        dim, latent_channels = shapes["video_embedder.weight"]
        head_dim, = shapes["layers.0.q_norm.weight"]
        ffn, ffn_input = shapes["layers.0.proj.ffn_up_gate.weight"]
        layers = {
            int(match[1]) for key in shapes
            if (match := re.match(r"layers\.(\d+)\.", key))
        }
        if (
            not layers or layers != set(range(len(layers)))
            or not head_dim or dim % head_dim or ffn % 2 or ffn_input != dim
        ):
            raise ValueError("inconsistent block dimensions")
        with torch.device("meta"):
            model = MOSSImageTransformer(
                dim=dim, ffn_dim=ffn // 2, num_heads=dim // head_dim,
                num_layers=len(layers), text_dim=shapes["text_embedder.proj.weight"][1],
                freq_dim=shapes["time_embedding.0.weight"][1],
                latent_channels=latent_channels,
            )
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise ValueError(f"Unsupported MOSS checkpoint architecture: {exc}") from exc
    expected = {key: tuple(value.shape) for key, value in model.state_dict().items()}
    # Comfy exports omit deterministic RoPE bands, which the native model regenerates.
    expected.pop("rope.bands")
    actual = {key: shape for key, shape in shapes.items() if key != "rope.bands"}
    missing, unexpected = expected.keys() - actual.keys(), actual.keys() - expected.keys()
    mismatched = [key for key in expected.keys() & actual.keys() if expected[key] != actual[key]]
    if missing or unexpected or mismatched:
        raise ValueError(
            f"MOSS checkpoint tensor mismatch: missing={sorted(missing)[:3]}, "
            f"unexpected={sorted(unexpected)[:3]}, shapes={sorted(mismatched)[:3]}"
        )
    return model


@lru_cache(maxsize=128)
def _validate(path: Path, identity: tuple) -> tuple[int, int, int]:
    del identity
    model = _model(_read(path, header_only=True))
    return model.config.latent_channels, model.config.text_dim, len(model.layers)


def validate_checkpoint(path: Path) -> tuple[int, int, int]:
    return _validate(path, file_identity(path))


@lru_cache(maxsize=16)
def _weight_shapes(path: Path, identity: tuple) -> dict[str, tuple[int, ...]]:
    del identity
    model = _model(_read(path, header_only=True))
    return {
        name.removesuffix(".weight"): tuple(parameter.shape)
        for name, parameter in model.named_parameters()
        if name.endswith(".weight")
    }


def checkpoint_weight_shapes(path: Path) -> dict[str, tuple[int, ...]]:
    """Each weight's shape, by module name, in the DiT a single-file
    checkpoint builds (its fused ``qkv`` split as the model holds it)."""
    return _weight_shapes(path, file_identity(path))


def load_checkpoint(
    path: Path, *, device: str, dtype: torch.dtype, int8_backend: str = "auto",
    fp8_backend: str = "auto",
) -> MOSSImageTransformer:

    logger.info("loading single-file MOSS diffusion model %s", path)
    checkpoint = _read(path)
    model = _model(checkpoint)
    checkpoint = replace(checkpoint, state={**checkpoint.state, "rope.bands": model.rope._default_bands(torch.device("cpu"))})
    load_quantized_into(
        model, checkpoint, device=device, dtype=dtype, fp8_backend=fp8_backend, int8_backend=int8_backend,
    )
    finalize_dit_quantization(model, label="MOSS")
    return model
