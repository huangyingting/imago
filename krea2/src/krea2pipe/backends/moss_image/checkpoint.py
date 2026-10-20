"""Native and fused-QKV MOSS safetensors, including INT8 ConvRot weights."""

from __future__ import annotations

import logging
import re
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import SafetensorError, safe_open
from torch import Tensor

from ...int8 import (
    ConvRotSpec,
    convert_int8_linears,
    dequantize_int8_convrot,
    resolve_int8_backend,
)
from ...models.moss_image import MOSSImageTransformer
from ...quantization import QuantizedCheckpoint, parse_quantized_checkpoint

logger = logging.getLogger(__name__)
_PREFIXES = ("model.diffusion_model.", "diffusion_model.")
_DTYPES = {
    "F64": torch.float64, "F32": torch.float32, "F16": torch.float16,
    "BF16": torch.bfloat16, "I8": torch.int8, "U8": torch.uint8,
    "F8_E4M3": torch.float8_e4m3fn, "F8_E5M2": torch.float8_e5m2,
}


def _read(path: Path, *, header_only: bool = False) -> QuantizedCheckpoint:
    state: dict[str, Tensor] = {}
    try:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for raw_key in handle.keys():
                key = raw_key
                for prefix in _PREFIXES:
                    if key.startswith(prefix):
                        key = key[len(prefix):]
                        break
                if key in state:
                    raise ValueError(f"Duplicate MOSS checkpoint key: {key}")
                item = handle.get_slice(raw_key)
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
        checkpoint = parse_quantized_checkpoint(state, label="MOSS")
    except (SafetensorError, RuntimeError) as exc:
        raise ValueError(f"Invalid MOSS checkpoint {path}: {exc}") from exc
    if checkpoint.kind not in {"compute", "int8"}:
        raise ValueError("MOSS single-file weights must use compute dtype or INT8 ConvRot")
    state, specs = dict(checkpoint.state), dict(checkpoint.int8_specs)
    for key in tuple(state):
        if not re.fullmatch(r"layers\.\d+\.proj\.qkv\.weight", key):
            continue
        weight = state.pop(key)
        if weight.ndim != 2 or weight.shape[0] != 3 * weight.shape[1]:
            raise ValueError(f"Invalid fused MOSS QKV shape: {key}: {tuple(weight.shape)}")
        spec = specs.pop(key, None)
        for index, (name, part) in enumerate(zip(("q", "k", "v"), weight.chunk(3))):
            target = key.replace(".qkv.", f".{name}.")
            if target in state:
                raise ValueError(f"Conflicting fused and separate MOSS QKV tensors: {target}")
            state[target] = part
            if spec is not None:
                specs[target] = ConvRotSpec(spec.scale.reshape(-1, 1).chunk(3)[index], spec.group_size)
    return replace(checkpoint, state=state, int8_specs=specs)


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
def _validate(path: Path, device: int, inode: int, size: int, mtime: int, ctime: int) -> tuple[int, int, int]:
    del device, inode, size, mtime, ctime
    model = _model(_read(path, header_only=True))
    return model.config.latent_channels, model.config.text_dim, len(model.layers)


def validate_checkpoint(path: Path) -> tuple[int, int, int]:
    stat = path.stat()
    return _validate(path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def load_checkpoint(
    path: Path, *, device: str, dtype: torch.dtype, int8_backend: str = "auto",
) -> MOSSImageTransformer:
    from ...loaders import _load_into

    logger.info("loading single-file MOSS diffusion model %s", path)
    checkpoint = _read(path)
    model = _model(checkpoint)
    backend = (
        resolve_int8_backend(int8_backend, device, dtype)
        if checkpoint.kind == "int8" else "convert"
    )
    state = checkpoint.state
    if backend == "convert":
        state = {
            key: dequantize_int8_convrot(value, checkpoint.int8_specs[key], dtype, device)
            if key in checkpoint.int8_specs else value
            for key, value in state.items()
        }
    state = {**state, "rope.bands": model.rope._default_bands(torch.device("cpu"))}
    _load_into(model, state, dtype, device, preserve_int8=backend == "kernel")
    if backend == "kernel":
        count = convert_int8_linears(model, checkpoint.int8_specs, dtype)
        logger.info("MOSS INT8 backend: ConvRot W8A8 (%d linears)", count)
    elif checkpoint.kind == "int8":
        logger.info("MOSS INT8 backend: converted ConvRot weights to %s", dtype)
    return model
