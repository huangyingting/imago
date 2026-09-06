"""Model loading helpers.

Loads supported checkpoints directly from a configurable model directory:

* ``diffusion_models/*.safetensors`` -> :class:`SingleStreamDiT`
  (keys are prefixed with ``model.diffusion_model.``)
* ``vae/qwen_image_vae.safetensors`` -> :class:`WanVAE`
* ``text_encoders/qwen3vl_4b_bf16.safetensors`` -> :class:`Krea2TextEncoder`
* ``upscale_models/*.pth`` -> a spandrel image-to-image model
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

import torch
from safetensors.torch import load_file

from . import accel
from .int8 import ConvRotSpec
from .models.dit import Krea2Config, SingleStreamDiT
from .models.vae import WanVAE

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ROOT = os.environ.get("KREA2_MODEL_ROOT", "/data/ComfyUI/models")


@dataclass(frozen=True)
class FP8LoadPlan:
    backend: str
    dtype: torch.dtype
    scales: dict[str, torch.Tensor]
    scaled_checkpoint: bool


@dataclass(frozen=True)
class Int8LoadPlan:
    backend: str
    dtype: torch.dtype
    specs: dict[str, ConvRotSpec]


def _resolve_weight_only_fp8_backend(
    requested: str,
    device: str | torch.device,
    dtype: torch.dtype,
    converted_bytes: int,
    *,
    available_bytes: int | None = None,
) -> str:
    from .marlin import (
        WEIGHT_ONLY_FP8_BACKENDS,
        device_supports_marlin,
    )
    from .native_fp8 import device_supports_native_fp8
    if requested not in WEIGHT_ONLY_FP8_BACKENDS:
        raise ValueError(f"unsupported weight-only FP8 backend {requested!r}")
    if requested == "convert":
        return requested
    if requested == "native":
        if device_supports_native_fp8(device, dtype):
            return requested
        raise RuntimeError(
            f"native FP8 is not supported on {torch.device(device)} with {dtype}"
        )
    if requested == "marlin":
        if dtype not in {torch.float16, torch.bfloat16}:
            raise RuntimeError(
                "Marlin FP8 requires float16 or bfloat16 compute dtype"
            )
        if device_supports_marlin(device, dtype):
            return "marlin"
        raise RuntimeError(
            f"Marlin FP8 is not supported on {torch.device(device)} with {dtype}"
        )
    if device_supports_native_fp8(device, dtype):
        return "native"
    return "convert"


def normalize_model_root(model_root: str) -> str:
    if not isinstance(model_root, str) or not model_root:
        raise ValueError("model-root must be a non-empty absolute path")
    root = os.path.expanduser(model_root)
    if not os.path.isabs(root):
        raise ValueError("model-root must be an absolute path")
    return os.path.normpath(root)


def resolve_model(kind: str, name: str, model_root: str = DEFAULT_MODEL_ROOT) -> str:
    """Resolve absolute paths directly and relative names below ``model_root/kind``."""
    if not isinstance(name, str) or not name:
        raise ValueError("model name must be a non-empty path")
    name = os.path.expanduser(name)
    if os.path.isabs(name):
        return name
    return os.path.join(normalize_model_root(model_root), kind, name)


#: Weight containers the composer can offer for selection.
MODEL_SUFFIXES = (".safetensors", ".sft", ".ckpt", ".pth")


def available_models(
    kind: str,
    model_root: str = DEFAULT_MODEL_ROOT,
    suffixes: tuple[str, ...] = MODEL_SUFFIXES,
) -> list[str]:
    """List selectable weight files directly under ``model_root/kind``.

    Returns an empty list when the directory is missing or unreadable so a
    partially provisioned library still serves the rest of the interface.
    """
    directory = os.path.join(normalize_model_root(model_root), kind)
    try:
        entries = os.scandir(directory)
    except OSError:
        return []
    names: list[str] = []
    with entries:
        for entry in entries:
            try:
                if not entry.is_file():
                    continue
            except OSError:
                continue
            if entry.name.startswith("."):
                continue
            if os.path.splitext(entry.name)[1].lower() in suffixes:
                names.append(entry.name)
    return sorted(names, key=str.casefold)


def require_model(kind: str, name: str, model_root: str = DEFAULT_MODEL_ROOT,
                  label: str = "model") -> str:
    """Resolve a model and fail with configuration context when it is unavailable."""
    path = resolve_model(kind, name, model_root)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"{label} not found: {path} (configured as {name!r}; "
            f"model-root={normalize_model_root(model_root)!r})"
        )
    if not os.access(path, os.R_OK):
        raise PermissionError(f"{label} is not readable: {path}")
    return path


def load_state_dict(path: str, prefix: str | None = None) -> dict[str, torch.Tensor]:
    if not os.path.isfile(path):
        raise FileNotFoundError(f"checkpoint not found: {path}")
    sd = load_file(path, device="cpu")
    if prefix:
        prefixed = {
            k[len(prefix):]: v
            for k, v in sd.items()
            if k.startswith(prefix)
        }
        if prefixed:
            sd = prefixed
    return sd


def _load_into(
    model: torch.nn.Module,
    sd: dict[str, torch.Tensor],
    dtype: torch.dtype,
    device: str | torch.device,
    *,
    preserve_float8: bool = False,
    preserve_int8: bool = False,
) -> torch.nn.Module:
    from .quantization import FLOAT8_DTYPES

    converted = {}
    model_sd = model.state_dict()
    for k, v in sd.items():
        if k not in model_sd:
            raise KeyError(f"unexpected checkpoint key {k!r}")
        target = model_sd[k]
        target_dtype = (
            v.dtype
            if preserve_float8 and v.dtype in FLOAT8_DTYPES
            else v.dtype
            if preserve_int8 and v.dtype == torch.int8
            else dtype if v.is_floating_point() else target.dtype
        )
        converted[k] = v.to(device=device, dtype=target_dtype)
    model.requires_grad_(False)
    missing, unexpected = model.load_state_dict(converted, strict=False, assign=True)
    if missing or unexpected:
        raise RuntimeError(f"state dict mismatch: missing={missing[:5]} unexpected={unexpected[:5]}")
    model.eval()
    model.requires_grad_(False)
    return model


def load_dit(
    name: str,
    device="cuda",
    dtype=torch.bfloat16,
    model_root: str = DEFAULT_MODEL_ROOT,
    fp8_backend: str = "auto",
    int8_backend: str = "auto",
) -> SingleStreamDiT:
    from .marlin import dequantize_fp8_weight
    from .quantization import (
        FLOAT8_DTYPES,
        parse_quantized_checkpoint,
        try_reserve_conversion,
    )
    from .int8 import (
        dequantize_int8_convrot,
        resolve_int8_backend,
    )

    path = require_model("diffusion_models", name, model_root, "Krea 2 checkpoint")
    logger.info("loading diffusion model %s", path)
    sd = load_state_dict(path, prefix="model.diffusion_model.")
    # Some community Krea2 files carry two documented non-model payload
    # tensors; neither exists in the official architecture.
    sd.pop("last.down.weight", None)
    sd.pop("last.up.weight", None)
    checkpoint = parse_quantized_checkpoint(sd, label="Krea2")
    sd = checkpoint.state
    config = Krea2Config.from_state_dict(sd)
    logger.info("krea2 config: %s", config)
    with torch.device("meta"):
        model = SingleStreamDiT(config)
    if checkpoint.kind == "int8":
        selected_int8_backend = resolve_int8_backend(
            int8_backend,
            device,
            dtype,
        )
        reservation = (
            try_reserve_conversion(
                device,
                checkpoint.converted_nbytes(dtype),
            )
            if (
                selected_int8_backend == "convert"
                and int8_backend == "auto"
            )
            else None
        )
        try:
            if selected_int8_backend == "convert":
                sd = {
                    key: dequantize_int8_convrot(
                        value,
                        checkpoint.int8_specs[key],
                        dtype,
                        device,
                    )
                    if key in checkpoint.int8_specs
                    else value
                    for key, value in sd.items()
                }
            model = _load_into(
                model,
                sd,
                dtype,
                device,
                preserve_int8=selected_int8_backend == "kernel",
            )
        finally:
            if reservation is not None:
                reservation.release()
        if selected_int8_backend == "kernel":
            model._int8_load_plan = Int8LoadPlan(
                selected_int8_backend,
                dtype,
                checkpoint.int8_specs,
            )
        return model

    uses_float8 = checkpoint.kind == "fp8"
    converted_bytes = checkpoint.converted_nbytes(dtype)
    native_auto = (
        uses_float8
        and fp8_backend == "auto"
        and _resolve_weight_only_fp8_backend(
            fp8_backend,
            device,
            dtype,
            converted_bytes,
            available_bytes=0,
        )
        == "native"
    )
    reservation = (
        try_reserve_conversion(device, converted_bytes)
        if uses_float8 and fp8_backend == "auto" and not native_auto
        else None
    )
    try:
        backend = (
            "convert"
            if reservation is not None
            else _resolve_weight_only_fp8_backend(
                fp8_backend,
                device,
                dtype,
                converted_bytes,
                available_bytes=0 if fp8_backend == "auto" else None,
            )
            if uses_float8
            else "convert"
        )
        if backend == "convert":
            sd = {
                key: dequantize_fp8_weight(
                    value,
                    checkpoint.fp8_scales.get(key),
                    dtype,
                )
                if value.dtype in FLOAT8_DTYPES
                else value
                for key, value in sd.items()
            }
        model = _load_into(
            model,
            sd,
            dtype,
            device,
            preserve_float8=backend in {"native", "marlin"},
        )
    finally:
        if reservation is not None:
            reservation.release()
    if backend in {"native", "marlin"}:
        model._fp8_load_plan = FP8LoadPlan(
            backend,
            dtype,
            checkpoint.fp8_scales,
            checkpoint.scaled_fp8,
        )
    return model


def finalize_dit_quantization(model: SingleStreamDiT) -> None:
    int8_plan = getattr(model, "_int8_load_plan", None)
    if int8_plan is not None:
        from .int8 import convert_int8_linears

        converted = convert_int8_linears(
            model,
            int8_plan.specs,
            int8_plan.dtype,
        )
        if not converted:
            raise RuntimeError(
                "INT8 ConvRot selected but no compatible linear layers were found"
            )
        model._uses_int8 = True
        logger.info("Krea2 INT8 backend: ConvRot W8A8 (%d linears)", converted)
        return

    plan = getattr(model, "_fp8_load_plan", None)
    if plan is None:
        return
    from .quantization import FLOAT8_DTYPES

    if plan.backend == "native":
        from .native_fp8 import convert_native_fp8_linears

        conversion = convert_native_fp8_linears(model, plan.dtype, plan.scales)
        backend_name = "native"
        skipped = conversion.skipped
    else:
        from .marlin import convert_fp8_linears

        conversion = convert_fp8_linears(model, plan.dtype, plan.scales)
        backend_name = "Marlin"
        skipped = conversion.skipped_unaligned
    if not conversion.converted and not skipped:
        raise RuntimeError(
            f"{backend_name} FP8 selected but no compatible Krea2 linear layers "
            "were found"
        )
    remaining = [
        name
        for name, parameter in model.named_parameters()
        if parameter.dtype in FLOAT8_DTYPES
    ]
    if remaining:
        raise RuntimeError(
            f"Krea2 FP8 parameters were not converted: {remaining[:3]}"
        )
    if plan.backend == "native":
        if conversion.converted:
            model._uses_native_fp8 = True
    else:
        model.to(dtype=plan.dtype)
        model._uses_marlin = True
    logger.info(
        "Krea2 FP8 backend: %s (%d linears, %d compute-dtype fallbacks)",
        backend_name,
        conversion.converted,
        len(skipped),
    )


def load_vae(name: str = "qwen_image_vae.safetensors", device="cuda",
             dtype=torch.bfloat16, model_root: str = DEFAULT_MODEL_ROOT) -> WanVAE:
    path = require_model("vae", name, model_root, "image VAE")
    logger.info("loading vae %s", path)
    sd = load_state_dict(path)
    dim = sd["decoder.head.0.gamma"].shape[0]
    image_channels = sd["encoder.conv1.weight"].shape[1]
    conv_out_channels = sd["decoder.head.2.weight"].shape[0]
    with torch.device("meta"):
        model = WanVAE(dim=dim, z_dim=16, dim_mult=(1, 2, 4, 4), num_res_blocks=2,
                       attn_scales=(), temperal_downsample=(False, True, True),
                       image_channels=image_channels, conv_out_channels=conv_out_channels)
    return _load_into(model, sd, dtype, device)


def load_text_encoder(
    name: str = "qwen3vl_4b_bf16.safetensors",
    device="cuda",
    dtype=torch.bfloat16,
    model_root: str = DEFAULT_MODEL_ROOT,
    fp8_backend: str = "auto",
    int8_backend: str = "auto",
):
    from .models.text_encoder import Krea2TextEncoder

    path = require_model("text_encoders", name, model_root, "text encoder")
    logger.info("loading text encoder %s", path)
    return Krea2TextEncoder(
        path,
        device=device,
        dtype=dtype,
        fp8_backend=fp8_backend,
        int8_backend=int8_backend,
    )


def load_upscale_model(name: str, device="cuda",
                       model_root: str = DEFAULT_MODEL_ROOT):
    """Load a spandrel-compatible image upscaler."""
    import spandrel

    path = require_model("upscale_models", name, model_root, "upscale model")
    logger.info("loading upscale model %s", path)
    sd = torch.load(path, map_location="cpu", weights_only=True)
    if "module.layers.0.residual_group.blocks.0.norm1.weight" in sd:
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
    out = spandrel.ModelLoader().load_from_state_dict(sd).eval()
    if not isinstance(out, spandrel.ImageModelDescriptor):
        raise RuntimeError("Upscale model must be a single-image model.")
    out = out.to(device)
    if device != "cpu":
        # ``out.model`` is the bare nn.Module; the descriptor wrapper only
        # forwards to it, so NHWC + compilation can be applied underneath it.
        accel.tune_backends()
        out._model = accel.compile_module(accel.channels_last(out.model))
    return out
