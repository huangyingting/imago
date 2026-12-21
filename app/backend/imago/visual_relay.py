"""Style-agnostic two-stage visual relay with depth geometry control."""

from __future__ import annotations

import gc
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from einops import rearrange
from safetensors import safe_open
from torch import Tensor, nn

from . import edit, image_ops, loaders
from .lora import apply_lora, load_lora_file
from .models.dit import SingleStreamDiT, timestep_embedding
from .models import vae as vae_module
from .pipeline import Krea2Pipeline

logger = logging.getLogger(__name__)

MODES = frozenset({"off", "fast", "fidelity"})
MAX_PREFIX_LENGTH = 4_096
DEFAULT_SOURCE_PREFIX = (
    "Flat 2D editorial satirical caricature, bold contours, deliberately "
    "distorted faces and bodies, muted print colors, minimal shading."
)
DEFAULT_TARGET_PREFIX = (
    "A realistic cinematic photograph of the same scene, preserving the exact "
    "composition, character count, poses, gestures, expressions, framing, and "
    "deliberately exaggerated proportions from the reference."
)
DEFAULT_GROUNDING_SYSTEM_PROMPT = (
    "Use the reference image only for scene geometry, composition, identities, "
    "poses, expressions, and object placement. Render the requested target "
    "medium instead of reproducing a picture, poster, canvas, border, or frame."
)
CONTROL_TARGETS = (
    "attn.wq",
    "attn.wk",
    "attn.wv",
    "attn.wo",
    "attn.gate",
    "mlp.gate",
    "mlp.up",
    "mlp.down",
)
DEPTH_MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "preprocessor_config.json",
)

_DEPTH_CACHE: tuple[str, str, object, object] | None = None


@dataclass(frozen=True)
class RelayPreset:
    """One selectable prompt prefix for either relay stage."""

    id: str
    label: str
    description: str
    prefix: str

    def as_json(self) -> dict[str, str]:
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "prefix": self.prefix,
        }


SOURCE_PRESETS = (
    RelayPreset(
        id="editorial-caricature",
        label="Editorial caricature",
        description=(
            "Bold flat shapes and exaggerated anatomy for strong pose transfer."
        ),
        prefix=DEFAULT_SOURCE_PREFIX,
    ),
    RelayPreset(
        id="graphic-novel",
        label="Graphic novel",
        description=(
            "Inked contours, readable silhouettes, and expressive panel staging."
        ),
        prefix=(
            "Dynamic 2D graphic novel panel, bold inked contours, clear "
            "silhouettes, expressive faces and gestures, controlled color "
            "palette, dramatic composition."
        ),
    ),
    RelayPreset(
        id="animation-keyframe",
        label="Animation keyframe",
        description=(
            "Clean animated shapes with expressive poses and coherent staging."
        ),
        prefix=(
            "Polished 2D animation keyframe, clean shapes, readable silhouettes, "
            "expressive poses and faces, simplified materials, coherent scene "
            "layout."
        ),
    ),
)

TARGET_PRESETS = (
    RelayPreset(
        id="cinematic-photo",
        label="Cinematic photograph",
        description=(
            "Realistic live-action rendering while preserving the source geometry."
        ),
        prefix=DEFAULT_TARGET_PREFIX,
    ),
    RelayPreset(
        id="cinematic-3d",
        label="Cinematic 3D",
        description=(
            "Physically based 3D character rendering with dimensional lighting."
        ),
        prefix=(
            "A polished cinematic 3D character render of the same scene, with "
            "physically based materials, dimensional lighting, and detailed "
            "modeled forms, preserving the exact composition, character count, "
            "poses, gestures, expressions, framing, and exaggerated proportions "
            "from the reference."
        ),
    ),
    RelayPreset(
        id="editorial-illustration",
        label="Editorial illustration",
        description=(
            "Refined print-ready illustration with dimensional color and linework."
        ),
        prefix=(
            "A polished editorial illustration of the same scene, with refined "
            "linework, dimensional color, and print-ready detail, preserving the "
            "exact composition, character count, poses, gestures, expressions, "
            "framing, and exaggerated proportions from the reference."
        ),
    ),
)


def matching_preset_id(
    prefix: str,
    presets: tuple[RelayPreset, ...],
) -> str:
    """Return the matching built-in ID, or custom for an edited prefix."""

    normalized = prefix.strip()
    return next(
        (preset.id for preset in presets if preset.prefix == normalized),
        "custom",
    )


@dataclass(frozen=True)
class RelayResult:
    """Images and exact stage prompts produced by one visual relay."""

    image: Tensor
    source: Tensor
    depth: Tensor
    source_prompt: str
    target_prompt: str
    source_width: int
    source_height: int


@dataclass(frozen=True)
class StructureControlResult:
    """One user reference, its control map, and the generated target."""

    image: Tensor
    source: Tensor
    control: Tensor


_COMPUTE_DTYPES = (torch.bfloat16, torch.float16, torch.float32)


def _linear_device_dtype(module: nn.Module) -> tuple[torch.device, torch.dtype]:
    """Infer execution device and floating compute dtype for any linear layer."""
    ref = next(iter(module.parameters()), None)
    if ref is None:
        ref = next(iter(module.buffers()), None)
    if ref is None:
        raise TypeError(f"linear module {type(module).__name__!r} has no tensors")
    device = ref.device
    input_dtype = getattr(module, "input_dtype", None)
    if isinstance(input_dtype, torch.dtype) and input_dtype in _COMPUTE_DTYPES:
        return device, input_dtype
    weight = getattr(module, "weight", None)
    if isinstance(weight, Tensor) and weight.dtype in _COMPUTE_DTYPES:
        return device, weight.dtype
    return device, torch.bfloat16


def _is_linear_like(module: object) -> bool:
    return (
        isinstance(module, nn.Module)
        and hasattr(module, "in_features")
        and hasattr(module, "out_features")
    )


class _ControlLoRALinear(nn.Module):
    """Add one immutable low-rank ControlNet update to any linear layer."""

    def __init__(
        self,
        base: nn.Module,
        down: Tensor,
        up: Tensor,
        strength: float,
    ) -> None:
        super().__init__()
        self.base = base
        device, dtype = _linear_device_dtype(base)
        self.register_buffer("down", down.to(device=device, dtype=dtype))
        self.register_buffer("up", up.to(device=device, dtype=dtype))
        self.strength = float(strength)

    @property
    def in_features(self) -> int:
        return self.base.in_features

    @property
    def out_features(self) -> int:
        return self.base.out_features

    def forward(self, value: Tensor) -> Tensor:
        update = F.linear(F.linear(value.to(self.down.dtype), self.down), self.up)
        out = self.base(value)
        return out + update.to(out.dtype) * self.strength


def _join_prompt(prefix: str, prompt: str) -> str:
    prefix = prefix.strip()
    prompt = prompt.strip()
    if not prefix:
        return prompt
    if not prompt:
        return prefix
    return f"{prefix} {prompt}"


def source_dimensions(
    width: int,
    height: int,
    longest_side: int = 1024,
    multiple_of: int = 32,
) -> tuple[int, int]:
    """Fit the intermediate inside a square while preserving aspect ratio."""
    scale = min(1.0, longest_side / max(width, height))

    def align(value: int) -> int:
        return max(multiple_of, int(round(value * scale / multiple_of)) * multiple_of)

    return align(width), align(height)


def depth_model_path(model_root: str, name: str) -> Path:
    """Resolve the local Hugging Face directory used by Depth Anything."""
    path = Path(name).expanduser()
    if not path.is_absolute():
        path = Path(loaders.normalize_model_root(model_root)) / "depth_anything" / path
    return path


def validate_depth_model(model_root: str, name: str) -> Path:
    """Require the complete pinned local Depth Anything snapshot."""
    path = depth_model_path(model_root, name)
    if not path.is_dir():
        raise FileNotFoundError(f"Depth Anything model directory not found: {path}")
    for filename in DEPTH_MODEL_FILES:
        candidate = path / filename
        if not candidate.is_file():
            raise FileNotFoundError(
                f"Depth Anything model file not found: {candidate}"
            )
        if not os.access(candidate, os.R_OK):
            raise PermissionError(
                f"Depth Anything model file is not readable: {candidate}"
            )
    return path


def release_depth_model() -> None:
    """Drop the optional depth estimator and release its CUDA allocation."""
    global _DEPTH_CACHE
    _DEPTH_CACHE = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _depth_estimator(model_path: Path, device: str):
    global _DEPTH_CACHE
    key = (str(model_path), device)
    if _DEPTH_CACHE is not None and _DEPTH_CACHE[:2] == key:
        return _DEPTH_CACHE[2], _DEPTH_CACHE[3]

    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    release_depth_model()
    processor = AutoImageProcessor.from_pretrained(
        model_path,
        local_files_only=True,
        use_fast=False,
    )
    dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
    model = AutoModelForDepthEstimation.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=dtype,
    ).to(device)
    model.eval().requires_grad_(False)
    _DEPTH_CACHE = (key[0], key[1], processor, model)
    return processor, model


@torch.no_grad()
def estimate_depth(
    image: Tensor,
    model_path: Path,
    device: str,
) -> Tensor:
    """Return normalized RGB depth in BHWC layout at the source resolution."""
    if image.ndim != 4 or image.shape[0] != 1 or image.shape[-1] != 3:
        raise ValueError("visual relay depth input must be one BHWC RGB image")
    processor, model = _depth_estimator(model_path, device)
    inputs = processor(
        images=image_ops.tensor_to_pil(image),
        return_tensors="pt",
    )
    pixel_values = inputs["pixel_values"].to(
        device=device,
        dtype=next(model.parameters()).dtype,
    )
    predicted = model(pixel_values=pixel_values).predicted_depth.unsqueeze(1)
    predicted = F.interpolate(
        predicted,
        size=(image.shape[1], image.shape[2]),
        mode="bicubic",
        align_corners=False,
    )
    minimum = predicted.amin(dim=(-2, -1), keepdim=True)
    maximum = predicted.amax(dim=(-2, -1), keepdim=True)
    normalized = (predicted - minimum) / (maximum - minimum).clamp_min(1e-6)
    return normalized.expand(-1, 3, -1, -1).movedim(1, -1).float()


def _replace_module(model: nn.Module, path: str, replacement: nn.Module) -> None:
    parent_path, name = path.rsplit(".", 1)
    parent = model.get_submodule(parent_path)
    setattr(parent, name, replacement)


def install_depth_control(
    model: SingleStreamDiT,
    checkpoint_path: str,
    strength: float,
) -> Tensor:
    """Install the Krea 2 ControlNet-LoRA and return its depth projection."""
    if not _is_linear_like(model.first):
        raise TypeError("visual relay requires a Krea 2 first projection")
    first_device, first_dtype = _linear_device_dtype(model.first)

    with safe_open(checkpoint_path, framework="pt", device="cpu") as checkpoint:
        checkpoint_keys = set(checkpoint.keys())
        first = checkpoint.get_tensor("first.weight")
        expected_input = model.first.in_features * 2
        if tuple(first.shape) != (model.first.out_features, expected_input):
            raise ValueError(
                "depth-control first projection is incompatible with the "
                f"selected Krea 2 model: got {tuple(first.shape)}, expected "
                f"{(model.first.out_features, expected_input)}"
            )
        # The checkpoint expands the official image projection to
        # [image | depth]. Relay deliberately keeps the selected Moody image
        # projection (including its bias) and composes only the learned depth
        # half; replacing the complete projection would silently revert that
        # part of the chosen base model.
        control_projection = first[:, model.first.in_features:].to(
            device=first_device,
            dtype=first_dtype,
        ) * float(strength)

        expected_adapters = len(model.blocks) * len(CONTROL_TARGETS)
        installed = 0
        for index in range(len(model.blocks)):
            for suffix in CONTROL_TARGETS:
                path = f"blocks.{index}.{suffix}"
                base = model.get_submodule(path)
                if not _is_linear_like(base):
                    raise TypeError(
                        f"depth-control target {path!r} is not a linear layer"
                    )
                down_name = f"{path}.A"
                up_name = f"{path}.B"
                if down_name not in checkpoint_keys or up_name not in checkpoint_keys:
                    raise KeyError(f"depth-control adapter is missing target {path!r}")
                _replace_module(
                    model,
                    path,
                    _ControlLoRALinear(
                        base,
                        checkpoint.get_tensor(down_name),
                        checkpoint.get_tensor(up_name),
                        strength,
                    ),
                )
                installed += 1
        if installed != expected_adapters:
            raise RuntimeError(
                f"installed {installed} depth adapters; expected {expected_adapters}"
            )
    return control_projection


def _control_forward(
    model: SingleStreamDiT,
    x: Tensor,
    timesteps: Tensor,
    context: Tensor,
    control_latent: Tensor,
    control_projection: Tensor,
    prepared_edit: edit.PreparedEdit | None,
) -> Tensor:
    batch_size, _, original_height, original_width = x.shape
    patch = model.config.patch
    patches, grid_height, grid_width = model.process_img(x)
    control_patches, control_height, control_width = model.process_img(
        control_latent,
        padding_mode="replicate",
    )
    if (control_height, control_width) != (grid_height, grid_width):
        raise ValueError("depth control latent must match the sampled latent grid")
    first_out = model.first(patches)
    target = first_out + F.linear(
        control_patches.to(control_projection.dtype),
        control_projection,
    ).to(first_out.dtype)
    time = model.tmlp(
        timestep_embedding(
            timesteps,
            model.config.tdim,
        ).unsqueeze(1).to(target.dtype)
    )
    time_vector = model.tproj(time)

    if prepared_edit is None:
        source_length = 0
        target_tokens = target.shape[1]
        combined = torch.cat((context, target), dim=1)
        frequencies = model.prepare_frequencies(
            batch_size,
            original_height,
            original_width,
            context.shape[1],
            combined.device,
        )
        attention_bias = None
    else:
        if (
            target.shape[1] != prepared_edit.target_tokens
            or (grid_height, grid_width) != prepared_edit.target_grid
        ):
            raise ValueError("visual relay target resolution changed after preparation")
        source_length = prepared_edit.source_length
        target_tokens = prepared_edit.target_tokens
        combined = torch.cat(
            (context, *prepared_edit.source_tokens, target),
            dim=1,
        )
        frequencies = prepared_edit.frequencies
        attention_bias = prepared_edit.attention_bias

    for block in model.blocks:
        combined = block(
            combined,
            time_vector,
            frequencies,
            attention_bias,
        )
    start = context.shape[1] + source_length
    output = model.last(combined[:, start : start + target_tokens], time)
    output = rearrange(
        output,
        "b (h w) (c ph pw) -> b c (h ph) (w pw)",
        h=grid_height,
        w=grid_width,
        ph=patch,
        pw=patch,
        c=model.config.channels,
    )
    return output[:, :, :original_height, :original_width]


@torch.no_grad()
def _run_controlled_target(
    pipe: Krea2Pipeline,
    *,
    source: Tensor,
    target_prompt: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    sampler: str,
    scheduler: str,
    grounding_px: int,
    grounding_system_prompt: str,
    depth_model: Path,
    control_model: str,
    depth_strength: float,
    identity_lora: str | None,
    clean_reference_boost: float,
    clean_reference_longest_side: int,
    progress: Callable[[str], None],
    degrid: bool = True,
) -> tuple[Tensor, Tensor]:
    """Generate one target from a normalized source image and depth control."""
    progress("estimating reference depth")
    depth = estimate_depth(source, depth_model, pipe.device)

    progress("grounding the prompt with the reference image")
    target_cond = pipe.encode_grounded(
        target_prompt,
        [source],
        grounding_px,
        grounding_system_prompt,
    )

    model = pipe.dit
    if identity_lora is not None:
        apply_lora(
            model,
            load_lora_file(identity_lora),
            1.0,
            lora_name=identity_lora,
        )
    control_projection = install_depth_control(
        model,
        control_model,
        depth_strength,
    )

    target_latent = pipe.empty_latent(width, height)
    fitted_depth = edit.fit_reference_pixels(
        depth,
        target_latent.shape[-2],
        target_latent.shape[-1],
    )
    control_latent = vae_module.process_latent_in(
        pipe.vae_encode(fitted_depth).to(pipe.device)
    ).to(pipe.dtype)
    context = pipe._prepare_context(target_cond, 1, 0.0, 1.0)

    prepared_edit = None
    if clean_reference_boost > 0:
        reference_width, reference_height = source_dimensions(
            int(source.shape[2]),
            int(source.shape[1]),
            clean_reference_longest_side,
        )
        source_latents = pipe.prepare_edit_sources(
            [source],
            reference_width,
            reference_height,
        )
        prepared_edit = edit.prepare_edit(
            model,
            source_latents,
            target_latent.to(pipe.device),
            context.shape[1],
            subject_boost=clean_reference_boost,
        )

    progress(f"sampling controlled target {steps} steps @ {width}x{height}")

    def make_denoiser(_latent_image: Tensor):
        def denoise(value: Tensor, sigma: Tensor) -> Tensor:
            return _control_forward(
                model,
                value.to(pipe.dtype),
                sigma.to(pipe.device).float(),
                context,
                control_latent,
                control_projection,
                prepared_edit,
            ).float()

        return denoise

    samples = pipe._run_sample(
        make_denoiser,
        target_latent,
        seed,
        steps,
        sampler,
        scheduler,
        1.0,
        None,
        None,
        True,
        True,
        False,
        True,
    )
    return pipe.vae_decode(samples, degrid=degrid), depth


@torch.no_grad()
def run(
    pipe: Krea2Pipeline,
    *,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    sampler: str,
    scheduler: str,
    mode: str,
    source_prefix: str,
    target_prefix: str,
    source_longest_side: int,
    grounding_px: int,
    grounding_system_prompt: str,
    depth_model: Path,
    control_model: str,
    depth_strength: float,
    identity_lora: str | None,
    clean_reference_boost: float,
    progress: Callable[[str], None],
    degrid: bool = True,
) -> RelayResult:
    """Generate the source medium, depth, then the target medium."""
    if mode not in MODES - {"off"}:
        raise ValueError(f"unsupported visual relay mode {mode!r}")
    source_prompt = _join_prompt(source_prefix, prompt)
    target_prompt = _join_prompt(target_prefix, prompt)
    source_width, source_height = source_dimensions(
        width,
        height,
        source_longest_side,
    )

    progress(
        f"[relay 1/4] source medium {steps} steps @ "
        f"{source_width}x{source_height}"
    )
    source_cond = pipe.encode_prompt(source_prompt)
    source_latent = pipe.empty_latent(source_width, source_height)
    source_samples = pipe.sample(
        source_cond,
        source_latent,
        seed,
        steps,
        1.0,
        sampler,
        scheduler,
        latent_is_empty=True,
    )
    source = pipe.vae_decode(source_samples, degrid=degrid)
    image, depth = _run_controlled_target(
        pipe,
        source=source,
        target_prompt=target_prompt,
        width=width,
        height=height,
        seed=seed,
        steps=steps,
        sampler=sampler,
        scheduler=scheduler,
        grounding_px=grounding_px,
        grounding_system_prompt=grounding_system_prompt,
        depth_model=depth_model,
        control_model=control_model,
        depth_strength=depth_strength,
        identity_lora=identity_lora,
        clean_reference_boost=(
            clean_reference_boost if mode == "fidelity" else 0.0
        ),
        clean_reference_longest_side=source_longest_side,
        progress=lambda message: progress(f"[relay] {message}"),
        degrid=degrid,
    )
    return RelayResult(
        image=image,
        source=source,
        depth=depth,
        source_prompt=source_prompt,
        target_prompt=target_prompt,
        source_width=source_width,
        source_height=source_height,
    )


@torch.no_grad()
def run_from_image(
    pipe: Krea2Pipeline,
    *,
    source: Tensor,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    steps: int,
    sampler: str,
    scheduler: str,
    grounding_px: int,
    grounding_system_prompt: str,
    depth_model: Path,
    control_model: str,
    mode: str,
    depth_strength: float,
    identity_lora: str | None,
    clean_reference_boost: float,
    clean_reference_longest_side: int,
    progress: Callable[[str], None],
    degrid: bool = True,
) -> StructureControlResult:
    """Generate directly from one uploaded image at the requested fidelity."""
    if source.ndim != 4 or source.shape[0] != 1 or source.shape[-1] != 3:
        raise ValueError("structure reference must be one BHWC RGB image")
    if mode not in MODES - {"off"}:
        raise ValueError(f"unsupported structure control mode {mode!r}")
    image, depth = _run_controlled_target(
        pipe,
        source=source,
        target_prompt=prompt,
        width=width,
        height=height,
        seed=seed,
        steps=steps,
        sampler=sampler,
        scheduler=scheduler,
        grounding_px=grounding_px,
        grounding_system_prompt=grounding_system_prompt,
        depth_model=depth_model,
        control_model=control_model,
        depth_strength=depth_strength,
        identity_lora=identity_lora if mode == "fidelity" else None,
        clean_reference_boost=(
            clean_reference_boost if mode == "fidelity" else 0.0
        ),
        clean_reference_longest_side=clean_reference_longest_side,
        progress=lambda message: progress(f"[structure control] {message}"),
        degrid=degrid,
    )
    return StructureControlResult(
        image=image,
        source=source,
        control=depth,
    )
