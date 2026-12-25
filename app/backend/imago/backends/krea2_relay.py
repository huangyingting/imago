"""Krea 2's two-stage visual relay and structure control: depth geometry
through its ControlNet-LoRA, with optional identity grounding."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
import torch.nn.functional as F
from safetensors import safe_open
from torch import Tensor, nn

from .base import model_grad_mode
from ..depth_estimation import estimate_depth
from ..models.krea2_dit import SingleStreamDiT
from ..quantization import attach_low_rank_adapter
from . import krea2_edit as edit
from .krea2_pipeline import Krea2Pipeline
from .render_planning import GuidancePlan, RuntimeAdapterWindow

logger = logging.getLogger(__name__)


#: Runtime adapter IDs of the depth control and the identity adapter the
#: isolated DiT carries; only the controlled pass opens their gates.
DEPTH_CONTROL_ADAPTER = "strategy.depth-control"
IDENTITY_ADAPTER = "strategy.identity"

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


def install_depth_control(
    model: SingleStreamDiT,
    checkpoint_path: str,
    strength: float,
    gate: Tensor | None = None,
) -> Tensor:
    """Install the Krea 2 ControlNet-LoRA, behind ``gate`` when given, and
    return its depth projection."""
    if not hasattr(model.first, "in_features"):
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
                down_name = f"{path}.A"
                up_name = f"{path}.B"
                if down_name not in checkpoint_keys or up_name not in checkpoint_keys:
                    raise KeyError(f"depth-control adapter is missing target {path!r}")
                attach_low_rank_adapter(
                    model, path, checkpoint.get_tensor(down_name), checkpoint.get_tensor(up_name), float(strength),
                    adapter_id=DEPTH_CONTROL_ADAPTER, gate=gate,
                )
                installed += 1
        if installed != expected_adapters:
            raise RuntimeError(
                f"installed {installed} depth adapters; expected {expected_adapters}"
            )
    return control_projection


@dataclass(frozen=True)
class _Control:
    """What every controlled step adds: the projected depth tokens on their
    grid, and the frequencies of a target without a clean reference."""

    tokens: Tensor
    grid: tuple[int, int]
    frequencies: Tensor | None


def _prepare_control(
    model: SingleStreamDiT,
    target_latent: Tensor,
    context: Tensor,
    control_latent: Tensor,
    control_projection: Tensor,
    prepared_edit: edit.PreparedEdit | None,
) -> _Control:
    control_patches, control_height, control_width = model.process_img(
        control_latent,
        padding_mode="replicate",
    )
    tokens = F.linear(control_patches.to(control_projection.dtype), control_projection)
    frequencies = None
    if prepared_edit is None:
        batch_size, _, height, width = target_latent.shape
        frequencies = model.prepare_frequencies(batch_size, height, width, context.shape[1], context.device)
    return _Control(tokens, (control_height, control_width), frequencies)


def _control_forward(
    model: SingleStreamDiT,
    x: Tensor,
    timesteps: Tensor,
    context: Tensor,
    control: _Control,
    prepared_edit: edit.PreparedEdit | None,
) -> Tensor:
    _, _, original_height, original_width = x.shape
    patches, grid_height, grid_width = model.process_img(x)
    if control.grid != (grid_height, grid_width):
        raise ValueError("depth control latent must match the sampled latent grid")
    first_out = model.first(patches)
    target = first_out + control.tokens.to(first_out.dtype)
    time = model.embed_time(timesteps, target.dtype)
    time_vector = model.tproj(time)

    if prepared_edit is None:
        source_length = 0
        target_tokens = target.shape[1]
        combined = torch.cat((context, target), dim=1)
        frequencies = control.frequencies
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
    return model.unpatchify(output, grid_height, grid_width, original_height, original_width)


@model_grad_mode()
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
    clean_reference_boost: float,
    clean_reference_longest_side: int,
    progress: Callable[[str], None],
    degrid: bool = True,
    source_key: str | None = None,
) -> tuple[Tensor, Tensor]:
    """Generate one target from a normalized source image and depth control.
    An uploaded ``source`` has a content key, so its grounding and clean
    latent are remembered across renders; a generated one has none."""
    source_keys = (source_key,) if source_key is not None else None
    progress("estimating reference depth")
    depth = estimate_depth(source, depth_model, pipe.device)

    progress("grounding the prompt with the reference image")
    target_cond = pipe.encode_grounded(
        target_prompt,
        [source],
        grounding_px,
        grounding_system_prompt,
        reference_keys=source_keys,
    )

    # The isolated runtime's DiT carries the strategy's depth control.
    model = pipe.dit
    control_projection = model.depth_control_projection
    # The depth control and identity adapters act on every controlled step,
    # the identity adapter's text-fusion weights on the context too.
    windows = tuple(
        RuntimeAdapterWindow(adapter_id, 0, steps)
        for adapter_id in (DEPTH_CONTROL_ADAPTER, IDENTITY_ADAPTER)
        if adapter_id in pipe._runtime_adapter_gates
    )

    target_latent = pipe.empty_latent(width, height)
    fitted_depth = edit.fit_reference_pixels(
        depth,
        target_latent.shape[-2],
        target_latent.shape[-1],
    )
    control_latent = pipe.encode_vae(fitted_depth).to(pipe.device, pipe.dtype)
    context = pipe._prepare_context(
        target_cond, 1, 0.0, 1.0, open_gates=frozenset(window.adapter_id for window in windows),
    )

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
            reference_keys=source_keys,
        )
        prepared_edit = edit.prepare_edit(
            model,
            source_latents,
            target_latent.to(pipe.device),
            context.shape[1],
            subject_boost=clean_reference_boost,
        )

    progress(f"sampling controlled target {steps} steps @ {width}x{height}")

    def make_denoiser(_index: int, latent_image: Tensor, _sigmas: Tensor, _states: tuple = ()):
        control = _prepare_control(
            model, latent_image, context, control_latent, control_projection, prepared_edit,
        )

        def denoise(value: Tensor, sigma: Tensor) -> Tensor:
            return _control_forward(
                model,
                value.to(pipe.dtype),
                sigma.to(pipe.device).float(),
                context,
                control,
                prepared_edit,
            ).float()

        return denoise

    samples = pipe._run_sample(
        make_denoiser, target_latent, seed=seed, steps=steps, sampler_name=sampler,
        scheduler=scheduler, denoise=1.0,
        runtime_adapter_windows=windows,
    )
    return pipe.decode_vae(samples, degrid=degrid), depth


@model_grad_mode()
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
    source_prefix: str,
    target_prefix: str,
    source_longest_side: int,
    grounding_px: int,
    grounding_system_prompt: str,
    depth_model: Path,
    clean_reference_boost: float,
    progress: Callable[[str], None],
    degrid: bool = True,
) -> RelayResult:
    """Generate the source medium, depth, then the target medium."""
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
        GuidancePlan(),
        sampler,
        scheduler,
       
    )
    source = pipe.decode_vae(source_samples, degrid=degrid)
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
        clean_reference_boost=clean_reference_boost,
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


@model_grad_mode()
def run_from_image(
    pipe: Krea2Pipeline,
    *,
    source: Tensor,
    source_key: str | None,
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
    clean_reference_boost: float,
    clean_reference_longest_side: int,
    progress: Callable[[str], None],
    degrid: bool = True,
) -> StructureControlResult:
    """Generate directly from one uploaded image at the requested fidelity."""
    if source.ndim != 4 or source.shape[0] != 1 or source.shape[-1] != 3:
        raise ValueError("structure reference must be one BHWC RGB image")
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
        clean_reference_boost=clean_reference_boost,
        clean_reference_longest_side=clean_reference_longest_side,
        progress=lambda message: progress(f"[structure control] {message}"),
        degrid=degrid,
        source_key=source_key,
    )
    return StructureControlResult(
        image=image,
        source=source,
        control=depth,
    )

