"""Conservative incoming working sets from weights and request geometry."""

from __future__ import annotations

import hashlib
import math
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open

from .backends.configuration import RuntimeEnvironment, model_dtype
from .backends.base import MemoryPlanningBackend
from .residency import ComponentKey, MemoryReservation, ResidencyManager

if TYPE_CHECKING:
    from .backends.base import ModelBackend
    from .planning import ExecutionPlan
    from .workflow import WorkflowConfig

GIB = 1024**3


def uses_cuda(environment: RuntimeEnvironment) -> bool:
    return torch.device(environment.device).type == "cuda" and torch.cuda.is_available()


@lru_cache(maxsize=256)
def _weight_bytes(path: Path, size: int, mtime: int, element_bytes: int) -> int:
    if path.suffix != ".safetensors":
        # Compressed/foreign checkpoints have no cheap tensor directory.
        return size * max(4, element_bytes)
    total = 0
    with safe_open(path, framework="pt", device="cpu") as handle:
        for name in handle.keys():
            tensor = handle.get_slice(name)
            dtype = tensor.get_dtype()
            storage_bytes = 8 if dtype in {"F64", "I64", "U64"} else 4 if dtype in {"F32", "I32", "U32"} else 2 if dtype in {"BF16", "F16", "I16", "U16"} else 1
            total += math.prod(tensor.get_shape()) * max(storage_bytes, element_bytes)
    return total


def weights_reservation(
    owner: str,
    environment: RuntimeEnvironment,
    assets: tuple[tuple[str, Path], ...],
    *,
    element_bytes: int,
    activation_bytes: int,
    signature: tuple[object, ...],
    keep_foreign: bool = False,
    protected_owners: tuple[str, ...] = (),
) -> MemoryReservation | None:
    if not uses_cuda(environment):
        return None
    weights = 0
    files = []
    seen: set[Path] = set()
    for _role, path in assets:
        path = path.expanduser().resolve()
        if path in seen:
            continue
        seen.add(path)
        stat = path.stat()
        weights += _weight_bytes(path, stat.st_size, stat.st_mtime_ns, element_bytes)
        files.append((str(path), stat.st_size, stat.st_mtime_ns))
    key = hashlib.sha256(repr((owner, signature, files, element_bytes, activation_bytes)).encode()).hexdigest()[:20]
    return MemoryReservation(
        owner, f"{owner}:{key}", math.ceil(weights * 1.12), activation_bytes,
        tuple((role, path.name) for role, path in assets),
        environment.device, keep_foreign=keep_foreign,
        protected_owners=protected_owners,
    )


def batch_activation_bytes(
    width: int,
    height: int,
    batch: int,
    *,
    base: int,
    first_per_pixel: int = 0,
    extra_per_pixel: int = 0,
    extra_per_image: int = 0,
) -> int:
    """Activation estimate for a batch rendered from one prompt.

    The first image carries the denoiser and VAE-decode peak; VAEs decode one
    image at a time, so each further image adds only its own latents and
    activations. Constants come from measured H100 peaks (issue #220)
    with headroom.
    """
    pixels = width * height
    return (
        base
        + pixels * first_per_pixel
        + max(0, batch - 1) * (pixels * extra_per_pixel + extra_per_image)
    )


def render_reservation(
    environment: RuntimeEnvironment,
    request: WorkflowConfig,
    plan: ExecutionPlan,
    *,
    extra_assets: tuple[tuple[str, Path], ...] = (),
) -> MemoryReservation | None:
    if not uses_cuda(environment):
        return None
    from .backends.assets import foundation_assets

    foundation = plan.render.foundation
    assets = (*foundation_assets(environment, plan), *extra_assets)
    width, height = request.resolve_size()
    references = len(plan.render.conditioning.reference_roles)
    # Includes denoiser/VAE activations, encoded references and temporary buffers.
    # Measured peak activation overhead at 2048x2048 is ~5 GiB; 2 GiB + 1536 B/px
    # reserves ~8 GiB at 4 MP (~3 GiB headroom) without evicting resident upscalers
    # on 80 GiB A100/H100 GPUs. Batch images denoise and decode one at a time, so
    # each further image keeps only its latents and output (peak +0.1 GiB at
    # 2048x2048 batch 6, BF16 and INT8 alike).
    activations = batch_activation_bytes(
        width, height, request.batch_size,
        base=2 * GIB, first_per_pixel=1536, extra_per_pixel=128,
    ) + references * GIB
    return weights_reservation(
        foundation.backend_id, environment, assets,
        element_bytes=torch.empty((), dtype=model_dtype(plan)).element_size(),
        activation_bytes=activations,
        signature=(foundation, width, height, request.batch_size, references),
        keep_foreign=True,
    )


def admit_render(
    manager: ResidencyManager,
    backend: ModelBackend,
    environment: RuntimeEnvironment,
    request: WorkflowConfig,
    plan: ExecutionPlan,
    *,
    components: Iterable[ComponentKey] = (),
    extra_assets: tuple[tuple[str, Path], ...] = (),
    extra_activation_bytes: int = 0,
) -> None:
    """Make room for a render on ``components`` (the runtime's exact model
    parts) plus its estimated working set."""
    provider = backend.memory_reservation if isinstance(backend, MemoryPlanningBackend) else render_reservation
    reservation = provider(environment, request, plan)
    if reservation is not None and components:
        reservation = replace(reservation, components=frozenset(components))
    if reservation is not None and (extra_assets or extra_activation_bytes):
        extra = weights_reservation(
            reservation.owner, environment, extra_assets, element_bytes=4,
            activation_bytes=extra_activation_bytes, signature=(reservation.workload,),
        )
        reservation = replace(
            reservation, workload=extra.workload,
            weights_bytes=reservation.weights_bytes + extra.weights_bytes,
            activation_bytes=reservation.activation_bytes + extra.activation_bytes,
            assets=reservation.assets + extra.assets,
        )
    manager.activate(backend.descriptor.backend_id, reservation)


@contextmanager
def observe_memory(manager: ResidencyManager, environment: RuntimeEnvironment):
    track = uses_cuda(environment)
    if track:
        torch.cuda.reset_peak_memory_stats(environment.device)
    try:
        yield
    except torch.cuda.OutOfMemoryError:
        if track:
            manager.observe_peak(torch.cuda.max_memory_allocated(environment.device), out_of_memory=True)
        raise
    else:
        if track:
            manager.observe_peak(torch.cuda.max_memory_allocated(environment.device))


#: Finishing working sets measured on H100 at a 2048x2048 base and 4096x4096
#: output, rounded up. SeedVR2 adapts its VAE tile batch to free memory, so it
#: is given room for two 1088 px tiles (its measured 11.7-14.7 GiB working set)
#: and keeps its speed; DLSS 5 scales with the pixels it enhances (7.1 GiB at
#: 2048x2048, 28.3 GiB at 4096x4096); model upscalers and restoration are tiled
#: and stay near 2 GiB and 0.6 GiB at any size.
SEEDVR2_WORKING_BYTES = 16 * GIB
SEEDVR2_REFERENCE_TILE_PIXELS = 1088 * 1088
DLSS5_BYTES_PER_PIXEL = 1856
UPSCALER_WORKING_BYTES = int(2.5 * GIB)
RESTORATION_WORKING_BYTES = 1 * GIB


def finishing_reservation(
    stage: str,
    environment: RuntimeEnvironment,
    *,
    owner: str,
    assets: tuple[tuple[str, Path], ...],
    components: tuple[ComponentKey, ...],
    activation_bytes: int,
    signature: tuple[object, ...],
    protected_owners: tuple[str, ...] = (),
) -> MemoryReservation | None:
    """Room a finishing stage needs: its model components (``owner``'s
    ``assets``, which stay resident if they already are) plus its working set.
    Other resident components are evicted only as far as needed."""
    reservation = weights_reservation(
        owner, environment, assets,
        element_bytes=2, activation_bytes=activation_bytes, signature=(stage, *signature),
        keep_foreign=True, protected_owners=protected_owners,
    )
    if reservation is None or not components:
        return reservation
    return replace(reservation, components=frozenset(components))


def admit_finishing(manager: ResidencyManager, reservation: MemoryReservation | None) -> None:
    """Make room for a finishing stage without changing the active backend."""
    if reservation is not None:
        manager.activate(reservation.owner, reservation, make_active=False)
