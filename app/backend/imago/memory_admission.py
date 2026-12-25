"""Conservative incoming working sets from weights and request geometry."""

from __future__ import annotations

import hashlib
import math
from contextlib import contextmanager
from dataclasses import replace
from functools import lru_cache
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from safetensors import safe_open

from .backends.base import SourceCanvasBackend
from .backends.configuration import RuntimeEnvironment, model_dtype
from .residency import ComponentKey, MemoryReservation, ResidencyManager
from .backends.registry import descriptor_for, get_backend
from .bundles import checkpoint_weight_files

if TYPE_CHECKING:
    from .backends.base import ModelBackend
    from .components import Component
    from .planning import ExecutionPlan
    from .workflow_config import WorkflowConfig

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
    role_scale: Mapping[str, float] | None = None,
) -> MemoryReservation | None:
    """Reserve ``assets`` (files, or directory checkpoints and their shards)
    at no less than ``element_bytes`` per weight; ``role_scale`` shrinks the
    weights of roles that load smaller than they are stored."""
    if not uses_cuda(environment):
        return None

    weights = 0.0
    files = []
    names = []
    seen: set[Path] = set()
    for role, asset in assets:
        for path in checkpoint_weight_files(asset.expanduser()):
            path = path.resolve()
            if path in seen:
                continue
            seen.add(path)
            stat = path.stat()
            scale = (role_scale or {}).get(role, 1.0)
            weights += _weight_bytes(path, stat.st_size, stat.st_mtime_ns, element_bytes) * scale
            files.append((str(path), stat.st_size, stat.st_mtime_ns))
            names.append((role, path.name))
    key = hashlib.sha256(repr((owner, signature, files, element_bytes, activation_bytes)).encode()).hexdigest()[:20]
    return MemoryReservation(
        owner, f"{owner}:{key}", math.ceil(weights * 1.12), activation_bytes,
        tuple(names),
        environment.device, keep_foreign=keep_foreign,
        protected_owners=protected_owners,
    )


def _reference_pixels(
    request: WorkflowConfig, backend_id: str, canvas_pixels: int, reference_sizes: Sequence[tuple[int, int]],
) -> tuple[int, ...]:
    """The pixels each reference image (``reference_sizes``: the decoded
    ``(width, height)`` of each, masks excepted) is encoded at: a mode that
    keeps the source canvas sizes every image as its backend sizes that
    canvas (at the request's reference resolution); any other mode fits
    them to the canvas."""
    mode = request.reference_spec()
    if mode is None:
        return ()
    backend = get_backend(backend_id) if mode.source_canvas else None
    if not isinstance(backend, SourceCanvasBackend):
        return (canvas_pixels,) * len(reference_sizes)
    return tuple(
        width * height
        for width, height in (
            backend.edit_canvas_dimensions(*size, request.reference_resolution) for size in reference_sizes
        )
    )


def render_reservation(
    environment: RuntimeEnvironment,
    request: WorkflowConfig,
    plan: ExecutionPlan,
    components: Iterable[Component],
    *,
    reference_sizes: Sequence[tuple[int, int]],
) -> MemoryReservation | None:
    """A render's reservation: the exact files of the runtime's ``components``
    at the planned dtype, plus the model's declared working memory with its
    references at ``reference_sizes`` (see :func:`_reference_pixels`)."""
    if not uses_cuda(environment):
        return None

    components = tuple(components)
    foundation = plan.render.foundation
    descriptor = descriptor_for(foundation.backend_id)
    memory = descriptor.memory
    width, height = request.resolve_size()
    reference_pixels = _reference_pixels(request, foundation.backend_id, width * height, reference_sizes)
    # The model's declared working set: denoiser and VAE activations,
    # encoded references and temporary buffers.
    activations = memory.activation_bytes(width, height, request.batch_size, reference_pixels)
    reservation = weights_reservation(
        foundation.backend_id, environment,
        tuple((component.role, asset) for component in components for asset in component.assets),
        element_bytes=torch.empty((), dtype=model_dtype(plan)).element_size(),
        activation_bytes=activations,
        signature=(foundation, width, height, request.batch_size, reference_pixels),
        keep_foreign=True,
        role_scale=(
            {"dit": memory.turbo_dit_weight_fraction}
            if foundation.acceleration_mode == "turbo" else None
        ),
    )
    if reservation is None:
        return None
    return replace(reservation, components=frozenset(component.key for component in components))


def admit_render(
    manager: ResidencyManager,
    backend: ModelBackend,
    environment: RuntimeEnvironment,
    request: WorkflowConfig,
    plan: ExecutionPlan,
    components: Iterable[Component],
    reference_sizes: Sequence[tuple[int, int]],
) -> None:
    """Make room for a render on ``components`` (the runtime's exact model
    parts) plus its estimated working set."""
    manager.activate(
        backend.descriptor.backend_id,
        render_reservation(environment, request, plan, components, reference_sizes=reference_sizes),
    )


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
#: and stay near 2 GiB and 0.6 GiB at any size. The edge-aware cleanup and
#: tonal balance filters scale with their pixels (195 and 42 bytes per pixel
#: at 2048x2048, plus their float32 input).
SEEDVR2_WORKING_BYTES = 16 * GIB
SEEDVR2_REFERENCE_TILE_PIXELS = 1088 * 1088
DLSS5_BYTES_PER_PIXEL = 1856
UPSCALER_WORKING_BYTES = int(2.5 * GIB)
RESTORATION_WORKING_BYTES = 1 * GIB
FILTER_BYTES_PER_PIXEL = {"final_cleanup": 224, "tonal_balance": 64}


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
