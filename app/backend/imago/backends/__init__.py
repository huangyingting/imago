"""Model-family backends behind one narrow render seam.

A backend owns everything that depends on a model family: model classes,
latent format, conditioning, adapter key mapping, and the sampling protocol.
Its ``<id>_contract`` module declares the :class:`BackendDescriptor`
(tasks, features, capabilities, presets, checkpoint signature, compiler and
runtime); planning, jobs, validation, finishing and persistence read only
that descriptor and talk to the runtime through :class:`ModelBackend`.
Krea 2's private runtime modules (``pipeline`` and ``models``) must not be
imported by orchestration (``workflow``, ``jobs``, ``tiled_redraw``,
``planning``); this is enforced by ``tests/test_backends.py``. ``edit``,
``style_reference``, ``visual_relay``, and ``lora`` are Krea 2 helpers.
"""

from __future__ import annotations

from .base import (
    BackendDescriptor,
    LicensePolicy,
    MemoryPlanningBackend,
    ModelBackend,
    RenderRequest,
    RenderSession,
    ResolutionPolicy,
    StageTimer,
)
from .registry import (
    UnknownBackend,
    descriptor_for,
    get_backend,
    instantiated_backends,
    register_backend,
    registered_backends,
    registered_descriptors,
    resolve_backend,
    unregister_backend,
)

__all__ = [
    "BackendDescriptor",
    "LicensePolicy",
    "MemoryPlanningBackend",
    "ModelBackend",
    "RenderRequest",
    "RenderSession",
    "ResolutionPolicy",
    "StageTimer",
    "UnknownBackend",
    "descriptor_for",
    "get_backend",
    "instantiated_backends",
    "register_backend",
    "registered_backends",
    "registered_descriptors",
    "resolve_backend",
    "unregister_backend",
]
