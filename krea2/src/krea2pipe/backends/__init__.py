"""Model-family backends behind one narrow render seam.

A backend owns everything that depends on a model family: model classes,
latent format, conditioning, adapter key mapping, and the sampling protocol.
Planning, orchestration, finishing, and persistence talk to it only through
:class:`ModelBackend`. Krea 2 is the first registered backend; its private
runtime modules (``pipeline`` and ``models``) must not be imported by
orchestration (``workflow``, ``jobs``, ``tiled_redraw``, ``planning``); this is
enforced by ``tests/test_backends.py``. ``edit``, ``style_reference``,
``visual_relay``, and ``lora`` are Krea2-specific helpers that will move under
this package as later backends need the space.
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
    DEFAULT_BACKEND_ID,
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
    "DEFAULT_BACKEND_ID",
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
