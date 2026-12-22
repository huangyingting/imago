"""Model-family backends behind one narrow render seam.

A backend owns everything that depends on a model family: model classes,
latent format, conditioning, adapter key mapping, and the sampling protocol.
Its ``<id>_contract`` module declares the :class:`BackendDescriptor`
(tasks, features, capabilities, presets, checkpoint signature, compiler and
runtime) and its runtime module implements :class:`ModelBackend`;
``descriptors`` lists the built-in descriptors. Planning, jobs, validation,
finishing and persistence read only the descriptor (through ``registry``) and
talk to the runtime through :class:`ModelBackend`. They never import a
family's own modules (``<id>``, ``<id>_*``) or its model classes in
``imago.models``; ``tests/test_backends.py`` enforces this for orchestration.
"""

from __future__ import annotations

from .base import (
    BackendDescriptor,
    LicensePolicy,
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
