"""Modular ASGI route modules — one module per resource domain."""

from __future__ import annotations

from .access_tokens import ROUTES as ACCESS_TOKEN_ROUTES
from .admin import ROUTES as ADMIN_ROUTES
from .auth import ROUTES as AUTH_ROUTES
from .comparisons import ROUTES as COMPARISON_ROUTES
from .edit_sessions import ROUTES as EDIT_SESSION_ROUTES
from .images import ROUTES as IMAGE_ROUTES
from .jobs import ROUTES as JOB_ROUTES
from .recipes import ROUTES as RECIPE_ROUTES
from .references import ROUTES as REFERENCE_ROUTES
from .regions import ROUTES as REGION_ROUTES
from .service import ROUTES as SERVICE_ROUTES
from .trash import ROUTES as TRASH_ROUTES
from .workflows import ROUTES as WORKFLOW_ROUTES

__all__ = [
    "ACCESS_TOKEN_ROUTES",
    "ADMIN_ROUTES",
    "AUTH_ROUTES",
    "COMPARISON_ROUTES",
    "EDIT_SESSION_ROUTES",
    "IMAGE_ROUTES",
    "JOB_ROUTES",
    "RECIPE_ROUTES",
    "REFERENCE_ROUTES",
    "REGION_ROUTES",
    "SERVICE_ROUTES",
    "TRASH_ROUTES",
    "WORKFLOW_ROUTES",
]
