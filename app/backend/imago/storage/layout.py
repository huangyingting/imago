"""Where everything about an image lives in the blob store.

The store's objects are the single source of truth (docs/architecture/storage.md).
Images live in areas: one per workspace (``workspaces/<workspace>/``) and the
system area (``system/``) for the work an administrator runs for the node.
Inside an area, the first directory names how an image was made; the service
keeps its own data beside the images in the area's reserved dot directories.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from hashlib import blake2b

from .base import validate_blob_key

#: The workspace of an installation without sign-in, and of its first
#: administrator once sign-in is enabled.
OWNER_WORKSPACE_ID = "owner"
SYSTEM_AREA = "system/"
#: First directory of a workspace area → the origin the API names it by.
WORKSPACE_ORIGINS = {
    "create": "create",
    "workflows": "workflow",
    "edits": "edit",
    "redraw": "redraw",
    "compare": "compare",
    "batch": "batch",
}
#: First directory of the system area → origin: images rendered from the
#: node's prompt files, and idle generation.
SYSTEM_ORIGINS = {"source": "source", "idle": "idle"}
#: The node's prompt files (text, not images) sit beside their renders.
SYSTEM_PROMPTS = "prompts"
ORIGINS = frozenset({*WORKSPACE_ORIGINS.values(), *SYSTEM_ORIGINS.values()})
#: Origins whose images the gallery lists (comparison results have their own page).
GALLERY_ORIGINS = ORIGINS - {"compare"}
IMAGE_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".webp"})
CONTENT_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png", ".webp": "image/webp"}
THUMBNAILS = ".thumbnails"
FAVORITES = ".favorites"
TRASH = ".trash"

_WORKSPACE_PATTERN = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}")
_THUMBNAIL_PATTERN = re.compile(
    r"(?P<image_id>[0-9a-f]{32})-(?P<revision>[0-9a-f]{24})-(?P<side>[1-9][0-9]{0,3})\.webp"
)
_TRASH_ENTRY_PATTERN = re.compile(r"(?P<deleted>[0-9]{1,20})-(?P<image_id>[0-9a-f]{32})")


def workspace_area(workspace_id: str) -> str:
    if not _WORKSPACE_PATTERN.fullmatch(workspace_id):
        raise ValueError(f"invalid workspace ID: {workspace_id!r}")
    return f"workspaces/{workspace_id}/"


def area_origins(area: str) -> dict[str, str]:
    """First directory → origin of the images ``area`` holds."""
    return SYSTEM_ORIGINS if area == SYSTEM_AREA else WORKSPACE_ORIGINS


def image_id(area: str, path: str) -> str:
    """The stable ID of the image at ``path`` (below ``area``), unique across areas."""
    return blake2b(f"{area}{path}".encode(), digest_size=16).hexdigest()


def revision(etag: str) -> str:
    """A key-safe token for one version of an object, from its ETag."""
    return blake2b(etag.encode(), digest_size=12).hexdigest()


def is_image_name(name: str) -> bool:
    dot = name.rfind(".")
    return dot > 0 and name[dot:].lower() in IMAGE_SUFFIXES


def content_type(key: str) -> str:
    dot = key.rfind(".")
    return CONTENT_TYPES.get(key[dot:].lower(), "application/octet-stream") if dot >= 0 else "application/octet-stream"


@dataclass(frozen=True, slots=True)
class ImageKey:
    """An image key split into its area, its origin and its path in the area."""

    area: str
    origin: str
    path: str

    @property
    def key(self) -> str:
        return f"{self.area}{self.path}"

    @property
    def image_id(self) -> str:
        return image_id(self.area, self.path)

    @property
    def relative_path(self) -> str:
        """The path below the origin's directory."""
        return self.path.partition("/")[2]


def parse_image_key(key: str, area: str) -> ImageKey | None:
    """The origin and path of an image key in ``area``, or None for anything
    else (dot directories, inputs, files that are not images)."""
    if not key.startswith(area):
        return None
    path = key[len(area):]
    directory, _, rest = path.partition("/")
    origin = area_origins(area).get(directory)
    if (
        origin is None
        or not rest
        or any(part.startswith(".") for part in rest.split("/"))
        or not is_image_name(rest)
    ):
        return None
    return ImageKey(area, origin, path)


def thumbnail_prefix(area: str) -> str:
    return f"{area}{THUMBNAILS}/"


def thumbnail_key(area: str, image_id_: str, revision_: str, side: int) -> str:
    return validate_blob_key(
        f"{thumbnail_prefix(area)}{image_id_[:2]}/{image_id_}-{revision_}-{side}.webp"
    )


def parse_thumbnail_key(key: str) -> tuple[str, str, int] | None:
    """``(image_id, revision, side)`` of a thumbnail key."""
    match = _THUMBNAIL_PATTERN.fullmatch(key.rsplit("/", 1)[-1])
    if match is None:
        return None
    return match["image_id"], match["revision"], int(match["side"])


def favorite_prefix(area: str) -> str:
    return f"{area}{FAVORITES}/"


def favorite_key(area: str, image_id_: str) -> str:
    return validate_blob_key(f"{favorite_prefix(area)}{image_id_}")


def trash_prefix(area: str) -> str:
    return f"{area}{TRASH}/"


def trash_key(deleted_at_ns: int, image: ImageKey) -> str:
    """The key of a deleted image: its deletion time, ID and path in the area."""
    return validate_blob_key(f"{trash_prefix(image.area)}{deleted_at_ns}-{image.image_id}/{image.path}")


@dataclass(frozen=True, slots=True)
class TrashKey:
    key: str
    deleted_at_ns: int
    image: ImageKey


def parse_trash_key(key: str, area: str) -> TrashKey | None:
    prefix = trash_prefix(area)
    if not key.startswith(prefix):
        return None
    entry, _, path = key[len(prefix):].partition("/")
    match = _TRASH_ENTRY_PATTERN.fullmatch(entry)
    image = parse_image_key(f"{area}{path}", area) if match is not None else None
    if image is None or image.image_id != match["image_id"]:
        return None
    return TrashKey(key, int(match["deleted"]), image)
