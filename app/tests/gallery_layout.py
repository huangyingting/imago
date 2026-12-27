"""Test media trees laid out as the service lays out media-dir.

Tests write images where the service would (docs/architecture/storage.md): a
batch under the owner's ``batch/`` directory, Create renders under ``create/``
and idle renders in the system area. ``catalog_for`` takes the directories the
way the pre-store catalog did and builds the catalog over their media-dir.
"""

from __future__ import annotations

import os
from pathlib import Path

from imago.image_catalog import ImageCatalog
from imago.storage import outputs


def catalog_for(
    output_dir: str | os.PathLike,
    state_dir: str | os.PathLike,
    job_output_dir: str | os.PathLike | None = None,
    idle_output_dir: str | os.PathLike | None = None,
) -> ImageCatalog:
    """A catalog over the media-dir ``output_dir`` sits in."""
    media = outputs.unbound_root(Path(output_dir).expanduser().resolve())
    return ImageCatalog.on_disk(media, state_dir)


def key_of(catalog: ImageCatalog, path: str | os.PathLike) -> str:
    """The store key of a file a test wrote into the catalog's disk store."""
    return Path(path).expanduser().resolve().relative_to(catalog.blob_store.root).as_posix()


def batch_root(catalog: ImageCatalog) -> Path:
    """The owner's batch directory, where tests put prompt-batch renders."""
    return catalog.blob_store.root / "workspaces" / "owner" / "batch"


def thumbnail_file(catalog: ImageCatalog, image_id: str, max_side: int, **options) -> Path:
    """The file of a thumbnail the catalog keeps in its disk store."""
    key, _record, _side = catalog.thumbnail_blob(image_id, max_side, **options)
    return catalog.blob_store.root / key
