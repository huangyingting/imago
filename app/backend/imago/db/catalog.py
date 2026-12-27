"""DB-authoritative image catalog and soft-delete trash on SQLAlchemy Core + BlobStore.

Write order for every published image:
1. Upload the immutable image blob to ``BlobStore`` (write-once).
2. Encode and upload the primary WebP thumbnail blob to ``BlobStore`` (write-once).
3. Commit the ``images`` row in the control-plane database.

Reads (listing, search, pagination, favorites, trash) query only the database
and never call ``BlobStore.list()``.
"""

from __future__ import annotations

import io
import json
import logging
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from hashlib import blake2b
from pathlib import Path
from typing import Any
from urllib.parse import quote

from PIL import Image, ImageOps
from sqlalchemy import and_, delete, desc, func, or_, select, update

from ..image_description import CONTENT_TYPES_BY_FORMAT, open_image
from ..limits import ID_PATTERN, MAX_THUMBNAIL_SIDE, THUMBNAIL_SIDES
from ..metadata import manifest_from_image
from ..output_paths import comparison_run_id_from_subdir
from ..storage.base import (
    BlobAlreadyExistsError,
    BlobNotFoundError,
    BlobStore,
    BlobStream,
    image_blob_key,
    thumbnail_blob_key,
)
from .engine import ControlPlaneDatabase
from .schema import DEFAULT_WORKSPACE_ID, images

logger = logging.getLogger(__name__)

PRIMARY_THUMBNAIL_SIDE = 512
THUMBNAIL_WEBP_QUALITY = 85
THUMBNAIL_WEBP_METHOD = 4
TRASH_RETENTION_DAYS = 30
TRASH_RETENTION_NS = TRASH_RETENTION_DAYS * 86_400 * 1_000_000_000


def encode_webp_thumbnail(
    source: bytes | Path,
    max_side: int = PRIMARY_THUMBNAIL_SIDE,
    *,
    quality: int = THUMBNAIL_WEBP_QUALITY,
    method: int = THUMBNAIL_WEBP_METHOD,
) -> bytes:
    """Decode ``source`` (image bytes or path) and encode a WebP thumbnail."""
    stream = io.BytesIO(source) if isinstance(source, (bytes, bytearray, memoryview)) else source
    with open_image(stream) as opened:
        try:
            opened.draft("RGB", (max_side, max_side))
            image = ImageOps.exif_transpose(opened)
        except ValueError as exc:
            raise OSError(f"image cannot be decoded: {exc}") from exc
        image.thumbnail((max_side, max_side), resample=Image.Resampling.LANCZOS)
        if image.mode not in {"RGB", "RGBA"}:
            transparent = "A" in image.getbands() or "transparency" in image.info
            image = image.convert("RGBA" if transparent else "RGB")
        buf = io.BytesIO()
        image.save(buf, format="WEBP", quality=quality, method=method)
        return buf.getvalue()


def inspect_image_bytes(raw: bytes) -> tuple[int, int, str, dict[str, Any] | None, str | None]:
    """Read dimensions, format, and optional generation manifest from image bytes."""
    with open_image(io.BytesIO(raw)) as img:
        width, height = img.size
        fmt = img.format or ""
        try:
            manifest = manifest_from_image(img)
            meta_err = None
        except (OSError, ValueError) as exc:
            manifest = None
            meta_err = str(exc)
    if fmt not in {"PNG", "JPEG", "WEBP"} or width < 1 or height < 1:
        raise ValueError(f"unsupported image format or dimensions: {fmt!r} {width}x{height}")
    return width, height, fmt, manifest, meta_err


def metadata_search_fields(manifest: dict[str, Any]) -> list[str]:
    fields: list[str] = []
    prompt = manifest.get("prompt")
    if isinstance(prompt, dict):
        for key in ("positive", "rendered_positive", "negative"):
            value = prompt.get(key)
            if isinstance(value, str):
                fields.append(value)
    models = manifest.get("models")
    if isinstance(models, dict):
        fields.extend(value for value in models.values() if isinstance(value, str))
        loras = models.get("loras")
        if isinstance(loras, list):
            for lora in loras:
                if isinstance(lora, dict) and isinstance(lora.get("name"), str):
                    fields.append(lora["name"])
    return fields


def build_search_text(
    *,
    relative_path: str,
    image_format: str,
    origin: str,
    width: int,
    height: int,
    manifest: dict[str, Any] | None,
) -> str:
    origin_alias = {"source": "source", "job": "studio", "idle": "idle"}.get(origin, origin)
    fields = [
        relative_path,
        image_format,
        origin,
        origin_alias,
        f"{width}x{height}",
    ]
    if manifest is not None:
        fields.extend(metadata_search_fields(manifest))
    return "\n".join(fields).casefold()


def image_id_for_path(relative_path: str, origin: str = "source") -> str:
    identity = relative_path if origin == "source" else f"{origin}\0{relative_path}"
    return blake2b(identity.encode(), digest_size=16).hexdigest()


def revision_for_bytes(raw: bytes) -> str:
    return blake2b(raw, digest_size=12).hexdigest()


def format_extension(image_format: str) -> str:
    upper = image_format.upper()
    if upper == "JPEG":
        return "jpg"
    if upper == "PNG":
        return "png"
    if upper == "WEBP":
        return "webp"
    raise ValueError(f"unsupported format: {image_format!r}")


@dataclass(frozen=True)
class CatalogImageRow:
    """Authoritative database representation of a catalogued image."""

    image_id: str
    workspace_id: str
    owner_user_id: str | None
    job_id: str | None
    origin: str
    relative_path: str
    blob_key: str
    thumbnail_key: str | None
    thumbnail_keys: dict[int, str]
    revision: str
    image_format: str
    content_type: str
    size: int
    width: int
    height: int
    favorite: bool
    favorited_at: datetime | None
    generation_data_json: str | None
    search_text: str
    visible_in_gallery: bool
    created_at: datetime
    modified_at_ns: int
    deleted_at: datetime | None
    deleted_at_ns: int | None
    trash_entry_id: str | None
    source_fs_path: str | None
    source_fs_identity: str | None

    @property
    def filename(self) -> str:
        return Path(self.relative_path).name

    def as_json(self, *, favorite: bool | None = None) -> dict[str, Any]:
        seconds, nanoseconds = divmod(self.modified_at_ns, 1_000_000_000)
        modified = (
            datetime.fromtimestamp(seconds, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S")
            + f".{nanoseconds:09d}+00:00"
        )
        base = f"/v1/images/{self.image_id}"
        payload: dict[str, Any] = {
            "id": self.image_id,
            "revision": self.revision,
            "origin": self.origin,
            "path": self.relative_path,
            "width": self.width,
            "height": self.height,
            "format": self.image_format.lower(),
            "size": self.size,
            "modified_at": modified,
            "urls": {
                "image": f"{base}?rev={quote(self.revision, safe='')}",
                "thumbnail": f"{base}/thumbnail",
                "generation_data": f"{base}/generation-data",
            },
        }
        if favorite is not None:
            payload["favorite"] = favorite
        return payload


def _parse_thumb_keys(raw: str | None) -> dict[int, str]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    if not isinstance(parsed, dict):
        return {}
    result: dict[int, str] = {}
    for k, v in parsed.items():
        try:
            side = int(k)
        except (TypeError, ValueError):
            continue
        if isinstance(v, str) and v:
            result[side] = v
    return result


def _row_to_model(row: Any) -> CatalogImageRow:
    return CatalogImageRow(
        image_id=row.id,
        workspace_id=row.workspace_id,
        owner_user_id=row.owner_user_id,
        job_id=row.job_id,
        origin=row.origin,
        relative_path=row.relative_path,
        blob_key=row.blob_key,
        thumbnail_key=row.thumbnail_key,
        thumbnail_keys=_parse_thumb_keys(row.thumbnail_keys_json),
        revision=row.revision,
        image_format=row.format,
        content_type=row.content_type,
        size=int(row.size_bytes),
        width=int(row.width),
        height=int(row.height),
        favorite=bool(row.favorite),
        favorited_at=row.favorited_at,
        generation_data_json=row.generation_data_json,
        search_text=row.search_text or "",
        visible_in_gallery=bool(row.visible_in_gallery),
        created_at=row.created_at,
        modified_at_ns=int(row.modified_at_ns),
        deleted_at=row.deleted_at,
        deleted_at_ns=int(row.deleted_at_ns) if row.deleted_at_ns is not None else None,
        trash_entry_id=row.trash_entry_id,
        source_fs_path=row.source_fs_path,
        source_fs_identity=row.source_fs_identity,
    )


class CatalogRepository:
    """SQLAlchemy Core + BlobStore repository for images and soft-delete trash."""

    def __init__(
        self,
        db: ControlPlaneDatabase,
        blob_store: BlobStore,
        *,
        default_workspace_id: str = DEFAULT_WORKSPACE_ID,
    ) -> None:
        self.db = db
        self.blob_store = blob_store
        self.default_workspace_id = default_workspace_id

    def publish(
        self,
        *,
        raw_bytes: bytes,
        relative_path: str,
        origin: str = "job",
        workspace_id: str | None = None,
        owner_user_id: str | None = None,
        job_id: str | None = None,
        image_id: str | None = None,
        revision: str | None = None,
        modified_at_ns: int | None = None,
        source_fs_path: str | None = None,
        source_fs_identity: str | None = None,
        generate_thumbnail: bool = True,
        inspected: tuple[int, int, str, dict[str, Any] | None] | None = None,
    ) -> CatalogImageRow:
        """Upload image + WebP thumbnail blobs first, then commit the DB row."""
        ws_id = workspace_id or self.default_workspace_id
        if inspected is not None:
            width, height, fmt, manifest = inspected
        else:
            width, height, fmt, manifest, _meta_err = inspect_image_bytes(raw_bytes)
        content_type = CONTENT_TYPES_BY_FORMAT[fmt]
        ext = format_extension(fmt)
        img_id = image_id or image_id_for_path(relative_path, origin)
        rev = revision or revision_for_bytes(raw_bytes)
        mtime_ns = modified_at_ns if modified_at_ns is not None else time.time_ns()
        now = datetime.now(timezone.utc)

        b_key = image_blob_key(ws_id, img_id, ext, revision=rev)
        try:
            self.blob_store.put(b_key, raw_bytes, content_type)
        except BlobAlreadyExistsError:
            # Identical immutable (image_id, revision) blob is already stored.
            pass

        thumb_key: str | None = None
        thumb_map: dict[int, str] = {}
        if generate_thumbnail:
            thumb_bytes = encode_webp_thumbnail(raw_bytes, PRIMARY_THUMBNAIL_SIDE)
            thumb_key = thumbnail_blob_key(ws_id, img_id, PRIMARY_THUMBNAIL_SIDE, revision=rev)
            try:
                self.blob_store.put(thumb_key, thumb_bytes, "image/webp")
            except BlobAlreadyExistsError:
                pass
            thumb_map[PRIMARY_THUMBNAIL_SIDE] = thumb_key

        visible = not (
            origin == "job" and comparison_run_id_from_subdir(relative_path) is not None
        )
        search_text = build_search_text(
            relative_path=relative_path,
            image_format=fmt,
            origin=origin,
            width=width,
            height=height,
            manifest=manifest,
        )
        manifest_json = json.dumps(manifest) if manifest is not None else None
        thumb_json = json.dumps({str(k): v for k, v in thumb_map.items()})

        values = {
            "id": img_id,
            "workspace_id": ws_id,
            "owner_user_id": owner_user_id,
            "job_id": job_id,
            "origin": origin,
            "relative_path": relative_path,
            "blob_key": b_key,
            "thumbnail_key": thumb_key,
            "thumbnail_keys_json": thumb_json,
            "revision": rev,
            "format": fmt,
            "content_type": content_type,
            "size_bytes": len(raw_bytes),
            "width": width,
            "height": height,
            "generation_data_json": manifest_json,
            "search_text": search_text,
            "visible_in_gallery": visible,
            "created_at": now,
            "modified_at_ns": mtime_ns,
            "deleted_at": None,
            "deleted_at_ns": None,
            "trash_entry_id": None,
            "source_fs_path": source_fs_path,
            "source_fs_identity": source_fs_identity,
        }

        old_blobs_to_cleanup: set[str] = set()
        with self.db.begin() as conn:
            existing = conn.execute(select(images).where(images.c.id == img_id)).first()
            if existing is None:
                values["favorite"] = False
                values["favorited_at"] = None
                conn.execute(images.insert().values(**values))
            else:
                if existing.blob_key != b_key:
                    old_blobs_to_cleanup.add(existing.blob_key)
                for old_tk in _parse_thumb_keys(existing.thumbnail_keys_json).values():
                    if old_tk not in thumb_map.values():
                        old_blobs_to_cleanup.add(old_tk)
                update_values = {
                    k: v
                    for k, v in values.items()
                    if k not in {"id", "created_at"}
                }
                conn.execute(
                    update(images).where(images.c.id == img_id).values(**update_values)
                )
            saved = conn.execute(select(images).where(images.c.id == img_id)).one()

        for old_key in old_blobs_to_cleanup:
            try:
                self.blob_store.delete(old_key)
            except OSError:
                pass
        return _row_to_model(saved)

    def ensure_thumbnail_blob(
        self,
        row: CatalogImageRow,
        max_side: int,
    ) -> str:
        """Return the blob key for ``max_side`` WebP thumbnail, encoding and storing if missing."""
        side = next(s for s in THUMBNAIL_SIDES if s >= max_side)
        existing_key = row.thumbnail_keys.get(side)
        if existing_key and self.blob_store.head(existing_key) is not None:
            return existing_key

        # Prefer downscaling from an existing larger thumbnail blob when available.
        source_key = row.blob_key
        for candidate_side in sorted(row.thumbnail_keys):
            if candidate_side > side:
                candidate = row.thumbnail_keys[candidate_side]
                if self.blob_store.head(candidate) is not None:
                    source_key = candidate
                    break

        with self.blob_store.open(source_key) as stream:
            source_bytes = stream.read_all()
        thumb_bytes = encode_webp_thumbnail(source_bytes, side)
        new_key = thumbnail_blob_key(row.workspace_id, row.image_id, side, revision=row.revision)
        try:
            self.blob_store.put(new_key, thumb_bytes, "image/webp")
        except BlobAlreadyExistsError:
            pass

        with self.db.begin() as conn:
            current = conn.execute(
                select(images.c.thumbnail_keys_json, images.c.thumbnail_key).where(
                    images.c.id == row.image_id,
                    images.c.revision == row.revision,
                )
            ).first()
            if current is not None:
                merged = _parse_thumb_keys(current.thumbnail_keys_json)
                merged[side] = new_key
                primary = current.thumbnail_key or (
                    new_key if side == PRIMARY_THUMBNAIL_SIDE else None
                )
                conn.execute(
                    update(images)
                    .where(images.c.id == row.image_id, images.c.revision == row.revision)
                    .values(
                        thumbnail_key=primary,
                        thumbnail_keys_json=json.dumps({str(k): v for k, v in merged.items()}),
                    )
                )
        return new_key

    def get(
        self,
        image_id: str,
        *,
        workspace_id: str | None = None,
        revision: str | None = None,
        include_deleted: bool = False,
    ) -> CatalogImageRow | None:
        ws_id = workspace_id or self.default_workspace_id
        clauses = [images.c.id == image_id, images.c.workspace_id == ws_id]
        if not include_deleted:
            clauses.append(images.c.deleted_at.is_(None))
        if revision is not None:
            clauses.append(images.c.revision == revision)
        with self.db.connect() as conn:
            row = conn.execute(select(images).where(and_(*clauses))).first()
        return _row_to_model(row) if row is not None else None

    def get_by_source_path(
        self,
        origin: str,
        relative_path: str,
        *,
        workspace_id: str | None = None,
        include_deleted: bool = False,
    ) -> CatalogImageRow | None:
        ws_id = workspace_id or self.default_workspace_id
        clauses = [
            images.c.workspace_id == ws_id,
            images.c.origin == origin,
            images.c.relative_path == relative_path,
        ]
        if not include_deleted:
            clauses.append(images.c.deleted_at.is_(None))
        with self.db.connect() as conn:
            row = conn.execute(select(images).where(and_(*clauses))).first()
        return _row_to_model(row) if row is not None else None

    def list_all_active(self, *, workspace_id: str | None = None) -> list[CatalogImageRow]:
        ws_id = workspace_id or self.default_workspace_id
        with self.db.connect() as conn:
            rows = conn.execute(
                select(images)
                .where(
                    images.c.workspace_id == ws_id,
                    images.c.deleted_at.is_(None),
                )
                .order_by(
                    desc(images.c.modified_at_ns),
                    desc(images.c.origin),
                    desc(images.c.relative_path),
                )
            ).all()
        return [_row_to_model(r) for r in rows]

    def search(
        self,
        *,
        workspace_id: str | None = None,
        limit: int = 50,
        cursor: str | None = None,
        terms: tuple[str, ...] = (),
        origin: str | None = None,
        favorite_only: bool = False,
        favorite_ids: frozenset[str] | None = None,
    ) -> tuple[list[CatalogImageRow], str | None, int]:
        """Authoritative DB search/pagination; never touches BlobStore.list()."""
        ws_id = workspace_id or self.default_workspace_id
        clauses = [
            images.c.workspace_id == ws_id,
            images.c.deleted_at.is_(None),
            images.c.visible_in_gallery.is_(True),
        ]
        if origin is not None:
            clauses.append(images.c.origin == origin)
        if favorite_only:
            if favorite_ids is not None:
                if not favorite_ids:
                    return [], None, 0
                clauses.append(
                    or_(images.c.favorite.is_(True), images.c.id.in_(list(favorite_ids)))
                )
            else:
                clauses.append(images.c.favorite.is_(True))
        for term in terms:
            clauses.append(images.c.search_text.contains(term, autoescape=True))

        where_clause = and_(*clauses)
        order_cols = (
            desc(images.c.modified_at_ns),
            desc(images.c.origin),
            desc(images.c.relative_path),
        )

        with self.db.connect() as conn:
            total = int(
                conn.execute(select(func.count()).select_from(images).where(where_clause)).scalar_one()
            )
            if total == 0:
                if cursor is not None:
                    raise ValueError("cursor no longer exists")
                return [], None, 0

            query = select(images).where(where_clause)
            if cursor is not None:
                cursor_row = conn.execute(
                    select(
                        images.c.modified_at_ns,
                        images.c.origin,
                        images.c.relative_path,
                    ).where(where_clause, images.c.id == cursor)
                ).first()
                if cursor_row is None:
                    raise ValueError("cursor no longer exists")
                c_mtime, c_origin, c_rel = (
                    cursor_row.modified_at_ns,
                    cursor_row.origin,
                    cursor_row.relative_path,
                )
                # Keyset pagination matching (modified_at_ns DESC, origin DESC, relative_path DESC).
                query = query.where(
                    or_(
                        images.c.modified_at_ns < c_mtime,
                        and_(
                            images.c.modified_at_ns == c_mtime,
                            images.c.origin < c_origin,
                        ),
                        and_(
                            images.c.modified_at_ns == c_mtime,
                            images.c.origin == c_origin,
                            images.c.relative_path < c_rel,
                        ),
                    )
                )
            fetched = conn.execute(
                query.order_by(*order_cols).limit(limit + 1)
            ).all()

        has_more = len(fetched) > limit
        page_rows = [_row_to_model(r) for r in fetched[:limit]]
        next_cursor = page_rows[-1].image_id if has_more and page_rows else None
        return page_rows, next_cursor, total

    def count_visible(
        self,
        image_ids: Iterable[str] | None = None,
        *,
        workspace_id: str | None = None,
        favorites_only: bool = False,
    ) -> int:
        ws_id = workspace_id or self.default_workspace_id
        clauses = [
            images.c.workspace_id == ws_id,
            images.c.deleted_at.is_(None),
            images.c.visible_in_gallery.is_(True),
        ]
        if favorites_only:
            clauses.append(images.c.favorite.is_(True))
        if image_ids is not None:
            id_list = list(image_ids)
            if not id_list:
                return 0
            clauses.append(images.c.id.in_(id_list))
        with self.db.connect() as conn:
            return int(
                conn.execute(
                    select(func.count()).select_from(images).where(and_(*clauses))
                ).scalar_one()
            )

    def set_favorite(
        self,
        image_id: str,
        favorite: bool,
        *,
        workspace_id: str | None = None,
    ) -> bool:
        ws_id = workspace_id or self.default_workspace_id
        now = datetime.now(timezone.utc) if favorite else None
        with self.db.begin() as conn:
            result = conn.execute(
                update(images)
                .where(
                    images.c.id == image_id,
                    images.c.workspace_id == ws_id,
                    images.c.deleted_at.is_(None),
                )
                .values(favorite=favorite, favorited_at=now)
            )
            return result.rowcount > 0

    def update_source_fs_identity(
        self,
        image_id: str,
        source_fs_path: str | None,
        source_fs_identity: str | None,
        *,
        workspace_id: str | None = None,
    ) -> None:
        ws_id = workspace_id or self.default_workspace_id
        with self.db.begin() as conn:
            conn.execute(
                update(images)
                .where(images.c.id == image_id, images.c.workspace_id == ws_id)
                .values(
                    source_fs_path=source_fs_path,
                    source_fs_identity=source_fs_identity,
                )
            )

    def soft_delete(
        self,
        image_id: str,
        *,
        favorite: bool | None = None,
        workspace_id: str | None = None,
    ) -> CatalogImageRow | None:
        """Soft-delete an active image by stamping ``deleted_at`` and ``trash_entry_id``."""
        ws_id = workspace_id or self.default_workspace_id
        now = datetime.now(timezone.utc)
        now_ns = time.time_ns()
        with self.db.begin() as conn:
            row = conn.execute(
                select(images).where(
                    images.c.id == image_id,
                    images.c.workspace_id == ws_id,
                    images.c.deleted_at.is_(None),
                )
            ).first()
            if row is None:
                return None
            entry_id = f"{row.origin}-{now_ns}-{row.id}"
            values: dict[str, Any] = {
                "deleted_at": now,
                "deleted_at_ns": now_ns,
                "trash_entry_id": entry_id,
            }
            if favorite is not None:
                values["favorite"] = bool(favorite)
            conn.execute(
                update(images).where(images.c.id == image_id).values(**values)
            )
            updated = conn.execute(select(images).where(images.c.id == image_id)).one()
        return _row_to_model(updated)

    def hard_delete_row_and_blobs(self, image_id: str, *, workspace_id: str | None = None) -> bool:
        """Permanently remove a DB row and its image + thumbnail blobs."""
        ws_id = workspace_id or self.default_workspace_id
        with self.db.begin() as conn:
            row = conn.execute(
                select(images).where(images.c.id == image_id, images.c.workspace_id == ws_id)
            ).first()
            if row is None:
                return False
            conn.execute(delete(images).where(images.c.id == image_id))
        keys = {row.blob_key}
        if row.thumbnail_key:
            keys.add(row.thumbnail_key)
        keys.update(_parse_thumb_keys(row.thumbnail_keys_json).values())
        for key in keys:
            try:
                self.blob_store.delete(key)
            except OSError as exc:
                logger.warning("could not delete blob %s: %s", key, exc)
        return True

    # --- Soft-delete Trash operations ---

    def list_trash(self, *, workspace_id: str | None = None) -> list[CatalogImageRow]:
        ws_id = workspace_id or self.default_workspace_id
        with self.db.connect() as conn:
            rows = conn.execute(
                select(images)
                .where(
                    images.c.workspace_id == ws_id,
                    images.c.deleted_at.is_not(None),
                )
                .order_by(desc(images.c.deleted_at_ns), desc(images.c.id))
            ).all()
        return [_row_to_model(r) for r in rows]

    def get_trash_entry(
        self,
        entry_id: str,
        *,
        workspace_id: str | None = None,
    ) -> CatalogImageRow | None:
        ws_id = workspace_id or self.default_workspace_id
        with self.db.connect() as conn:
            row = conn.execute(
                select(images).where(
                    images.c.workspace_id == ws_id,
                    images.c.trash_entry_id == entry_id,
                    images.c.deleted_at.is_not(None),
                )
            ).first()
        return _row_to_model(row) if row is not None else None

    def restore_trash_entries(
        self,
        entry_ids: Iterable[str],
        *,
        workspace_id: str | None = None,
        conflict_check: Any | None = None,
    ) -> tuple[list[CatalogImageRow], list[str], list[str]]:
        """Clear ``deleted_at`` on requested trash entries unless path is taken."""
        ws_id = workspace_id or self.default_workspace_id
        restored: list[CatalogImageRow] = []
        missing: list[str] = []
        conflicts: list[str] = []
        for entry_id in entry_ids:
            with self.db.begin() as conn:
                row = conn.execute(
                    select(images).where(
                        images.c.workspace_id == ws_id,
                        images.c.trash_entry_id == entry_id,
                        images.c.deleted_at.is_not(None),
                    )
                ).first()
                if row is None:
                    missing.append(entry_id)
                    continue
                model = _row_to_model(row)
                active_same_path = conn.execute(
                    select(images.c.id).where(
                        images.c.workspace_id == ws_id,
                        images.c.origin == row.origin,
                        images.c.relative_path == row.relative_path,
                        images.c.deleted_at.is_(None),
                        images.c.id != row.id,
                    )
                ).first()
                if active_same_path is not None or (
                    conflict_check is not None and conflict_check(model)
                ):
                    conflicts.append(entry_id)
                    continue
                conn.execute(
                    update(images)
                    .where(images.c.id == row.id)
                    .values(deleted_at=None, deleted_at_ns=None, trash_entry_id=None)
                )
                updated = conn.execute(select(images).where(images.c.id == row.id)).one()
                restored.append(_row_to_model(updated))
        return restored, missing, conflicts

    def purge_trash_entries(
        self,
        entry_ids: Iterable[str],
        *,
        workspace_id: str | None = None,
    ) -> tuple[list[str], list[str]]:
        ws_id = workspace_id or self.default_workspace_id
        purged: list[str] = []
        missing: list[str] = []
        blobs_to_delete: list[str] = []
        for entry_id in entry_ids:
            with self.db.begin() as conn:
                row = conn.execute(
                    select(images).where(
                        images.c.workspace_id == ws_id,
                        images.c.trash_entry_id == entry_id,
                        images.c.deleted_at.is_not(None),
                    )
                ).first()
                if row is None:
                    missing.append(entry_id)
                    continue
                conn.execute(delete(images).where(images.c.id == row.id))
                purged.append(entry_id)
                blobs_to_delete.append(row.blob_key)
                if row.thumbnail_key:
                    blobs_to_delete.append(row.thumbnail_key)
                blobs_to_delete.extend(_parse_thumb_keys(row.thumbnail_keys_json).values())
        for key in set(blobs_to_delete):
            try:
                self.blob_store.delete(key)
            except OSError as exc:
                logger.warning("could not delete purged blob %s: %s", key, exc)
        return purged, missing

    def purge_all_trash(self, *, workspace_id: str | None = None) -> int:
        ws_id = workspace_id or self.default_workspace_id
        blobs_to_delete: list[str] = []
        with self.db.begin() as conn:
            rows = conn.execute(
                select(
                    images.c.id,
                    images.c.blob_key,
                    images.c.thumbnail_key,
                    images.c.thumbnail_keys_json,
                ).where(
                    images.c.workspace_id == ws_id,
                    images.c.deleted_at.is_not(None),
                )
            ).all()
            if not rows:
                return 0
            conn.execute(
                delete(images).where(images.c.id.in_([r.id for r in rows]))
            )
            for r in rows:
                blobs_to_delete.append(r.blob_key)
                if r.thumbnail_key:
                    blobs_to_delete.append(r.thumbnail_key)
                blobs_to_delete.extend(_parse_thumb_keys(r.thumbnail_keys_json).values())
        for key in set(blobs_to_delete):
            try:
                self.blob_store.delete(key)
            except OSError as exc:
                logger.warning("could not delete emptied trash blob %s: %s", key, exc)
        return len(rows)

    def purge_expired_trash(
        self,
        *,
        now_ns: int | None = None,
        workspace_id: str | None = None,
    ) -> int:
        current_ns = time.time_ns() if now_ns is None else now_ns
        cutoff_ns = current_ns - TRASH_RETENTION_NS
        clauses = [
            images.c.deleted_at.is_not(None),
            images.c.deleted_at_ns <= cutoff_ns,
        ]
        if workspace_id is not None:
            clauses.append(images.c.workspace_id == workspace_id)
        blobs_to_delete: list[str] = []
        with self.db.begin() as conn:
            rows = conn.execute(
                select(
                    images.c.id,
                    images.c.blob_key,
                    images.c.thumbnail_key,
                    images.c.thumbnail_keys_json,
                ).where(and_(*clauses))
            ).all()
            if not rows:
                return 0
            conn.execute(
                delete(images).where(images.c.id.in_([r.id for r in rows]))
            )
            for r in rows:
                blobs_to_delete.append(r.blob_key)
                if r.thumbnail_key:
                    blobs_to_delete.append(r.thumbnail_key)
                blobs_to_delete.extend(_parse_thumb_keys(r.thumbnail_keys_json).values())
        for key in set(blobs_to_delete):
            try:
                self.blob_store.delete(key)
            except OSError as exc:
                logger.warning("could not delete expired trash blob %s: %s", key, exc)
        return len(rows)

    def record_thumbnail_key(
        self,
        image_id: str,
        revision: str,
        side: int,
        blob_key: str,
    ) -> None:
        with self.db.begin() as conn:
            current = conn.execute(
                select(images.c.thumbnail_keys_json, images.c.thumbnail_key).where(
                    images.c.id == image_id,
                    images.c.revision == revision,
                )
            ).first()
            if current is not None:
                merged = _parse_thumb_keys(current.thumbnail_keys_json)
                merged[side] = blob_key
                primary = current.thumbnail_key or (
                    blob_key if side == PRIMARY_THUMBNAIL_SIDE else None
                )
                conn.execute(
                    update(images)
                    .where(images.c.id == image_id, images.c.revision == revision)
                    .values(
                        thumbnail_key=primary,
                        thumbnail_keys_json=json.dumps({str(k): v for k, v in merged.items()}),
                    )
                )

    def open_blob(
        self,
        key: str,
        byte_range: tuple[int, int] | None = None,
    ) -> BlobStream:
        return self.blob_store.open(key, byte_range=byte_range)
