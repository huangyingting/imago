"""Durable, normalized image inputs for submitted Identity Edit jobs."""

from __future__ import annotations

import io
import logging
import os
import re
import threading
from contextlib import contextmanager
from dataclasses import dataclass
from hashlib import blake2b
from pathlib import Path
from typing import Any, Callable, Collection, Iterator, Mapping

from PIL import Image, ImageOps

from .limits import ID_PATTERN
from .image_description import CONTENT_TYPES_BY_FORMAT, decode_upload, open_image
from .image_quality import analyze_image_quality
from .state import atomic_file


REFERENCE_DIRECTORY = "identity-references"
REFERENCE_THUMBNAIL_DIRECTORY = ".thumbnails"
REFERENCE_ID_PATTERN = re.compile(ID_PATTERN)
MAX_REFERENCE_SIDE = 2_048
MAX_RECENT_REFERENCES = 24
MAX_STORED_REFERENCES = 512
REFERENCE_THUMBNAIL_SIDE = 128

logger = logging.getLogger(__name__)


class InvalidIdentityReference(ValueError):
    """Raised when an Identity Edit reference is invalid or unavailable."""


def reference_id(data: bytes) -> str:
    """The ID of a stored reference: the digest of its normalized PNG."""
    return blake2b(data, digest_size=16).hexdigest()


@dataclass(frozen=True)
class IdentityReference:
    """One normalized reference persisted in the service state directory."""

    reference_id: str
    path: Path
    width: int
    height: int
    source_width: int
    source_height: int
    quality: Mapping[str, Any] | None = None

    def as_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.reference_id,
            "width": self.width,
            "height": self.height,
            "source_width": self.source_width,
            "source_height": self.source_height,
            "resized": (
                self.width != self.source_width
                or self.height != self.source_height
            ),
            "url": f"/v1/identity-references/{self.reference_id}",
            "thumbnail_url": (
                f"/v1/identity-references/{self.reference_id}/thumbnail"
            ),
        }
        if self.quality is not None:
            payload["quality"] = self.quality
        return payload


class IdentityReferenceStore:
    """Validate and persist browser uploads without exposing server paths."""

    def __init__(
        self,
        state_dir: str | os.PathLike,
        protected_reference_ids: Callable[[], Collection[str]] | None = None,
    ):
        self.root = (
            Path(state_dir).expanduser().resolve() / REFERENCE_DIRECTORY
        )
        self._protected_reference_ids = protected_reference_ids
        self._write_lock = threading.RLock()

    @contextmanager
    def submission_guard(self) -> Iterator[None]:
        """Prevent pruning while a job validates and commits reference IDs."""

        with self._write_lock:
            yield

    @staticmethod
    def _normalize(
        data: bytes,
        content_type: str,
    ) -> tuple[bytes, tuple[int, int], tuple[int, int], dict[str, Any]]:
        transposed = decode_upload(data, content_type, error=InvalidIdentityReference)
        source_size = transposed.size
        if "A" in transposed.getbands():
            rgba = transposed.convert("RGBA")
            background = Image.new("RGBA", rgba.size, "white")
            normalized = Image.alpha_composite(background, rgba).convert("RGB")
        else:
            normalized = transposed.convert("RGB")

        resized = False
        if max(normalized.size) > MAX_REFERENCE_SIDE:
            normalized.thumbnail(
                (MAX_REFERENCE_SIDE, MAX_REFERENCE_SIDE),
                Image.Resampling.LANCZOS,
            )
            resized = True
        quality = analyze_image_quality(
            normalized,
            source_size=source_size,
            kind="source",
            resized=resized,
        )
        encoded = io.BytesIO()
        normalized.save(encoded, format="PNG", compress_level=6)
        return encoded.getvalue(), normalized.size, source_size, quality

    def put(self, data: bytes, content_type: str) -> IdentityReference:
        """Normalize an upload and persist one deduplicated local reference."""
        normalized, size, source_size, quality = self._normalize(data, content_type)
        return self._store(normalized, size, source_size, quality=quality)

    def put_file(self, path: Path, kind: str | None = None, *, max_side: int | None = None) -> IdentityReference:
        """Store an image file (a gallery image or a job output) as a
        reference, or as an edit ``kind`` upload, in the format it holds."""
        try:
            data = path.read_bytes()
            with open_image(data) as opened:
                image_format = opened.format
        except OSError as exc:
            raise InvalidIdentityReference(f"image could not be read: {exc}") from exc
        content_type = CONTENT_TYPES_BY_FORMAT.get(image_format or "")
        if content_type is None:
            raise InvalidIdentityReference(f"unsupported image format {image_format!r}")
        if kind is None:
            return self.put(data, content_type)
        return self.put_edit(data, content_type, kind, max_side=max_side)

    def put_edit(
        self,
        data: bytes,
        content_type: str,
        kind: str,
        *,
        max_side: int | None = None,
    ) -> IdentityReference:
        if kind not in {"source", "mask"}:
            raise InvalidIdentityReference("edit upload kind must be source or mask")
        if max_side is not None and (isinstance(max_side, bool) or max_side < 64):
            raise InvalidIdentityReference("max_side must be at least 64 pixels")
        # The pixel limit is checked before the upload is decoded.
        transposed = decode_upload(data, content_type, error=InvalidIdentityReference)
        size = transposed.size
        if kind == "mask":
            if "A" in transposed.getbands() and transposed.getchannel("A").getextrema() != (255, 255):
                normalized = transposed.getchannel("A")
            else:
                normalized = transposed.convert("L")
        else:
            normalized = transposed.convert("RGBA" if "A" in transposed.getbands() else "RGB")
        resized = False
        if max_side is not None and max(normalized.size) > max_side:
            resampler = (
                Image.Resampling.BILINEAR
                if kind == "mask"
                else Image.Resampling.LANCZOS
            )
            normalized.thumbnail((max_side, max_side), resampler)
            resized = True
        quality = analyze_image_quality(
            normalized,
            source_size=size,
            kind=kind,
            resized=resized,
        )
        output = io.BytesIO()
        normalized.save(output, format="PNG", compress_level=6)
        return self._store(output.getvalue(), normalized.size, size, quality=quality)

    def _store(
        self,
        normalized: bytes,
        size: tuple[int, int],
        source_size: tuple[int, int],
        *,
        quality: Mapping[str, Any] | None = None,
    ) -> IdentityReference:
        stored_id = reference_id(normalized)
        path = self.root / f"{stored_id}.png"
        with self._write_lock:
            self.root.mkdir(parents=True, exist_ok=True)
            if not path.is_file():
                with atomic_file(path) as temporary:
                    temporary.write_bytes(normalized)
            else:
                os.utime(path)
            self._prune_locked(stored_id)
        return IdentityReference(
            reference_id=stored_id,
            path=path,
            width=size[0],
            height=size[1],
            source_width=source_size[0],
            source_height=source_size[1],
            quality=quality,
        )

    def _stored_newest_first(self) -> list[tuple[int, Path]]:
        """Every stored reference PNG with its modification time, newest first."""
        candidates: list[tuple[int, Path]] = []
        for path in self.root.iterdir():
            if path.suffix != ".png" or REFERENCE_ID_PATTERN.fullmatch(path.stem) is None:
                continue
            try:
                if path.is_symlink() or not path.is_file():
                    continue
                candidates.append((path.stat().st_mtime_ns, path))
            except OSError as exc:
                logger.warning("could not inspect identity reference %s: %s", path, exc)
        candidates.sort(key=lambda item: (item[0], item[1].name), reverse=True)
        return candidates

    def _prune_locked(self, stored_id: str) -> None:
        """Bound reusable history while preserving ``stored_id`` and active
        job inputs, which are only gathered once the bound is passed."""

        candidates = self._stored_newest_first()
        if len(candidates) <= MAX_STORED_REFERENCES:
            return
        retained = {
            path.stem for _modified, path in candidates[:MAX_STORED_REFERENCES]
        }
        retained.add(stored_id)
        if self._protected_reference_ids is not None:
            retained.update(self._protected_reference_ids())
        for _modified, path in candidates:
            if path.stem in retained:
                continue
            try:
                path.unlink()
                (
                    self.root
                    / REFERENCE_THUMBNAIL_DIRECTORY
                    / f"{path.stem}.webp"
                ).unlink(missing_ok=True)
            except OSError as exc:
                logger.warning(
                    "could not prune identity reference %s: %s",
                    path,
                    exc,
                )

    def list_recent(
        self,
        limit: int = MAX_RECENT_REFERENCES,
    ) -> list[IdentityReference]:
        """Return the most recently uploaded prepared references."""

        if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1:
            raise ValueError("identity reference limit must be a positive integer")
        try:
            candidates = self._stored_newest_first()
        except FileNotFoundError:
            return []

        references: list[IdentityReference] = []
        for _modified, path in candidates:
            try:
                with open_image(path) as image:
                    if image.format != "PNG" or getattr(image, "n_frames", 1) != 1:
                        raise InvalidIdentityReference(
                            "stored identity reference is not a static PNG"
                        )
                    width, height = image.size
            except (InvalidIdentityReference, OSError, ValueError) as exc:
                logger.warning(
                    "could not read identity reference %s: %s",
                    path,
                    exc,
                )
                continue
            references.append(
                IdentityReference(
                    reference_id=path.stem,
                    path=path,
                    width=width,
                    height=height,
                    source_width=width,
                    source_height=height,
                )
            )
            if len(references) == limit:
                break
        return references

    def resolve(self, reference_id: str) -> Path:
        """Resolve one opaque ID only within the managed reference directory."""

        if (
            not isinstance(reference_id, str)
            or REFERENCE_ID_PATTERN.fullmatch(reference_id) is None
        ):
            raise InvalidIdentityReference("identity reference id is invalid")
        path = self.root / f"{reference_id}.png"
        if not path.is_file():
            raise InvalidIdentityReference("identity reference was not found")
        return path

    def thumbnail(self, reference_id: str) -> Path:
        """Return a small, immutable WebP preview for one reference."""

        source = self.resolve(reference_id)
        directory = self.root / REFERENCE_THUMBNAIL_DIRECTORY
        destination = directory / f"{reference_id}.webp"
        if destination.is_file():
            return destination
        # Encoding holds no store lock, so uploads and job submission never
        # wait behind it; concurrent encoders each publish whole files.
        with open_image(source) as opened:
            preview = opened.convert("RGB")
            preview.thumbnail(
                (REFERENCE_THUMBNAIL_SIDE, REFERENCE_THUMBNAIL_SIDE),
                Image.Resampling.LANCZOS,
            )
        # Previews rebuild from their reference, so the rename need not be durable.
        with atomic_file(destination, sync_directory=False) as temporary:
            preview.save(temporary, format="WEBP", quality=85, method=4)
        return destination
