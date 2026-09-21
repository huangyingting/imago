#!/usr/bin/env python3
"""Build an immutable, balanced character dataset from a raw image directory."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import os
import re
import shutil
import stat
import sys
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Iterable


IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".webp"}
FRAMINGS = ("portrait", "half_body", "full_body")
FACE_MODEL_NAME = "buffalo_l"
FACE_MODEL_IDENTITY_PREFIX = "KREA2_FACE_MODEL_IDENTITY="
FACE_MODEL_REQUIRED_FILES = frozenset({"det_10g.onnx", "w600k_r50.onnx"})
PREPARATION_CONTRACT_VERSION = 2
MANAGED_IMAGE_PATTERN = re.compile(
    r"^prep-(?:portrait|half-body|full-body)-[0-9a-f]{16}-"
    r"[0-9a-f]{12}(?:-crop)?\.jpg$"
)


class PreparationError(RuntimeError):
    """An actionable dataset-preparation failure."""


class FaceModelLoadError(PreparationError):
    """The installed InsightFace model bundle could not be loaded."""


@dataclass
class Candidate:
    source: Path
    prepared: Path
    source_sha256: str
    pixel_sha256: str
    difference_hash: int
    width: int
    height: int
    blur: float
    luminance: float
    clipped_fraction: float
    face_count: int
    face_bbox: tuple[int, int, int, int]
    face_height_fraction: float
    detection_score: float
    framing: str
    quality: float
    embedding: Any
    identity_similarity: float = 0.0
    derived: bool = False

    def report(self, output: Path | None = None) -> dict[str, Any]:
        value = {
            "source": str(self.source),
            "source_sha256": self.source_sha256,
            "pixel_sha256": self.pixel_sha256,
            "width": self.width,
            "height": self.height,
            "blur": round(self.blur, 3),
            "luminance": round(self.luminance, 3),
            "clipped_fraction": round(self.clipped_fraction, 6),
            "face_count": self.face_count,
            "face_bbox": list(self.face_bbox),
            "face_height_fraction": round(self.face_height_fraction, 6),
            "detection_score": round(self.detection_score, 6),
            "framing": self.framing,
            "quality": round(self.quality, 6),
            "identity_similarity": round(self.identity_similarity, 6),
            "derived": self.derived,
        }
        if output is not None:
            value["output"] = str(output)
            value["output_sha256"] = file_sha256(output)
        return value


def utc_now() -> str:
    return datetime.now(UTC).isoformat()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=path.parent,
        prefix=f".{path.name}.",
        delete=False,
    ) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def face_model_directory() -> Path:
    root = Path(
        os.environ.get(
            "KREA2_INSIGHTFACE_ROOT",
            str(Path.home() / ".insightface"),
        )
    ).expanduser()
    return root.resolve() / "models" / FACE_MODEL_NAME


def face_model_identity() -> dict[str, Any]:
    directory = face_model_directory()
    files = []
    if directory.is_dir():
        for path in sorted(directory.rglob("*")):
            if path.is_file():
                files.append(
                    {
                        "path": str(path.relative_to(directory)),
                        "size": path.stat().st_size,
                        "sha256": file_sha256(path),
                    }
                )
    return {
        "name": FACE_MODEL_NAME,
        "files": files,
    }


def source_files(
    directory: Path,
    recursive: bool,
    maximum: int | None = None,
) -> list[Path]:
    iterator = directory.rglob("*") if recursive else directory.iterdir()
    found: list[Path] = []
    for path in iterator:
        if (
            path.is_file()
            and not path.is_symlink()
            and path.suffix.lower() in IMAGE_EXTENSIONS
        ):
            found.append(path)
            if maximum is not None and len(found) > maximum:
                raise PreparationError(
                    f"source contains more than the configured {maximum} images"
                )
    return sorted(
        found,
        key=lambda path: str(path.relative_to(directory)).casefold(),
    )


def pixel_sha256(image: Any) -> str:
    digest = hashlib.sha256()
    digest.update(f"{image.width}x{image.height}:RGB:".encode())
    digest.update(image.tobytes())
    return digest.hexdigest()


def difference_hash(image: Any) -> int:
    from PIL import Image

    resized = image.convert("L").resize((17, 16), Image.Resampling.LANCZOS)
    pixels = list(resized.getdata())
    result = 0
    for row in range(16):
        for column in range(16):
            result <<= 1
            left = pixels[row * 17 + column]
            right = pixels[row * 17 + column + 1]
            result |= int(left > right)
    return result


def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def framing_from_face_height(
    fraction: float,
    portrait_minimum: float,
    half_body_minimum: float,
) -> str:
    if fraction >= portrait_minimum:
        return "portrait"
    if fraction >= half_body_minimum:
        return "half_body"
    return "full_body"


def quota_counts(
    target: int,
    shares: dict[str, float],
) -> dict[str, int]:
    raw = {name: target * shares[name] for name in FRAMINGS}
    counts = {name: math.floor(raw[name]) for name in FRAMINGS}
    remaining = target - sum(counts.values())
    order = sorted(
        FRAMINGS,
        key=lambda name: (raw[name] - counts[name], shares[name]),
        reverse=True,
    )
    for name in order[:remaining]:
        counts[name] += 1
    return counts


def balanced_select(
    candidates: Iterable[Candidate],
    target: int,
    shares: dict[str, float],
) -> list[Candidate]:
    ordered = sorted(candidates, key=lambda item: item.quality, reverse=True)
    quotas = quota_counts(target, shares)
    selected: list[Candidate] = []
    selected_ids: set[int] = set()
    for framing in FRAMINGS:
        pool = [item for item in ordered if item.framing == framing]
        for item in pool[: quotas[framing]]:
            selected.append(item)
            selected_ids.add(id(item))
    for item in ordered:
        if len(selected) >= target:
            break
        if id(item) not in selected_ids:
            selected.append(item)
            selected_ids.add(id(item))
    return sorted(selected, key=lambda item: (FRAMINGS.index(item.framing), -item.quality))


def normalize_image(image: Any, maximum_edge: int) -> Any:
    from PIL import Image

    if max(image.size) <= maximum_edge:
        return image
    scale = maximum_edge / max(image.size)
    size = (
        max(1, round(image.width * scale)),
        max(1, round(image.height * scale)),
    )
    return image.resize(size, Image.Resampling.LANCZOS)


def save_jpeg(image: Any, destination: Path, quality: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    image.save(
        destination,
        format="JPEG",
        quality=quality,
        subsampling=0,
        optimize=True,
    )


def image_quality(image: Any, cv2: Any, np: Any) -> tuple[float, float, float, float]:
    from PIL import Image

    analysis = image.copy()
    analysis.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
    rgb = np.asarray(analysis, dtype=np.uint8)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    luminance = float(gray.mean())
    clipped = float(np.mean((gray <= 5) | (gray >= 250)))
    resolution_score = min(1.0, min(image.size) / 1024.0)
    blur_score = min(1.0, blur / 240.0)
    exposure_score = max(0.0, 1.0 - abs(luminance - 127.5) / 127.5)
    clipping_score = max(0.0, 1.0 - clipped / 0.4)
    score = (
        0.25 * resolution_score
        + 0.35 * blur_score
        + 0.25 * exposure_score
        + 0.15 * clipping_score
    )
    return blur, luminance, clipped, score


def load_face_app() -> Any:
    try:
        from insightface.app import FaceAnalysis
    except ImportError as exc:
        raise PreparationError(
            "InsightFace is unavailable; run pipeline.py setup first"
        ) from exc
    try:
        app = FaceAnalysis(
            name=FACE_MODEL_NAME,
            root=str(face_model_directory().parents[1]),
            allowed_modules=["detection", "recognition"],
            providers=["CPUExecutionProvider"],
        )
        app.prepare(ctx_id=-1)
    except Exception as exc:
        raise FaceModelLoadError(
            f"InsightFace model {FACE_MODEL_NAME} could not be loaded: {exc}"
        ) from exc
    loaded_modules = set(getattr(app, "models", {}))
    if not {"detection", "recognition"} <= loaded_modules:
        raise FaceModelLoadError(
            f"InsightFace model {FACE_MODEL_NAME} did not load detection "
            "and recognition modules"
        )
    return app


def quarantine_face_model() -> Path | None:
    directory = face_model_directory()
    if not directory.exists():
        return None
    if directory.is_symlink() or not directory.is_dir():
        raise PreparationError(
            f"InsightFace model path is not a real directory: {directory}"
        )
    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    quarantine = directory.with_name(
        f".{FACE_MODEL_NAME}.incomplete-{timestamp}"
    )
    os.replace(directory, quarantine)
    return quarantine


def quarantine_incomplete_face_model() -> Path | None:
    directory = face_model_directory()
    if not directory.exists():
        return None
    if directory.is_symlink() or not directory.is_dir():
        raise PreparationError(
            f"InsightFace model path is not a real directory: {directory}"
        )
    present = {
        path.name
        for path in directory.iterdir()
        if path.is_file() and not path.is_symlink()
    }
    if FACE_MODEL_REQUIRED_FILES <= present:
        return None
    return quarantine_face_model()


@contextmanager
def face_model_lock() -> Iterable[None]:
    directory = face_model_directory().parent
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f".{FACE_MODEL_NAME}.lock"
    descriptor = os.open(
        path,
        os.O_RDWR | os.O_CREAT | getattr(os, "O_NOFOLLOW", 0),
        0o600,
    )
    try:
        if not stat.S_ISREG(os.fstat(descriptor).st_mode):
            raise PreparationError(
                f"InsightFace model lock is not a regular file: {path}"
            )
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(descriptor, fcntl.LOCK_UN)
    finally:
        os.close(descriptor)


def load_validated_face_app() -> Any:
    with face_model_lock():
        quarantined = quarantine_incomplete_face_model()
        try:
            app = load_face_app()
        except FaceModelLoadError:
            if quarantined is not None:
                raise
            quarantined = quarantine_face_model()
            if quarantined is None:
                raise
            app = load_face_app()
        if quarantined is not None:
            shutil.rmtree(quarantined)
        return app


def detected_faces(image: Any, app: Any, cv2: Any, np: Any) -> list[dict[str, Any]]:
    rgb = np.asarray(image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    faces = app.get(bgr)
    x_offset = y_offset = 0
    if not faces:
        for padding in (0.25, 0.5):
            pad_x = round(image.width * padding)
            pad_y = round(image.height * padding)
            padded = cv2.copyMakeBorder(
                bgr,
                pad_y,
                pad_y,
                pad_x,
                pad_x,
                cv2.BORDER_REPLICATE,
            )
            faces = app.get(padded)
            if faces:
                x_offset = pad_x
                y_offset = pad_y
                break
    result = []
    for face in faces:
        raw = face.bbox.astype(int)
        x1 = max(0, min(image.width, int(raw[0]) - x_offset))
        y1 = max(0, min(image.height, int(raw[1]) - y_offset))
        x2 = max(0, min(image.width, int(raw[2]) - x_offset))
        y2 = max(0, min(image.height, int(raw[3]) - y_offset))
        if x2 <= x1 or y2 <= y1:
            continue
        embedding = getattr(face, "normed_embedding", None)
        if embedding is None:
            continue
        result.append(
            {
                "bbox": (x1, y1, x2, y2),
                "area": (x2 - x1) * (y2 - y1),
                "score": float(getattr(face, "det_score", 0.0)),
                "embedding": np.asarray(embedding, dtype=np.float32),
            }
        )
    return sorted(result, key=lambda item: item["area"], reverse=True)


def rejection(
    source: Path,
    reason: str,
    *,
    source_hash: str | None = None,
    metrics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    value: dict[str, Any] = {
        "source": str(source),
        "reason": reason,
    }
    if source_hash is not None:
        value["source_sha256"] = source_hash
    if metrics:
        value["metrics"] = metrics
    return value


def analyze_sources(
    files: list[Path],
    work: Path,
    args: argparse.Namespace,
    expected_hashes: dict[str, str],
) -> tuple[list[Candidate], list[dict[str, Any]], dict[str, tuple[int, int]]]:
    try:
        import cv2
        import numpy as np
        from PIL import Image, ImageOps
    except ImportError as exc:
        raise PreparationError(
            "dataset preparation dependencies are missing; run pipeline.py setup"
        ) from exc

    app = load_face_app()
    candidates: list[Candidate] = []
    rejected: list[dict[str, Any]] = []
    source_stats: dict[str, tuple[int, int]] = {}
    for index, source in enumerate(files, 1):
        print(f"[analyze] {index}/{len(files)} {source}", flush=True)
        stat = source.stat()
        source_stats[str(source)] = (stat.st_size, stat.st_mtime_ns)
        source_hash: str | None = None
        try:
            with (
                source.open("rb") as source_handle,
                tempfile.SpooledTemporaryFile(max_size=16 * 1024 * 1024) as snapshot,
            ):
                digest = hashlib.sha256()
                for chunk in iter(lambda: source_handle.read(8 * 1024 * 1024), b""):
                    digest.update(chunk)
                    snapshot.write(chunk)
                source_hash = digest.hexdigest()
                relative_name = str(source.relative_to(args.source.resolve()))
                if source_hash != expected_hashes.get(relative_name):
                    raise PreparationError(
                        f"source changed after fingerprinting: {relative_name}"
                    )
                snapshot.seek(0)
                with Image.open(snapshot) as opened:
                    if opened.width * opened.height > args.maximum_source_pixels:
                        rejected.append(
                            rejection(
                                source,
                                "source_too_large",
                                source_hash=source_hash,
                                metrics={
                                    "width": opened.width,
                                    "height": opened.height,
                                    "maximum_pixels": args.maximum_source_pixels,
                                },
                            )
                        )
                        continue
                    opened.load()
                    image = ImageOps.exif_transpose(opened).convert("RGB")
        except (OSError, ValueError, Image.DecompressionBombError) as exc:
            rejected.append(
                rejection(
                    source,
                    "decode_error",
                    source_hash=source_hash,
                    metrics={"error": f"{type(exc).__name__}: {exc}"},
                )
            )
            continue
        original_size = image.size
        if min(original_size) < args.minimum_edge:
            rejected.append(
                rejection(
                    source,
                    "too_small",
                    source_hash=source_hash,
                    metrics={"width": image.width, "height": image.height},
                )
            )
            continue
        image = normalize_image(image, args.maximum_edge)
        blur, luminance, clipped, quality = image_quality(image, cv2, np)
        quality_metrics = {
            "width": image.width,
            "height": image.height,
            "blur": blur,
            "luminance": luminance,
            "clipped_fraction": clipped,
        }
        if blur < args.minimum_blur:
            rejected.append(
                rejection(source, "too_blurry", source_hash=source_hash, metrics=quality_metrics)
            )
            continue
        if luminance < args.minimum_luminance:
            rejected.append(
                rejection(source, "underexposed", source_hash=source_hash, metrics=quality_metrics)
            )
            continue
        if luminance > args.maximum_luminance:
            rejected.append(
                rejection(source, "overexposed", source_hash=source_hash, metrics=quality_metrics)
            )
            continue
        if clipped > args.maximum_clipped_fraction:
            rejected.append(
                rejection(source, "clipped_exposure", source_hash=source_hash, metrics=quality_metrics)
            )
            continue

        faces = detected_faces(image, app, cv2, np)
        if not faces:
            rejected.append(
                rejection(source, "no_face", source_hash=source_hash, metrics=quality_metrics)
            )
            continue
        confident_faces = [
            face
            for face in faces
            if face["score"] >= args.minimum_detection_score
        ]
        if not confident_faces:
            quality_metrics["detection_score"] = max(
                face["score"] for face in faces
            )
            rejected.append(
                rejection(
                    source,
                    "low_face_confidence",
                    source_hash=source_hash,
                    metrics=quality_metrics,
                )
            )
            continue
        primary = confident_faces[0]
        significant = [
            face
            for face in confident_faces
            if face["area"] >= primary["area"] * args.secondary_face_area_ratio
        ]
        if len(significant) > args.maximum_faces:
            quality_metrics["face_count"] = len(significant)
            rejected.append(
                rejection(source, "multiple_faces", source_hash=source_hash, metrics=quality_metrics)
            )
            continue
        x1, y1, x2, y2 = primary["bbox"]
        if min(x2 - x1, y2 - y1) < args.minimum_face_edge:
            quality_metrics["face_edge"] = min(x2 - x1, y2 - y1)
            rejected.append(
                rejection(source, "face_too_small", source_hash=source_hash, metrics=quality_metrics)
            )
            continue
        face_height_fraction = (y2 - y1) / image.height
        framing = framing_from_face_height(
            face_height_fraction,
            args.portrait_face_fraction,
            args.half_body_face_fraction,
        )
        prepared = work / f"source-{index:06d}.jpg"
        save_jpeg(image, prepared, args.jpeg_quality)
        candidates.append(
            Candidate(
                source=source,
                prepared=prepared,
                source_sha256=source_hash,
                pixel_sha256=pixel_sha256(image),
                difference_hash=difference_hash(image),
                width=image.width,
                height=image.height,
                blur=blur,
                luminance=luminance,
                clipped_fraction=clipped,
                face_count=len(significant),
                face_bbox=primary["bbox"],
                face_height_fraction=face_height_fraction,
                detection_score=primary["score"],
                framing=framing,
                quality=quality,
                embedding=primary["embedding"],
            )
        )
    return candidates, rejected, source_stats


def deduplicate(
    candidates: list[Candidate],
    maximum_distance: int,
) -> tuple[list[Candidate], list[dict[str, Any]]]:
    selected: list[Candidate] = []
    rejected: list[dict[str, Any]] = []
    exact: dict[str, Candidate] = {}
    for candidate in sorted(
        candidates,
        key=lambda item: (item.derived, -item.quality),
    ):
        duplicate = exact.get(candidate.pixel_sha256)
        if duplicate is not None:
            rejected.append(
                rejection(
                    candidate.source,
                    "exact_duplicate",
                    source_hash=candidate.source_sha256,
                    metrics={"kept": str(duplicate.source)},
                )
            )
            continue
        near = next(
            (
                kept
                for kept in selected
                if hamming_distance(candidate.difference_hash, kept.difference_hash)
                <= maximum_distance
            ),
            None,
        )
        if near is not None:
            rejected.append(
                rejection(
                    candidate.source,
                    "perceptual_duplicate",
                    source_hash=candidate.source_sha256,
                    metrics={
                        "kept": str(near.source),
                        "distance": hamming_distance(
                            candidate.difference_hash,
                            near.difference_hash,
                        ),
                    },
                )
            )
            continue
        exact[candidate.pixel_sha256] = candidate
        selected.append(candidate)
    return selected, rejected


def identity_inliers(
    candidates: list[Candidate],
    minimum_similarity: float,
) -> tuple[list[Candidate], list[dict[str, Any]], str | None]:
    if not candidates:
        return [], [], None
    import numpy as np

    count = len(candidates)
    similarities = np.empty((count, count), dtype=np.float32)
    for left in range(count):
        for right in range(left, count):
            value = float(np.dot(candidates[left].embedding, candidates[right].embedding))
            similarities[left, right] = value
            similarities[right, left] = value

    component, medoid = identity_cluster(
        similarities,
        [candidate.quality for candidate in candidates],
        minimum_similarity,
    )
    accepted: list[Candidate] = []
    rejected: list[dict[str, Any]] = []
    component_set = set(component)
    for index, candidate in enumerate(candidates):
        similarity = float(similarities[index, medoid])
        candidate.identity_similarity = similarity
        candidate.quality = 0.75 * candidate.quality + 0.25 * max(0.0, similarity)
        if index in component_set and similarity >= minimum_similarity:
            accepted.append(candidate)
        else:
            rejected.append(
                rejection(
                    candidate.source,
                    "identity_outlier",
                    source_hash=candidate.source_sha256,
                    metrics={
                        "similarity": similarity,
                        "reference": str(candidates[medoid].source),
                    },
                )
            )
    return accepted, rejected, str(candidates[medoid].source)


def identity_cluster(
    similarities: Any,
    qualities: list[float],
    minimum_similarity: float,
) -> tuple[list[int], int]:
    count = len(qualities)
    if count == 0:
        raise PreparationError("cannot cluster an empty identity set")

    def similarity(left: int, right: int) -> float:
        try:
            return float(similarities[left, right])
        except TypeError:
            return float(similarities[left][right])

    unseen = set(range(count))
    components: list[list[int]] = []
    while unseen:
        root = min(unseen)
        unseen.remove(root)
        component = [root]
        pending = [root]
        while pending:
            current = pending.pop()
            linked = sorted(
                other
                for other in unseen
                if similarity(current, other) >= minimum_similarity
            )
            unseen.difference_update(linked)
            component.extend(linked)
            pending.extend(linked)
        components.append(component)
    component = max(
        components,
        key=lambda values: (
            len(values),
            sum(qualities[index] for index in values),
            -min(values),
        ),
    )
    medoid = max(
        component,
        key=lambda index: (
            sum(similarity(index, other) for other in component) / len(component),
            -index,
        ),
    )
    return component, medoid


def shifted_square(
    center_x: float,
    center_y: float,
    side: int,
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    side = min(side, width, height)
    left = round(center_x - side / 2)
    top = round(center_y - side / 2)
    left = max(0, min(left, width - side))
    top = max(0, min(top, height - side))
    return left, top, left + side, top + side


def derive_portraits(
    candidates: list[Candidate],
    work: Path,
    needed: int,
    args: argparse.Namespace,
) -> list[Candidate]:
    if needed <= 0:
        return []
    try:
        import cv2
        import numpy as np
        from PIL import Image
    except ImportError as exc:
        raise PreparationError("Pillow, NumPy, and OpenCV are required") from exc
    derived: list[Candidate] = []
    pool = sorted(
        (item for item in candidates if item.framing != "portrait"),
        key=lambda item: item.quality,
        reverse=True,
    )
    for candidate in pool:
        if len(derived) >= min(needed, args.maximum_derived_portraits):
            break
        x1, y1, x2, y2 = candidate.face_bbox
        face_edge = max(x2 - x1, y2 - y1)
        side = round(face_edge / args.derived_portrait_face_fraction)
        box = shifted_square(
            (x1 + x2) / 2,
            (y1 + y2) / 2,
            side,
            candidate.width,
            candidate.height,
        )
        if min(box[2] - box[0], box[3] - box[1]) < args.minimum_derived_edge:
            continue
        with Image.open(candidate.prepared) as opened:
            crop = opened.convert("RGB").crop(box)
        blur, luminance, clipped, quality = image_quality(crop, cv2, np)
        if (
            blur < args.minimum_blur
            or luminance < args.minimum_luminance
            or luminance > args.maximum_luminance
            or clipped > args.maximum_clipped_fraction
        ):
            continue
        crop_face_height = (y2 - y1) / (box[3] - box[1])
        if (
            framing_from_face_height(
                crop_face_height,
                args.portrait_face_fraction,
                args.half_body_face_fraction,
            )
            != "portrait"
        ):
            continue
        destination = work / f"derived-{len(derived):06d}.jpg"
        save_jpeg(crop, destination, args.jpeg_quality)
        derived.append(
            Candidate(
                source=candidate.source,
                prepared=destination,
                source_sha256=candidate.source_sha256,
                pixel_sha256=pixel_sha256(crop),
                difference_hash=difference_hash(crop),
                width=crop.width,
                height=crop.height,
                blur=blur,
                luminance=luminance,
                clipped_fraction=clipped,
                face_count=1,
                face_bbox=(
                    x1 - box[0],
                    y1 - box[1],
                    x2 - box[0],
                    y2 - box[1],
                ),
                face_height_fraction=crop_face_height,
                detection_score=candidate.detection_score,
                framing="portrait",
                quality=0.95 * quality + 0.05 * candidate.quality,
                embedding=candidate.embedding,
                identity_similarity=candidate.identity_similarity,
                derived=True,
            )
        )
    return derived


def output_name(candidate: Candidate) -> str:
    framing = candidate.framing.replace("_", "-")
    suffix = "-crop" if candidate.derived else ""
    encoded_hash = file_sha256(candidate.prepared)[:12]
    return (
        f"prep-{framing}-{candidate.pixel_sha256[:16]}-{encoded_hash}{suffix}.jpg"
    )


def commit_selected(
    selected: list[Candidate],
    output_directory: Path,
    previous_report: dict[str, Any] | None,
) -> list[tuple[Candidate, Path]]:
    output_directory.mkdir(parents=True, exist_ok=True)
    committed: list[tuple[Candidate, Path]] = []
    previous_captions: dict[tuple[str, str, bool], Path] = {}
    if previous_report is not None:
        for item in previous_report.get("selected", []):
            if not isinstance(item, dict):
                continue
            previous_output = managed_output_path(item.get("output"), output_directory)
            if previous_output is None:
                continue
            sidecar = previous_output.with_suffix(".txt")
            key = (
                str(item.get("pixel_sha256", "")),
                str(item.get("framing", "")),
                bool(item.get("derived", False)),
            )
            if sidecar.is_file():
                previous_captions[key] = sidecar
    for candidate in selected:
        destination = output_directory / output_name(candidate)
        source_digest = file_sha256(candidate.prepared)
        if not destination.is_file() or file_sha256(destination) != source_digest:
            with tempfile.NamedTemporaryFile(
                "wb",
                dir=output_directory,
                prefix=f".{destination.name}.",
                delete=False,
            ) as handle:
                temporary = Path(handle.name)
            shutil.copyfile(candidate.prepared, temporary)
            os.replace(temporary, destination)
        sidecar = destination.with_suffix(".txt")
        previous_caption = previous_captions.get(
            (
                candidate.pixel_sha256,
                candidate.framing,
                candidate.derived,
            )
        )
        if (
            not sidecar.exists()
            and previous_caption is not None
            and previous_caption != sidecar
        ):
            atomic_copy(previous_caption, sidecar)
        committed.append((candidate, destination))
    return committed


def managed_output_path(value: Any, output_directory: Path) -> Path | None:
    if not isinstance(value, (str, Path)):
        return None
    path = Path(value).expanduser().resolve()
    if path.parent != output_directory or not MANAGED_IMAGE_PATTERN.fullmatch(path.name):
        return None
    return path


def manifest_outputs(
    report: dict[str, Any] | None,
    output_directory: Path,
) -> set[Path]:
    if report is None:
        return set()
    values: list[Any] = []
    for item in report.get("selected", []):
        if isinstance(item, dict):
            values.append(item.get("output"))
    for key in ("superseded_outputs", "planned_outputs"):
        extra = report.get(key, [])
        if isinstance(extra, list):
            values.extend(extra)
    return {
        path
        for value in values
        if (path := managed_output_path(value, output_directory)) is not None
    }


def load_json_object(path: Path) -> dict[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def remove_owned_outputs(
    paths: set[Path],
    *,
    keep: set[Path],
) -> tuple[list[str], list[str]]:
    removed: list[str] = []
    failures: list[str] = []
    for path in sorted(paths - keep):
        failed = False
        for owned in (path, path.with_suffix(".txt")):
            try:
                owned.unlink(missing_ok=True)
            except OSError as exc:
                failures.append(f"{owned}: {exc}")
                failed = True
        if not failed:
            removed.append(str(path))
    return removed, failures


def versioned_contact_path(base: Path, digest: str) -> Path:
    return base.with_name(f"{base.stem}-{digest[:16]}{base.suffix}")


def managed_contact_path(value: Any, base: Path) -> Path | None:
    if not isinstance(value, (str, Path)):
        return None
    path = Path(value).expanduser().resolve()
    expected = re.compile(
        rf"^{re.escape(base.stem)}-[0-9a-f]{{16}}{re.escape(base.suffix)}$"
    )
    if path.parent != base.parent or not expected.fullmatch(path.name):
        return None
    return path


def contact_sheet(
    committed: list[tuple[Candidate, Path]],
    destination: Path,
    project_name: str,
) -> None:
    from PIL import Image, ImageDraw, ImageFont, ImageOps

    columns = 4
    tile_width = 280
    tile_height = 340
    rows = max(1, math.ceil(len(committed) / columns))
    sheet = Image.new("RGB", (columns * tile_width, rows * tile_height), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for index, (candidate, path) in enumerate(committed):
        column = index % columns
        row = index // columns
        left = column * tile_width
        top = row * tile_height
        with Image.open(candidate.prepared) as opened:
            thumb = ImageOps.contain(opened.convert("RGB"), (260, 285))
        x = left + (tile_width - thumb.width) // 2
        y = top + 5
        sheet.paste(thumb, (x, y))
        label = (
            f"{project_name} | {path.name}\n{candidate.framing}  "
            f"quality={candidate.quality:.3f}  id={candidate.identity_similarity:.3f}"
        )
        draw.multiline_text((left + 8, top + 295), label, fill="black", font=font)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "wb",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    sheet.save(temporary, format="JPEG", quality=90, optimize=True)
    os.replace(temporary, destination)


def atomic_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "wb",
        dir=destination.parent,
        prefix=f".{destination.name}.",
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
    shutil.copyfile(source, temporary)
    os.replace(temporary, destination)


def verify_sources_unchanged(source_stats: dict[str, tuple[int, int]]) -> None:
    for name, expected in source_stats.items():
        path = Path(name)
        try:
            stat = path.stat()
        except FileNotFoundError as exc:
            raise PreparationError(f"source changed during preparation: {path}") from exc
        if (stat.st_size, stat.st_mtime_ns) != expected:
            raise PreparationError(f"source changed during preparation: {path}")


def load_source_manifest(
    path: Path,
    *,
    source: Path,
    files: list[Path],
    fingerprint: str,
) -> dict[str, str]:
    manifest = load_json_object(path)
    if (
        manifest is None
        or manifest.get("schema") != PREPARATION_CONTRACT_VERSION
        or manifest.get("fingerprint") != fingerprint
        or Path(str(manifest.get("source", ""))).resolve() != source
    ):
        raise PreparationError("source manifest does not match this preparation request")
    entries = manifest.get("files")
    if not isinstance(entries, list):
        raise PreparationError("source manifest has no file list")
    expected: dict[str, str] = {}
    for item in entries:
        if not isinstance(item, dict):
            raise PreparationError("source manifest contains an invalid entry")
        relative = item.get("path")
        digest = item.get("sha256")
        if (
            not isinstance(relative, str)
            or not isinstance(digest, str)
            or len(digest) != 64
            or relative in expected
        ):
            raise PreparationError("source manifest contains an invalid entry")
        expected[relative] = digest
    actual = {str(file.relative_to(source)) for file in files}
    if actual != set(expected):
        raise PreparationError("raw source file set changed after fingerprinting")
    return expected


def prepare(args: argparse.Namespace) -> dict[str, Any]:
    source = args.source.resolve()
    output = args.output.resolve()
    report_path = args.report.resolve()
    if not source.is_dir():
        raise PreparationError(f"source directory does not exist: {source}")
    if output == source or output.is_relative_to(source) or source.is_relative_to(output):
        raise PreparationError("source and output directories must be separate siblings")
    files = source_files(source, args.recursive, args.maximum_source_images)
    if not files:
        raise PreparationError(f"no supported images found in {source}")
    if len(files) > args.maximum_source_images:
        raise PreparationError(
            f"source contains {len(files)} images; configured maximum is "
            f"{args.maximum_source_images}"
        )
    expected_hashes = load_source_manifest(
        args.source_manifest.resolve(),
        source=source,
        files=files,
        fingerprint=args.request_fingerprint,
    )
    if args.minimum_images < 1 or args.target_images < args.minimum_images:
        raise PreparationError("target_images must be at least minimum_images")
    if args.maximum_source_images < args.target_images:
        raise PreparationError("maximum_source_images cannot be smaller than target_images")
    if args.maximum_source_pixels < 1_000_000:
        raise PreparationError("maximum_source_pixels must be at least 1000000")
    if args.minimum_edge < 256 or args.maximum_edge < args.minimum_edge:
        raise PreparationError("image edge limits are invalid")
    if not 1 <= args.jpeg_quality <= 100:
        raise PreparationError("jpeg_quality must be 1..100")
    if args.minimum_blur < 0:
        raise PreparationError("minimum_blur cannot be negative")
    if not 0 <= args.minimum_luminance < args.maximum_luminance <= 255:
        raise PreparationError("luminance limits are invalid")
    if not 0 <= args.maximum_perceptual_distance <= 256:
        raise PreparationError("maximum_perceptual_distance must be 0..256")
    if args.maximum_faces != 1 or args.minimum_face_edge < 16:
        raise PreparationError("single-face training requires maximum_faces=1")
    if args.maximum_derived_portraits < 0 or args.minimum_derived_edge < 256:
        raise PreparationError("derived portrait limits are invalid")
    fractions = (
        args.maximum_clipped_fraction,
        args.minimum_detection_score,
        args.secondary_face_area_ratio,
        args.minimum_identity_similarity,
        args.portrait_face_fraction,
        args.half_body_face_fraction,
        args.portrait_share,
        args.half_body_share,
        args.full_body_share,
        args.derived_portrait_face_fraction,
    )
    if any(value < 0 or value > 1 for value in fractions):
        raise PreparationError("fraction and similarity settings must be within 0..1")
    if args.portrait_face_fraction <= args.half_body_face_fraction:
        raise PreparationError(
            "portrait_face_fraction must exceed half_body_face_fraction"
        )
    if (
        args.derived_portrait_face_fraction <= 0
        or args.derived_portrait_face_fraction < args.portrait_face_fraction
    ):
        raise PreparationError(
            "derived_portrait_face_fraction must be positive and at least "
            "portrait_face_fraction"
        )
    shares = {
        "portrait": args.portrait_share,
        "half_body": args.half_body_share,
        "full_body": args.full_body_share,
    }
    if not math.isclose(sum(shares.values()), 1.0, abs_tol=1e-6):
        raise PreparationError("framing shares must sum to 1")

    contact_sheet_alias = args.contact_sheet.resolve()
    pending_report_path = report_path.with_name(
        f"{report_path.stem}.pending{report_path.suffix}"
    )
    previous_report = load_json_object(report_path)
    if previous_report is not None and previous_report.get("status") != "complete":
        previous_report = None
    pending_report = load_json_object(pending_report_path)
    active_outputs = manifest_outputs(previous_report, output)
    if pending_report is not None:
        _, pending_cleanup_failures = remove_owned_outputs(
            manifest_outputs(pending_report, output),
            keep=active_outputs,
        )
        if pending_cleanup_failures:
            raise PreparationError(
                "could not clean an interrupted preparation: "
                + "; ".join(pending_cleanup_failures)
            )
        pending_contact = managed_contact_path(
            pending_report.get("planned_contact_sheet"),
            contact_sheet_alias,
        )
        active_contact = (
            managed_contact_path(
                previous_report.get("contact_sheet"),
                contact_sheet_alias,
            )
            if previous_report is not None
            else None
        )
        if pending_contact is not None and pending_contact != active_contact:
            try:
                pending_contact.unlink(missing_ok=True)
            except OSError as exc:
                raise PreparationError(
                    f"could not clean interrupted contact sheet: {exc}"
                ) from exc

    report: dict[str, Any] = {
        "schema": 1,
        "status": "analyzing",
        "generated_at": utc_now(),
        "request_fingerprint": args.request_fingerprint,
        "project": args.project_name,
        "source_directory": str(source),
        "output_directory": str(output),
        "settings": {
            "recursive": args.recursive,
            "target_images": args.target_images,
            "minimum_images": args.minimum_images,
            "maximum_source_images": args.maximum_source_images,
            "maximum_source_pixels": args.maximum_source_pixels,
            "minimum_edge": args.minimum_edge,
            "maximum_edge": args.maximum_edge,
            "jpeg_quality": args.jpeg_quality,
            "minimum_blur": args.minimum_blur,
            "minimum_luminance": args.minimum_luminance,
            "maximum_luminance": args.maximum_luminance,
            "maximum_clipped_fraction": args.maximum_clipped_fraction,
            "minimum_detection_score": args.minimum_detection_score,
            "secondary_face_area_ratio": args.secondary_face_area_ratio,
            "maximum_faces": args.maximum_faces,
            "minimum_face_edge": args.minimum_face_edge,
            "minimum_identity_similarity": args.minimum_identity_similarity,
            "maximum_perceptual_distance": args.maximum_perceptual_distance,
            "portrait_face_fraction": args.portrait_face_fraction,
            "half_body_face_fraction": args.half_body_face_fraction,
            "framing_shares": shares,
            "maximum_derived_portraits": args.maximum_derived_portraits,
            "minimum_derived_edge": args.minimum_derived_edge,
            "derived_portrait_face_fraction": args.derived_portrait_face_fraction,
        },
        "source_count": len(files),
        "selected": [],
        "rejected": [],
        "warnings": [],
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(pending_report_path, report)
    with tempfile.TemporaryDirectory(
        prefix="dataset-preparation.",
        dir=report_path.parent,
    ) as temporary:
        work = Path(temporary)
        candidates, rejected, source_stats = analyze_sources(
            files,
            work,
            args,
            expected_hashes,
        )
        candidates, duplicate_rejections = deduplicate(
            candidates,
            args.maximum_perceptual_distance,
        )
        rejected.extend(duplicate_rejections)
        candidates, identity_rejections, identity_reference = identity_inliers(
            candidates,
            args.minimum_identity_similarity,
        )
        rejected.extend(identity_rejections)
        quotas = quota_counts(args.target_images, shares)
        portrait_count = sum(item.framing == "portrait" for item in candidates)
        derived = derive_portraits(
            candidates,
            work,
            max(0, quotas["portrait"] - portrait_count),
            args,
        )
        candidates.extend(derived)
        candidates, derived_duplicate_rejections = deduplicate(
            candidates,
            args.maximum_perceptual_distance,
        )
        rejected.extend(derived_duplicate_rejections)
        selected = balanced_select(candidates, args.target_images, shares)
        report["identity_reference"] = identity_reference
        report["rejected"] = rejected
        report["eligible_count"] = len(candidates)
        report["selected_count"] = len(selected)
        report["framing_counts"] = {
            framing: sum(item.framing == framing for item in selected)
            for framing in FRAMINGS
        }
        selected_ids = {id(item) for item in selected}
        report["not_selected"] = [
            {
                **candidate.report(),
                "reason": "quota_or_target_limit",
            }
            for candidate in candidates
            if id(candidate) not in selected_ids
        ]
        if len(selected) < args.minimum_images:
            report["status"] = "failed"
            report["error"] = (
                f"only {len(selected)} eligible images remain; "
                f"{args.minimum_images} are required"
            )
            atomic_json(pending_report_path, report)
            if previous_report is None:
                atomic_json(report_path, report)
            raise PreparationError(report["error"])
        if len(selected) < args.target_images:
            report["warnings"].append(
                f"selected {len(selected)} images rather than target {args.target_images}"
            )
        for framing in FRAMINGS:
            if report["framing_counts"][framing] < quotas[framing]:
                report["warnings"].append(
                    f"{framing} has {report['framing_counts'][framing]} images; "
                    f"target was {quotas[framing]}"
                )
        verify_sources_unchanged(source_stats)
        planned = [
            (candidate, output / output_name(candidate))
            for candidate in selected
        ]
        staged_contact_sheet = work / "preparation-contact-sheet.jpg"
        contact_sheet(planned, staged_contact_sheet, args.project_name)
        contact_digest = file_sha256(staged_contact_sheet)
        contact_sheet_path = versioned_contact_path(
            contact_sheet_alias,
            contact_digest,
        )
        report["status"] = "committing"
        report["planned_outputs"] = [
            str(destination)
            for _, destination in planned
        ]
        report["planned_contact_sheet"] = str(contact_sheet_path)
        atomic_json(pending_report_path, report)
        committed = commit_selected(selected, output, previous_report)
        report["selected"] = [
            candidate.report(destination)
            for candidate, destination in committed
        ]
        atomic_copy(staged_contact_sheet, contact_sheet_path)
        report["contact_sheet"] = str(contact_sheet_path)
        report["contact_sheet_alias"] = str(contact_sheet_alias)
        report["contact_sheet_sha256"] = contact_digest
        new_outputs = {destination for _, destination in committed}
        superseded_outputs = manifest_outputs(previous_report, output) - new_outputs
        report["superseded_outputs"] = [
            str(path)
            for path in sorted(superseded_outputs)
        ]
        rejection_counts: dict[str, int] = {}
        for item in rejected:
            reason = str(item["reason"])
            rejection_counts[reason] = rejection_counts.get(reason, 0) + 1
        report["summary"] = {
            "raw_images": len(files),
            "eligible_images": len(candidates),
            "selected_images": len(committed),
            "framing_counts": report["framing_counts"],
            "rejection_counts": rejection_counts,
        }
        report["status"] = "complete"
        report["completed_at"] = utc_now()
        report.pop("planned_outputs", None)
        report.pop("planned_contact_sheet", None)
        atomic_json(report_path, report)
        atomic_copy(contact_sheet_path, contact_sheet_alias)

        removed_outputs, cleanup_failures = remove_owned_outputs(
            superseded_outputs,
            keep=new_outputs,
        )
        report["cleanup"] = {"removed_outputs": removed_outputs}
        if cleanup_failures:
            report["cleanup"]["errors"] = cleanup_failures
            report["warnings"].append(
                "some superseded managed outputs could not be removed"
            )
            report["superseded_outputs"] = [
                str(path)
                for path in sorted(
                    superseded_outputs
                    - {Path(value) for value in removed_outputs}
                )
            ]
        else:
            report["superseded_outputs"] = []

        previous_contact = (
            managed_contact_path(
                previous_report.get("contact_sheet"),
                contact_sheet_alias,
            )
            if previous_report is not None
            else None
        )
        if previous_contact is not None and previous_contact != contact_sheet_path:
            try:
                previous_contact.unlink(missing_ok=True)
            except OSError as exc:
                report["warnings"].append(
                    f"superseded contact sheet could not be removed: {exc}"
                )
        atomic_json(report_path, report)
        pending_report_path.unlink()
    return report


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--source", type=Path, required=True)
    result.add_argument("--output", type=Path, required=True)
    result.add_argument("--report", type=Path, required=True)
    result.add_argument("--contact-sheet", type=Path, required=True)
    result.add_argument("--request-fingerprint", required=True)
    result.add_argument("--source-manifest", type=Path, required=True)
    result.add_argument("--project-name", required=True)
    result.add_argument("--recursive", action="store_true")
    result.add_argument("--target-images", type=int, default=30)
    result.add_argument("--minimum-images", type=int, default=12)
    result.add_argument("--maximum-source-images", type=int, default=500)
    result.add_argument("--maximum-source-pixels", type=int, default=64_000_000)
    result.add_argument("--minimum-edge", type=int, default=512)
    result.add_argument("--maximum-edge", type=int, default=2048)
    result.add_argument("--jpeg-quality", type=int, default=95)
    result.add_argument("--minimum-blur", type=float, default=60.0)
    result.add_argument("--minimum-luminance", type=float, default=25.0)
    result.add_argument("--maximum-luminance", type=float, default=235.0)
    result.add_argument("--maximum-clipped-fraction", type=float, default=0.35)
    result.add_argument("--minimum-detection-score", type=float, default=0.45)
    result.add_argument("--secondary-face-area-ratio", type=float, default=0.2)
    result.add_argument("--maximum-faces", type=int, default=1)
    result.add_argument("--minimum-face-edge", type=int, default=40)
    result.add_argument("--minimum-identity-similarity", type=float, default=0.3)
    result.add_argument("--maximum-perceptual-distance", type=int, default=4)
    result.add_argument("--portrait-face-fraction", type=float, default=0.28)
    result.add_argument("--half-body-face-fraction", type=float, default=0.1)
    result.add_argument("--portrait-share", type=float, default=0.25)
    result.add_argument("--half-body-share", type=float, default=0.4)
    result.add_argument("--full-body-share", type=float, default=0.35)
    result.add_argument("--maximum-derived-portraits", type=int, default=4)
    result.add_argument("--minimum-derived-edge", type=int, default=512)
    result.add_argument("--derived-portrait-face-fraction", type=float, default=0.32)
    return result


def main() -> int:
    if sys.argv[1:] == ["--print-face-model-identity"]:
        load_validated_face_app()
        identity = face_model_identity()
        if not identity["files"]:
            print("error: InsightFace model files are missing", file=sys.stderr)
            return 2
        print(FACE_MODEL_IDENTITY_PREFIX + json.dumps(identity, sort_keys=True))
        return 0
    args = parser().parse_args()
    try:
        report = prepare(args)
    except (OSError, PreparationError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
