"""Atomic image output and portable generation parameters."""

from __future__ import annotations

import logging
import os
import socket
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

from torch import Tensor

from . import metadata as image_metadata
from .image_ops import tensor_to_pil
from .state import atomic_file

logger = logging.getLogger(__name__)

#: The image formats imago writes, by file extension.
OUTPUT_FORMATS = ("png", "jpg", "webp")
#: The default format for opaque renders when no format is explicitly requested.
DEFAULT_OUTPUT_FORMAT = "jpg"
#: The format images with an alpha channel are written in.
ALPHA_OUTPUT_FORMAT = "png"
#: The extensions a request or the configuration may name: the formats, and
#: ``jpeg`` for ``jpg``.
OUTPUT_EXTENSIONS = (*OUTPUT_FORMATS, "jpeg")
#: JPEG/WebP encoder quality; PNG ignores it.
QUALITY_RANGE = (1, 100)


def normalize_output_format(
    raw: str | None,
    *,
    error_type: type[Exception] = ValueError,
    label: str = "format",
) -> str | None:
    """Normalize an output extension (``jpeg`` -> ``jpg``) or return ``None``."""
    if raw is None:
        return None
    normalized = str(raw).strip().lower()
    if not normalized:
        return None
    if normalized == "jpeg":
        normalized = "jpg"
    if normalized not in OUTPUT_FORMATS:
        raise error_type(f"{label} must be one of: {', '.join(OUTPUT_EXTENSIONS)}")
    return normalized


def resolve_output_format(
    requested: str | None = None,
    *,
    default: str = DEFAULT_OUTPUT_FORMAT,
    alpha_output: bool = False,
    error_type: type[Exception] = ValueError,
    label: str = "format",
) -> str:
    """Resolve the effective image format under Imago's single output policy."""
    if alpha_output:
        return ALPHA_OUTPUT_FORMAT
    normalized = normalize_output_format(requested, error_type=error_type, label=label)
    if normalized is not None:
        return normalized
    fallback = normalize_output_format(default, error_type=error_type, label=label)
    return fallback or DEFAULT_OUTPUT_FORMAT

_JPEG_MAX_EXIF_BYTES = 65_531
_JPEG_PROMPT_TRUNCATION_SUFFIX = "... [truncated for JPEG EXIF]"


def _sanitize(name: str) -> str:
    return "".join(ch for ch in name if ch not in '\\/:*?"<>|').strip()


def resolve_output_target(
    output_dir: str,
    filename: str,
    subdir: str,
    time_format: str,
    counter: int,
    width: int,
    height: int,
) -> tuple[Path, str]:
    """Resolve and validate the destination directory and base filename."""
    now = datetime.now()
    name = filename
    name = name.replace("%date", now.strftime("%Y-%m-%d"))
    name = name.replace("%time", now.strftime(time_format))
    name = name.replace("%counter", str(counter))
    name = name.replace("%width", str(width))
    name = name.replace("%height", str(height))
    directory, basename = os.path.split(name)
    basename = _sanitize(basename) or "image"

    output_root = Path(output_dir).expanduser().resolve()
    resolved_subdir = subdir.replace("%hostname", socket.gethostname())
    target_dir = (output_root / resolved_subdir / directory).resolve()
    try:
        target_dir.relative_to(output_root)
    except ValueError as exc:
        raise ValueError(
            f"output subdirectory escapes its output root: {target_dir}"
        ) from exc
    return target_dir, basename


def _truncate_text(value: str, limit: int) -> str:
    if len(value) <= limit:
        return value
    if limit <= len(_JPEG_PROMPT_TRUNCATION_SUFFIX):
        return _JPEG_PROMPT_TRUNCATION_SUFFIX[:limit]
    return value[: limit - len(_JPEG_PROMPT_TRUNCATION_SUFFIX)] + (
        _JPEG_PROMPT_TRUNCATION_SUFFIX
    )


def _truncate_manifest_prompt(
    manifest: Mapping[str, Any],
    limit: int,
) -> dict[str, Any]:
    truncated = deepcopy(manifest)
    prompt = truncated.get("prompt")
    if isinstance(prompt, dict):
        for key in ("positive", "user", "negative", "rendered_positive"):
            value = prompt.get(key)
            if isinstance(value, str):
                prompt[key] = _truncate_text(value, limit)
        expansion = prompt.get("expansion")
        if isinstance(expansion, dict):
            for key in ("theme", "system_prompt"):
                value = expansion.get(key)
                if isinstance(value, str):
                    expansion[key] = _truncate_text(value, limit)
    image = truncated.get("image")
    if isinstance(image, dict):
        image["metadata_truncated"] = True
    return truncated


def _truncate_a1111_prompts(parameters: str, limit: int) -> str:
    positive, separator, remainder = parameters.partition("\nNegative prompt: ")
    if not separator:
        return _truncate_text(parameters, limit)
    negative, steps_separator, settings = remainder.partition("\nSteps: ")
    return (
        f"{_truncate_text(positive, limit)}{separator}"
        f"{_truncate_text(negative, limit)}"
        f"{steps_separator}{settings}"
    )


def _build_exif(
    manifest_text: str | None,
    parameters: str | None,
) -> bytes:
    import piexif
    import piexif.helper

    exif: dict[str, dict[int, bytes]] = {}
    if manifest_text:
        exif["0th"] = {
            piexif.ImageIFD.ImageDescription:
                manifest_text.encode("utf-8")
        }
    if parameters:
        exif["Exif"] = {
            piexif.ExifIFD.UserComment:
                piexif.helper.UserComment.dump(
                    parameters,
                    encoding="unicode",
                )
        }
    return piexif.dump(exif)


def _jpeg_exif(
    manifest: Mapping[str, Any] | None,
    parameters: str | None,
) -> bytes:
    manifest_text = (
        image_metadata.encode_manifest(manifest)
        if manifest is not None
        else None
    )
    encoded = _build_exif(manifest_text, parameters)
    if len(encoded) <= _JPEG_MAX_EXIF_BYTES:
        return encoded

    prompt_lengths = [len(parameters or "")]
    if manifest is not None:
        prompt = manifest.get("prompt")
        if isinstance(prompt, Mapping):
            prompt_lengths.extend(
                len(value)
                for value in prompt.values()
                if isinstance(value, str)
            )
            expansion = prompt.get("expansion")
            if isinstance(expansion, Mapping):
                prompt_lengths.extend(
                    len(value)
                    for value in expansion.values()
                    if isinstance(value, str)
                )

    low = 0
    high = max(prompt_lengths, default=0)
    best: bytes | None = None
    best_limit = 0
    while low <= high:
        limit = (low + high) // 2
        truncated_manifest = (
            _truncate_manifest_prompt(manifest, limit)
            if manifest is not None
            else None
        )
        truncated_parameters = (
            _truncate_a1111_prompts(parameters, limit)
            if parameters is not None
            else None
        )
        candidate = _build_exif(
            image_metadata.encode_manifest(truncated_manifest)
            if truncated_manifest is not None
            else None,
            truncated_parameters,
        )
        if len(candidate) <= _JPEG_MAX_EXIF_BYTES:
            best = candidate
            best_limit = limit
            low = limit + 1
        else:
            high = limit - 1

    if best is None:
        raise ValueError(
            "JPEG metadata exceeds the EXIF size limit after prompt truncation"
        )
    logger.warning(
        "truncated embedded prompt metadata to %d characters for JPEG EXIF",
        best_limit,
    )
    return best


def save_image_batch(
    image: Tensor,
    output_dir: str,
    filename: str = "%time",
    subdir: str = "",
    extension: str = "jpg",
    quality: int = 100,
    time_format: str = "%Y-%m-%d-%H%M%S",
    metadata: str | Sequence[str] | None = None,
    counter: int = 0,
    *,
    generation_manifest: Mapping[str, Any] | None = None,
    image_stage: str = "final",
) -> list[str]:
    """Save a BHWC image batch with portable parameters and generation metadata.

    ``metadata`` is one parameters string for every image, or one per image.
    """
    target_dir, basename = resolve_output_target(
        output_dir,
        filename,
        subdir,
        time_format,
        counter,
        image.shape[2],
        image.shape[1],
    )
    target_dir.mkdir(parents=True, exist_ok=True)
    # JPEG cannot store an alpha channel; promote 4-channel RGBA outputs to PNG.
    effective_extension = (
        ALPHA_OUTPUT_FORMAT
        if image.ndim == 4 and image.shape[-1] == 4 and extension.lower() in {"jpg", "jpeg"}
        else extension
    )

    batch = image.shape[0]
    image_format = (
        "PNG" if effective_extension == "png"
        else "JPEG" if effective_extension in {"jpg", "jpeg"}
        else effective_extension.upper()
    )
    # Every item's metadata is encoded before the first file is written, so
    # metadata that cannot be stored fails the batch with nothing on disk.
    payloads = [
        _metadata_payload(
            image_format,
            metadata if metadata is None or isinstance(metadata, str) else metadata[index],
            image_metadata.manifest_for_image(
                generation_manifest,
                stage=image_stage,
                batch_index=index,
                width=image.shape[2],
                height=image.shape[1],
                image_format=effective_extension,
            ) if generation_manifest is not None else None,
        )
        for index in range(batch)
    ]

    paths: list[str] = []
    try:
        for index, payload in enumerate(payloads):
            suffix = "" if batch == 1 else f"_{index:02d}"
            image_file = tensor_to_pil(image, index)
            path = _publish_new(
                target_dir, f"{basename}{suffix}", effective_extension,
                lambda temporary: _encode(image_file, temporary, image_format, quality, payload),
            )
            paths.append(str(path))
            logger.info("saved %s", path)
    except BaseException:
        remove_saved(paths)
        raise
    return paths


def remove_saved(paths: Sequence[str]) -> None:
    """Delete the files a failed save already wrote.

    A save is whole or not at all: an orphan from a failed save would appear
    in the gallery with no job that produced it."""
    for written in paths:
        Path(written).unlink(missing_ok=True)


def _metadata_payload(
    image_format: str,
    parameters: str | None,
    manifest: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """The save options that embed ``parameters`` and ``manifest``."""
    manifest_text = image_metadata.encode_manifest(manifest) if manifest is not None else None
    if image_format == "PNG":
        from PIL.PngImagePlugin import MAX_TEXT_CHUNK, PngInfo

        if manifest_text is not None and len(manifest_text.encode("utf-8")) > MAX_TEXT_CHUNK:
            # Pillow refuses to read a zipped text chunk that inflates past
            # this, so the gallery could not open the file.
            raise ValueError(
                f"generation metadata exceeds the PNG text limit of {MAX_TEXT_CHUNK} bytes"
            )
        info = PngInfo()
        if parameters:
            info.add_text("parameters", parameters)
        if manifest_text:
            info.add_itxt(image_metadata.PNG_KEY, manifest_text, zip=True)
        return {"pnginfo": info, "compress_level": 1}
    options: dict[str, Any] = {"optimize": True}
    if parameters or manifest_text:
        options["exif"] = (
            _jpeg_exif(manifest, parameters)
            if image_format == "JPEG"
            else _build_exif(manifest_text, parameters)
        )
    return options


def _encode(image_file: Any, temporary: Path, image_format: str, quality: int, payload: dict[str, Any]) -> None:
    options = dict(payload)
    if image_format != "PNG":
        options["quality"] = quality
    image_file.save(temporary, format=image_format, **options)


def _publish_new(directory: Path, stem: str, extension: str, write: Any) -> Path:
    """Write a new file ``stem.extension`` in ``directory``, or
    ``stem_NN.extension`` with the first free ``NN``. Publishing never
    replaces a file, so concurrent savers that pick the same name each get
    their own."""
    collision = 0
    while True:
        name = f"{stem}.{extension}" if not collision else f"{stem}_{collision:02d}.{extension}"
        path = directory / name
        collision += 1
        if os.path.lexists(path):
            continue
        try:
            with atomic_file(path, replace=False) as temporary:
                write(temporary)
        except FileExistsError:
            continue
        return path


def build_a1111_parameters(
    positive: str,
    negative: str,
    steps: int,
    sampler: str,
    cfg: float,
    seed: int,
    width: int,
    height: int,
    model_name: str = "",
) -> str:
    """Build an A1111-compatible image parameter string."""
    return (
        f"{positive}\n"
        f"Negative prompt: {negative}\n"
        f"Steps: {steps}, Sampler: {sampler}, CFG scale: {cfg}, Seed: {seed}, "
        f"Size: {width}x{height}, Model: {model_name}, Version: imago"
    )
