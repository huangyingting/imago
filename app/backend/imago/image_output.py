"""Atomic image output and portable generation parameters."""

from __future__ import annotations

import logging
import os
import socket
import tempfile
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime
from pathlib import Path
from typing import Any

from torch import Tensor

from . import metadata as image_metadata
from .image_ops import tensor_to_pil

logger = logging.getLogger(__name__)

#: The image formats imago writes, by file extension.
OUTPUT_FORMATS = ("png", "jpg", "webp")
#: The format images with an alpha channel are written in.
ALPHA_OUTPUT_FORMAT = "png"
#: The extensions a request or the configuration may name: the formats, and
#: ``jpeg`` for ``jpg``.
OUTPUT_EXTENSIONS = (*OUTPUT_FORMATS, "jpeg")
#: JPEG/WebP encoder quality; PNG ignores it.
QUALITY_RANGE = (1, 100)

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
            f"output subdirectory escapes output-dir: {target_dir}"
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

    paths = []
    batch = image.shape[0]
    for index in range(batch):
        suffix = "" if batch == 1 else f"_{index:02d}"
        path = str(target_dir / f"{basename}{suffix}.{effective_extension}")
        collision = 1
        while os.path.exists(path):
            path = str(
                target_dir
                / f"{basename}{suffix}_{collision:02d}.{effective_extension}"
            )
            collision += 1
        image_file = tensor_to_pil(image, index)
        parameters = metadata if metadata is None or isinstance(metadata, str) else metadata[index]
        image_manifest = None
        manifest_text = None
        if generation_manifest is not None:
            image_manifest = image_metadata.manifest_for_image(
                generation_manifest,
                stage=image_stage,
                batch_index=index,
                width=image.shape[2],
                height=image.shape[1],
                image_format=effective_extension,
            )
            manifest_text = image_metadata.encode_manifest(
                image_manifest
            )
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{basename}-",
            suffix=f".{effective_extension}",
            dir=target_dir,
        )
        os.close(descriptor)
        try:
            if effective_extension == "png":
                from PIL.PngImagePlugin import PngInfo

                info = PngInfo()
                if parameters:
                    info.add_text("parameters", parameters)
                if manifest_text:
                    info.add_itxt(
                        image_metadata.PNG_KEY,
                        manifest_text,
                        zip=True,
                    )
                image_file.save(
                    temporary,
                    format="PNG",
                    pnginfo=info,
                    compress_level=1,
                )
            else:
                image_format = (
                    "JPEG"
                    if effective_extension in {"jpg", "jpeg"}
                    else effective_extension.upper()
                )
                save_options: dict[str, Any] = {
                    "optimize": True,
                    "quality": quality,
                }
                if parameters or manifest_text:
                    save_options["exif"] = (
                        _jpeg_exif(image_manifest, parameters)
                        if image_format == "JPEG"
                        else _build_exif(manifest_text, parameters)
                    )
                image_file.save(
                    temporary,
                    format=image_format,
                    **save_options,
                )
            with open(temporary, "rb") as handle:
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            directory_descriptor = os.open(target_dir, os.O_RDONLY)
            try:
                os.fsync(directory_descriptor)
            finally:
                os.close(directory_descriptor)
        except Exception:
            try:
                os.unlink(temporary)
            except FileNotFoundError:
                pass
            raise
        paths.append(path)
        logger.info("saved %s", path)
    return paths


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
