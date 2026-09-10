"""Atomic image output and portable generation parameters."""

from __future__ import annotations

import logging
import os
import socket
import tempfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

from torch import Tensor

from . import metadata as image_metadata
from .image_ops import tensor_to_pil

logger = logging.getLogger(__name__)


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


def save_image_batch(
    image: Tensor,
    output_dir: str,
    filename: str = "%time",
    subdir: str = "",
    extension: str = "jpg",
    quality: int = 100,
    time_format: str = "%Y-%m-%d-%H%M%S",
    metadata: str | None = None,
    counter: int = 0,
    *,
    generation_manifest: Mapping[str, Any] | None = None,
    image_stage: str = "final",
) -> list[str]:
    """Save a BHWC image batch with portable parameters and generation metadata."""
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

    paths = []
    batch = image.shape[0]
    for index in range(batch):
        suffix = "" if batch == 1 else f"_{index:02d}"
        path = str(target_dir / f"{basename}{suffix}.{extension}")
        collision = 1
        while os.path.exists(path):
            path = str(
                target_dir
                / f"{basename}{suffix}_{collision:02d}.{extension}"
            )
            collision += 1
        image_file = tensor_to_pil(image, index)
        manifest_text = None
        if generation_manifest is not None:
            manifest_text = image_metadata.encode_manifest(
                image_metadata.manifest_for_image(
                    generation_manifest,
                    stage=image_stage,
                    batch_index=index,
                    width=image.shape[2],
                    height=image.shape[1],
                    image_format=extension,
                )
            )
        descriptor, temporary = tempfile.mkstemp(
            prefix=f".{basename}-",
            suffix=f".{extension}",
            dir=target_dir,
        )
        os.close(descriptor)
        try:
            if extension == "png":
                from PIL.PngImagePlugin import PngInfo

                info = PngInfo()
                if metadata:
                    info.add_text("parameters", metadata)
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
                    if extension in {"jpg", "jpeg"}
                    else extension.upper()
                )
                save_options: dict[str, Any] = {
                    "optimize": True,
                    "quality": quality,
                }
                if metadata or manifest_text:
                    import piexif
                    import piexif.helper

                    exif: dict[str, dict[int, bytes]] = {}
                    if manifest_text:
                        exif["0th"] = {
                            piexif.ImageIFD.ImageDescription:
                                manifest_text.encode("utf-8")
                        }
                    if metadata:
                        exif["Exif"] = {
                            piexif.ExifIFD.UserComment:
                                piexif.helper.UserComment.dump(
                                    metadata,
                                    encoding="unicode",
                                )
                        }
                    save_options["exif"] = piexif.dump(exif)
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
        f"Size: {width}x{height}, Model: {model_name}, Version: krea2pipe"
    )
