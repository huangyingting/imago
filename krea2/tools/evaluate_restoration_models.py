#!/usr/bin/env python3
"""Evaluate restoration checkpoints without importing third-party model code."""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import hashlib
import json
import time
from pathlib import Path

import spandrel
import torch
import torch.nn.functional as F
from PIL import Image
from torch import Tensor, nn

from krea2pipe import image_ops


class DeepInvDnCNN(nn.Module):
    """Twenty-layer bias-only DnCNN matching DeepInv's published checkpoint."""

    def __init__(self) -> None:
        super().__init__()
        self.in_conv = nn.Conv2d(3, 64, 3, padding=1)
        self.conv_list = nn.ModuleList(
            nn.Conv2d(64, 64, 3, padding=1) for _ in range(18)
        )
        self.out_conv = nn.Conv2d(64, 3, 3, padding=1)

    def forward(self, image: Tensor) -> Tensor:
        hidden = torch.relu(self.in_conv(image))
        for layer in self.conv_list:
            hidden = torch.relu(layer(hidden))
        return self.out_conv(hidden) + image


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while chunk := file.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _load_source(path: Path, size: int) -> Tensor:
    image = Image.open(path).convert("RGB")
    width, height = image.size
    edge = min(width, height)
    left = (width - edge) // 2
    top = (height - edge) // 2
    image = image.crop((left, top, left + edge, top + edge))
    image = image.resize((size, size), Image.Resampling.LANCZOS)
    return image_ops.pil_to_tensor(image).movedim(-1, 1)


def _load_model(
    path: Path,
    device: torch.device,
) -> tuple[nn.Module, str, int, int, int]:
    state = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(state, dict) and "in_conv.weight" in state:
        model = DeepInvDnCNN()
        model.load_state_dict(state, strict=True)
        return model.eval().to(device), "DeepInvDnCNN", 3, 3, 1
    descriptor = spandrel.ModelLoader().load_from_state_dict(state).eval()
    if not isinstance(descriptor, spandrel.ImageModelDescriptor):
        raise RuntimeError(f"{path} is not a single-image model")
    return (
        descriptor.to(device),
        descriptor.architecture.id,
        descriptor.input_channels,
        descriptor.output_channels,
        descriptor.scale,
    )


def _psnr(reference: Tensor, candidate: Tensor) -> float:
    error = (reference.float() - candidate.float()).square().mean()
    return float(-10 * torch.log10(error.clamp_min(1e-12)))


def _edge_mae(reference: Tensor, candidate: Tensor) -> float:
    def gradients(image: Tensor) -> tuple[Tensor, Tensor]:
        luminance = (
            image[:, 0]
            if image.shape[1] == 1
            else (
                image[:, 0] * 0.2126
                + image[:, 1] * 0.7152
                + image[:, 2] * 0.0722
            )
        )
        return luminance[:, 1:] - luminance[:, :-1], luminance[:, :, 1:] - luminance[:, :, :-1]

    ref_y, ref_x = gradients(reference)
    out_y, out_x = gradients(candidate)
    return float(((ref_y - out_y).abs().mean() + (ref_x - out_x).abs().mean()) / 2)


def _grayscale(image: Tensor) -> Tensor:
    return (
        image[:, 0:1] * 0.2126
        + image[:, 1:2] * 0.7152
        + image[:, 2:3] * 0.0722
    )


def _jpeg_degrade(image: Tensor, quality: int) -> Tensor:
    converted = image
    if converted.shape[1] == 1:
        converted = converted.expand(-1, 3, -1, -1)
    converted = image_ops.tensor_to_pil(converted.movedim(1, -1))
    from io import BytesIO

    buffer = BytesIO()
    converted.save(buffer, format="JPEG", quality=quality)
    buffer.seek(0)
    restored = image_ops.pil_to_tensor(Image.open(buffer)).movedim(-1, 1).to(image.device)
    return _grayscale(restored) if image.shape[1] == 1 else restored


def _degrade(
    clean: Tensor,
    task: str,
    *,
    channels: int,
    scale: int,
    noise_sigma: float,
    jpeg_quality: int,
) -> tuple[Tensor, Tensor]:
    reference = _grayscale(clean) if channels == 1 else clean
    if task == "denoise":
        generator = torch.Generator(device=clean.device).manual_seed(20260927)
        source = (
            reference
            + torch.randn(
                reference.shape,
                generator=generator,
                device=clean.device,
            )
            * noise_sigma
        ).clamp(0, 1)
    elif task == "deblur":
        source = F.avg_pool2d(reference, 7, stride=1, padding=3)
    elif task == "super-resolution":
        if scale <= 1:
            raise ValueError("super-resolution model must have scale greater than one")
        source = F.interpolate(
            reference,
            scale_factor=1 / scale,
            mode="bicubic",
            antialias=True,
        ).clamp(0, 1)
    elif task == "jpeg":
        source = _jpeg_degrade(reference, jpeg_quality)
    else:
        raise ValueError(f"unsupported task {task!r}")
    return source, reference


def _save_image(image: Tensor, path: Path) -> None:
    output = image
    if output.shape[1] == 1:
        output = output.expand(-1, 3, -1, -1)
    image_ops.tensor_to_pil(output.movedim(1, -1)).save(path)


def _evaluate(
    name: str,
    path: Path,
    clean: Tensor,
    task: str,
    noise_sigma: float,
    jpeg_quality: int,
    output_dir: Path | None,
    tile: int,
    overlap: int,
) -> dict[str, object]:
    device = clean.device
    model, architecture, input_channels, output_channels, scale = _load_model(
        path,
        device,
    )
    if input_channels != output_channels:
        raise RuntimeError(f"{name} changes channel count")
    source, reference = _degrade(
        clean,
        task,
        channels=input_channels,
        scale=scale,
        noise_sigma=noise_sigma,
        jpeg_quality=jpeg_quality,
    )
    run = (
        (lambda source: image_ops.tiled_upscale(
            source,
            model,
            tile_x=tile,
            tile_y=tile,
            overlap=overlap,
            upscale_amount=scale,
            output_device=device,
        ))
        if tile
        else model
    )
    backend = (
        torch.backends.cudnn.flags(enabled=False)
        if architecture == "NAFNet"
        else nullcontext()
    )
    with backend, torch.inference_mode():
        run(source)
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    backend = (
        torch.backends.cudnn.flags(enabled=False)
        if architecture == "NAFNet"
        else nullcontext()
    )
    with backend, torch.inference_mode():
        output = run(source).clamp(0, 1)
    torch.cuda.synchronize(device)
    seconds = time.perf_counter() - started

    if output_dir is not None:
        output_dir.mkdir(parents=True, exist_ok=True)
        suffix = (
            f"sigma-{noise_sigma * 255:g}"
            if task == "denoise"
            else task
        )
        _save_image(reference, output_dir / f"{name}-{suffix}-reference.png")
        _save_image(source, output_dir / f"{name}-{suffix}-input.png")
        _save_image(output, output_dir / f"{name}-{suffix}.png")

    result = {
        "model": name,
        "architecture": architecture,
        "checkpoint": str(path),
        "sha256": _sha256(path),
        "bytes": path.stat().st_size,
        "task": task,
        "scale": scale,
        "noise_sigma_255": noise_sigma * 255,
        "jpeg_quality": jpeg_quality if task == "jpeg" else None,
        "baseline_psnr_db": _psnr(reference, F.interpolate(
            source,
            size=reference.shape[-2:],
            mode="bicubic",
            antialias=True,
        )),
        "output_psnr_db": _psnr(reference, output),
        "edge_mae": _edge_mae(reference, output),
        "seconds": seconds,
        "peak_cuda_bytes": torch.cuda.max_memory_allocated(device),
        "minimum": float(output.min()),
        "maximum": float(output.max()),
        "finite": bool(torch.isfinite(output).all()),
        "cudnn_enabled": architecture != "NAFNet",
        "tile": tile or None,
        "overlap": overlap if tile else None,
    }
    del model, source, output
    torch.cuda.empty_cache()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument(
        "--model",
        action="append",
        required=True,
        metavar="NAME=PATH",
    )
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument(
        "--task",
        choices=("denoise", "deblur", "super-resolution", "jpeg"),
        default="denoise",
    )
    parser.add_argument("--noise-sigma-255", type=float, default=25)
    parser.add_argument("--jpeg-quality", type=int, default=20)
    parser.add_argument("--tile", type=int, default=0)
    parser.add_argument("--overlap", type=int, default=32)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        raise RuntimeError("checkpoint evaluation requires CUDA")
    if args.size < 64 or args.size % 64:
        raise ValueError("size must be at least 64 and divisible by 64")
    if not 0 <= args.noise_sigma_255 <= 100:
        raise ValueError("noise-sigma-255 must be between 0 and 100 inclusive")
    if not 1 <= args.jpeg_quality <= 100:
        raise ValueError("jpeg-quality must be between 1 and 100")
    if args.tile and (args.tile < 64 or args.tile % 8):
        raise ValueError("tile must be zero or a multiple of 8 at least 64")
    if not 0 <= args.overlap < (args.tile or args.size):
        raise ValueError("overlap must be non-negative and smaller than tile")

    models: list[tuple[str, Path]] = []
    for value in args.model:
        name, separator, raw_path = value.partition("=")
        if not separator or not name or not raw_path:
            raise ValueError("--model must use NAME=PATH")
        path = Path(raw_path)
        if not path.is_file():
            raise FileNotFoundError(path)
        models.append((name, path))

    device = torch.device("cuda")
    clean = _load_source(args.image, args.size).to(device)
    noise_sigma = args.noise_sigma_255 / 255
    results = [
        _evaluate(
            name,
            path,
            clean,
            args.task,
            noise_sigma,
            args.jpeg_quality,
            args.output_dir,
            args.tile,
            args.overlap,
        )
        for name, path in models
    ]
    payload = {
        "source": str(args.image),
        "size": args.size,
        "device": torch.cuda.get_device_name(device),
        "task": args.task,
        "results": results,
    }
    rendered = json.dumps(payload, indent=2)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
