#!/usr/bin/env python3
"""Benchmark clean-room restoration experiments on deterministic degradations."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from PIL import Image

from krea2pipe import image_ops, restoration


def _synthetic(size: int) -> torch.Tensor:
    y = torch.linspace(0.05, 0.95, size).view(1, size, 1, 1)
    x = torch.linspace(0, 0.25, size).view(1, 1, size, 1)
    image = torch.cat(((x + y).clamp(0, 1), y.expand_as(x + y), x.expand_as(x + y)), -1)
    image[:, size // 5 : size * 4 // 5, size // 2 :] = torch.tensor(
        [0.82, 0.28, 0.12]
    )
    return image


def _load(path: Path | None, size: int) -> torch.Tensor:
    if path is None:
        return _synthetic(size)
    image = Image.open(path).convert("RGB")
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    return image_ops.pil_to_tensor(image)


def _psnr(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    error = (reference.float() - candidate.float()).square().mean()
    return float(-10 * torch.log10(error.clamp_min(1e-12)))


def _edge_error(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    def gradients(image: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        luminance = (
            image[..., 0] * 0.2126
            + image[..., 1] * 0.7152
            + image[..., 2] * 0.0722
        )
        return (
            luminance[:, 1:] - luminance[:, :-1],
            luminance[:, :, 1:] - luminance[:, :, :-1],
        )

    ref_y, ref_x = gradients(reference)
    out_y, out_x = gradients(candidate)
    return float(((ref_y - out_y).abs().mean() + (ref_x - out_x).abs().mean()) / 2)


def _measure(name: str, operation, source: torch.Tensor, clean: torch.Tensor) -> dict:
    if source.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(source.device)
        torch.cuda.synchronize(source.device)
    started = time.perf_counter()
    output = operation(source)
    if source.device.type == "cuda":
        torch.cuda.synchronize(source.device)
    elapsed = time.perf_counter() - started
    peak = (
        torch.cuda.max_memory_allocated(source.device)
        if source.device.type == "cuda"
        else 0
    )
    return {
        "method": name,
        "seconds": round(elapsed, 6),
        "peak_cuda_bytes": peak,
        "psnr_db": round(_psnr(clean, output), 4),
        "edge_mae": round(_edge_error(clean, output), 8),
        "minimum": round(float(output.min()), 8),
        "maximum": round(float(output.max()), 8),
        "finite": bool(torch.isfinite(output).all()),
        "_image": output,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", nargs="?", type=Path)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--noise-sigma", type=float, default=0.025)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    device = torch.device(args.device)
    clean = _load(args.image, args.size).to(device)
    generator = torch.Generator(device=device).manual_seed(20260927)
    noisy = (clean + torch.randn(clean.shape, generator=generator, device=device) * args.noise_sigma).clamp(0, 1)
    blurred = F.avg_pool2d(
        clean.movedim(-1, 1),
        5,
        stride=1,
        padding=2,
    ).movedim(1, -1)

    results = [
        _measure("noisy-baseline", lambda image: image, noisy, clean),
        _measure(
            "wavelet",
            lambda image: restoration.wavelet_denoise(image, strength=0.65),
            noisy,
            clean,
        ),
        _measure(
            "non-local-means",
            lambda image: restoration.non_local_means(
                image,
                strength=0.8,
                search_radius=3,
                filtering_h=max(0.02, args.noise_sigma * 2),
            ),
            noisy,
            clean,
        ),
        _measure("blurred-baseline", lambda image: image, blurred, clean),
        _measure(
            "smart-sharpen",
            lambda image: restoration.smart_sharpen(
                image,
                amount=0.8,
                radius=1.2,
                threshold=0.002,
            ),
            blurred,
            clean,
        ),
    ]

    if args.output_dir:
        args.output_dir.mkdir(parents=True, exist_ok=True)
        image_ops.tensor_to_pil(clean).save(args.output_dir / "clean.png")
        image_ops.tensor_to_pil(noisy).save(args.output_dir / "noisy.png")
        image_ops.tensor_to_pil(blurred).save(args.output_dir / "blurred.png")
        for result in results:
            image_ops.tensor_to_pil(result["_image"]).save(
                args.output_dir / f"{result['method']}.png"
            )

    payload = {
        "source": str(args.image) if args.image else "synthetic",
        "size": list(clean.shape[1:3]),
        "noise_sigma": args.noise_sigma,
        "device": str(device),
        "results": [
            {key: value for key, value in result.items() if key != "_image"}
            for result in results
        ],
    }
    rendered = json.dumps(payload, indent=2)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
