"""Batch image description and quality review with the Qwen3-VL encoder."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image, ImageOps

from . import image_ops, loaders
from .metadata import read_generation_manifest


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
DEFAULT_INSTRUCTION = (
    "Describe this generated image precisely, compare it with the original "
    "generation prompt when provided, and identify visible quality problems. "
    "Prioritize incorrect anatomy, malformed hands or faces, duplicate or merged "
    "objects, implausible geometry, unintended blur, halos, seams, text errors, "
    "lighting inconsistencies, and important missing or contradictory prompt details."
)


def discover_images(
    inputs: Sequence[str | Path],
    *,
    recursive: bool = False,
    limit: int = 0,
) -> list[Path]:
    """Resolve image files from explicit files and directories."""
    if limit < 0:
        raise ValueError("limit must be non-negative")
    found: set[Path] = set()
    for raw in inputs:
        path = Path(raw).expanduser()
        if path.is_file():
            if path.suffix.lower() not in IMAGE_SUFFIXES:
                raise ValueError(f"unsupported image file: {path}")
            found.add(path.resolve())
            continue
        if not path.is_dir():
            raise FileNotFoundError(f"image input does not exist: {path}")
        iterator = path.rglob("*") if recursive else path.glob("*")
        found.update(
            candidate.resolve()
            for candidate in iterator
            if candidate.is_file()
            and candidate.suffix.lower() in IMAGE_SUFFIXES
        )
    images = sorted(found)
    if not images:
        raise FileNotFoundError("no supported images found")
    return images[:limit] if limit else images


def generation_prompt(path: Path) -> str | None:
    """Return the embedded positive generation prompt when available."""
    manifest = read_generation_manifest(path)
    if manifest is None:
        return None
    prompt = manifest.get("prompt")
    if not isinstance(prompt, dict):
        return None
    positive = prompt.get("positive")
    return positive.strip() if isinstance(positive, str) and positive.strip() else None


def build_analysis_prompt(
    instruction: str,
    original_prompt: str | None,
) -> str:
    """Combine the review instruction with optional generation provenance."""
    instruction = instruction.strip()
    if not instruction:
        raise ValueError("instruction must not be empty")
    if original_prompt:
        return (
            f"{instruction}\n\n"
            "ORIGINAL GENERATION PROMPT:\n"
            f"{original_prompt}"
        )
    return (
        f"{instruction}\n\n"
        "No original generation prompt was embedded; mark prompt adherence as unavailable."
    )


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Describe generated images and identify visible issues with Qwen3-VL."
        )
    )
    parser.add_argument("inputs", nargs="+", help="image files or directories")
    parser.add_argument(
        "--output",
        required=True,
        help="JSONL report path",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="recurse into input directories",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="analyze at most this many sorted images; 0 means all",
    )
    parser.add_argument(
        "--model-root",
        default=loaders.DEFAULT_MODEL_ROOT,
        help="model library containing text_encoders",
    )
    parser.add_argument(
        "--text-encoder-model",
        default="qwen3vl_4b_bf16.safetensors",
        help="Qwen3-VL-4B checkpoint under text_encoders",
    )
    parser.add_argument(
        "--grounding-px",
        type=int,
        default=768,
        help="maximum image side presented to Qwen",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=384,
        help="maximum generated analysis tokens",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="0 for deterministic greedy decoding",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--instruction",
        default=DEFAULT_INSTRUCTION,
        help="review instruction sent with each image",
    )
    parser.add_argument(
        "--ignore-generation-prompt",
        action="store_true",
        help="do not compare against embedded generation metadata",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    images = discover_images(
        args.inputs,
        recursive=args.recursive,
        limit=args.limit,
    )
    output = Path(args.output).expanduser()
    output.parent.mkdir(parents=True, exist_ok=True)
    encoder = loaders.load_text_encoder(
        args.text_encoder_model,
        device="cuda",
        dtype=torch.bfloat16,
        model_root=args.model_root,
    )

    with output.open("w", encoding="utf-8") as report:
        for index, path in enumerate(images, start=1):
            started = time.monotonic()
            with Image.open(path) as opened:
                image = image_ops.pil_to_tensor(
                    ImageOps.exif_transpose(opened).convert("RGB")
                )
            original_prompt = (
                None
                if args.ignore_generation_prompt
                else generation_prompt(path)
            )
            prompt = build_analysis_prompt(
                args.instruction,
                original_prompt,
            )
            analysis = encoder.analyze_images(
                [image],
                prompt,
                grounding_px=args.grounding_px,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed + index - 1,
                temperature=args.temperature,
            )
            record = {
                "analysis": analysis,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "image": str(path),
                "model": args.text_encoder_model,
                "original_prompt": original_prompt,
            }
            report.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            )
            report.flush()
            print(
                f"[{index}/{len(images)}] {path.name}: "
                f"{record['elapsed_seconds']:.3f}s",
                flush=True,
            )
    print(f"Wrote {len(images)} analyses to {output}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.", file=sys.stderr)
        raise SystemExit(130)
