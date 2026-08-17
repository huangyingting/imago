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
from .anatomy_review import (
    DEFAULT_INSTRUCTION,
    LIMB_CENSUS_MAX,
    AnatomyReviewSettings,
    parse_anatomy_flag,
    parse_anatomy_verification,
    review_head_match,
    review_limb_census,
)
from .models.text_encoder import ANATOMY_VERIFICATION_SYSTEM_PROMPT

__all__ = [
    "DEFAULT_INSTRUCTION",
    "discover_images",
    "main",
    "parse_anatomy_flag",
    "parse_anatomy_verification",
]

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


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


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Flag only proven severe extra, missing, detached, or displaced anatomy."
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
        default=128,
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
        help="anatomy-check instruction sent with each image",
    )
    parser.add_argument(
        "--no-head-match",
        dest="head_match",
        action="store_false",
        help="skip the multi-view vote that catches a head grossly mismatched "
             "to its body",
    )
    parser.add_argument(
        "--limb-census",
        action="store_true",
        help="count thighs in the hip band and flag more than "
             f"{LIMB_CENSUS_MAX}",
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
    instruction = args.instruction.strip()
    if not instruction:
        raise ValueError("instruction must not be empty")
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
            analysis = encoder.analyze_images(
                [image],
                instruction,
                grounding_px=args.grounding_px,
                max_new_tokens=args.max_new_tokens,
                seed=args.seed + index - 1,
                temperature=args.temperature,
            )
            flagged = parse_anatomy_flag(analysis)
            verification = None
            if flagged:
                candidate = analysis
                verification = encoder.analyze_images(
                    [image],
                    (
                        "CANDIDATE FINDING TO VERIFY:\n"
                        f"{candidate}\n\n"
                        "Reject this finding unless its exact severe anatomical "
                        "claim is unambiguously proven by visible connections."
                    ),
                    grounding_px=args.grounding_px,
                    max_new_tokens=min(args.max_new_tokens, 64),
                    seed=args.seed + index - 1,
                    temperature=0.0,
                    system_prompt=ANATOMY_VERIFICATION_SYSTEM_PROMPT,
                )
                flagged = parse_anatomy_verification(verification)
                if not flagged:
                    analysis = "RESULT: PASS"
            head_match_views: tuple[tuple[str, bool], ...] = ()
            if args.head_match and not flagged:
                head_match_views = review_head_match(
                    encoder,
                    image,
                    AnatomyReviewSettings(
                        grounding_px=args.grounding_px,
                        max_new_tokens=args.max_new_tokens,
                    ),
                    seed=args.seed + index - 1,
                )
                if head_match_views and all(m for _, m in head_match_views):
                    flagged = True
                    analysis = (
                        "RESULT: FLAG\n"
                        "SEVERE ANATOMY: head is grossly mismatched to the body "
                        "it is attached to"
                    )
            thigh_count = None
            if args.limb_census and not flagged:
                thigh_count = review_limb_census(
                    encoder,
                    image,
                    AnatomyReviewSettings(),
                    seed=args.seed + index - 1,
                )
                if thigh_count is not None and thigh_count > LIMB_CENSUS_MAX:
                    flagged = True
                    analysis = (
                        "RESULT: FLAG\n"
                        f"SEVERE ANATOMY: {thigh_count} thighs counted in the "
                        "hip band, so at least one leg belongs to no body"
                    )
            record = {
                "analysis": analysis,
                "elapsed_seconds": round(time.monotonic() - started, 3),
                "flagged": flagged,
                "image": str(path),
                "model": args.text_encoder_model,
            }
            if verification is not None:
                record["verification"] = verification
            if thigh_count is not None:
                record["thigh_count"] = thigh_count
            if head_match_views:
                record["head_match_views"] = {
                    name: ("mismatch" if mismatch else "match")
                    for name, mismatch in head_match_views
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
