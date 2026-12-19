#!/usr/bin/env python3
"""Idempotent migration script for the canonical family-organized Imago model layout.

Layout enforced under ``--model-root`` (default: ``/data/ComfyUI/models``):
- ``diffusion_models/<family>/<slug>__<variant>.<ext>``
- ``loras/<family>/<collection>/<slug>__v<semver>.safetensors``
- ``loras/_internal/<family>/<slug>__v<semver>.safetensors``
- ``controlnet/<family>/<slug>__<variant>.<ext>``
- ``text_encoders/<encoder-arch>__<precision>.<ext>`` (shared pool)
- ``vae/<vae-arch>__<variant>.<ext>`` (shared pool)
- ``upscale_models/<scale>-<name>.<ext>`` (shared pool, unchanged)

Also migrates ``imago.toml`` and ``state/recipes.json`` (creating ``.bak`` backups
before atomic replacement) so active configurations and saved recipes reference
the new canonical IDs directly.

Usage:
    python3 infra/scripts/migrate-model-layout.py --dry-run
    python3 infra/scripts/migrate-model-layout.py --apply --verify
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

FAMILIES = ("krea2", "moss_image", "qwen_image", "z_image")
WEIGHT_SUFFIXES = (".safetensors", ".sft", ".ckpt", ".pth")

DIFFUSION_RENAMES: dict[str, str] = {
    "moodyKrea2Mix_v50BF16.safetensors": "krea2/krea2-moody-mix__v5.0-bf16.safetensors",
    "moodyKrea2Mix_v70BF16.safetensors": "krea2/krea2-moody-mix__v7.0-bf16.safetensors",
    "krea2_turbo_bf16.safetensors": "krea2/krea2-turbo__bf16.safetensors",
    "Moody-Krea-Mix-v8_00001__clean-int8_convrot.safetensors": "krea2/krea2-moody-mix__v8-int8_convrot.safetensors",
    "Moody-Krea-Mix-v8SE_00001__clean-int8_convrot.safetensors": "krea2/krea2-moody-mix__v8se-int8_convrot.safetensors",
    "moodyProMix_collectorsEdition.safetensors": "z_image/z-image-moody-pro__collectors.safetensors",
    "pornmasterKrea2_v25Turbo_bf16.safetensors": "krea2/krea2-pornmaster__v2.5-turbo-bf16.safetensors",
    "moss_image_sft": "moss_image/moss-image-sft",
    "Moody-Moss-Mix-V4.1_00001__clean-fp8.safetensors": "moss_image/moss-moody-mix__v4.1-fp8.safetensors",
    "Moody-Moss-Mix-V7.2_00001__clean-fp8.safetensors": "moss_image/moss-moody-mix__v7.2-fp8.safetensors",
    "PornMaster_Moss_MIX_V2_int8_convrot.safetensors": "moss_image/moss-pornmaster__v2-int8_convrot.safetensors",
    "qwen_image_2.1_bf16.safetensors": "qwen_image/qwen-image-2.1__bf16.safetensors",
    "z_image_turbo_bf16.safetensors": "z_image/z-image-turbo__bf16.safetensors",
}

TEXT_ENCODER_RENAMES: dict[str, str] = {
    "qwen3vl_4b_bf16.safetensors": "qwen3-vl-4b__bf16.safetensors",
    "qwen3vl_8b_bf16.safetensors": "qwen3-vl-8b__bf16.safetensors",
    "qwen3vl_8b_fp8_scaled.safetensors": "qwen3-vl-8b__fp8.safetensors",
    "qwen_3_4b.safetensors": "qwen3-4b__bf16.safetensors",
    "qwen_3_4b_tokenizer.json": "qwen3-4b.tokenizer.json",
    "moss_image_qwen35_9b": "qwen3.5-9b__bf16",
    "qwen35_9b_int8_convrot.safetensors": "qwen3.5-9b__int8_convrot.safetensors",
    "moss_image_tokenizer": "qwen3.5-9b.tokenizer",
}

VAE_RENAMES: dict[str, str] = {
    "qwen_image_vae.safetensors": "qwen-image-16ch__bf16.safetensors",
    "Wan2.1_VAE.pth": "wan2.1-vae__f16.pth",
    "flux2-vae.safetensors": "flux2-vae__f32.safetensors",
    "moss_image_flux2": "flux2-vae__moss-slim",
    "ae.safetensors": "flux1-ae__f32.safetensors",
    "qwen_image_2.1_vae.safetensors": "qwen-image-64ch-rgba__f32.safetensors",
    "qwen_image_2.1_vae_bf16.safetensors": "qwen-image-64ch-rgba__bf16.safetensors",
}

CONTROLNET_RENAMES: dict[str, str] = {
    "krea2-depth-control-lora__21889413.safetensors": "krea2/krea2-depth-control-lora__21889413.safetensors",
}

INTERNAL_LORA_RENAMES: dict[str, str] = {
    "conradlocke-identity-edit__v1.2.0.safetensors": "krea2/conradlocke-identity-edit__v1.2.0.safetensors",
    "krea2-turbo-distill-4step__v1.0.0.safetensors": "krea2/krea2-turbo-distill-4step__v1.0.0.safetensors",
    "krea2-turbo-sda__v1.0.0.safetensors": "krea2/krea2-turbo-sda__v1.0.0.safetensors",
    "ostris-krea2-style-reference__v1.0.0.safetensors": "krea2/ostris-krea2-style-reference__v1.0.0.safetensors",
    "lodestones-moss-image-sft-8step-dmd__v1.0.0.safetensors": "moss_image/lodestones-moss-image-sft-8step-dmd__v1.0.0.safetensors",
}

LORA_COLLECTION_RENAMES: dict[str, str] = {
    "characters": "krea2/characters",
    "human-controls": "krea2/human-controls",
    "image-controls": "krea2/image-controls",
    "independent-characters": "krea2/independent-characters",
    "styles": "krea2/styles",
    "moss-styles": "moss_image/styles",
}

_KREA2_KEY = re.compile(r"^blocks\.\d+\.attn\.qknorm\.")
_ZIMAGE_KEY = re.compile(r"^cap_embedder\.")
_QWEN_IMAGE_KEY = re.compile(r"^txt_in\.text_norm\.")


def sniff_safetensors_family(path: Path) -> str | None:
    """Detect diffusion model family directly from a safetensors header."""
    if path.is_dir():
        cfg = path / "config.json"
        if cfg.is_file():
            try:
                data = json.loads(cfg.read_text(encoding="utf-8"))
                if data.get("_class_name") == "MOSSImageTransformer":
                    return "moss_image"
            except (OSError, ValueError):
                pass
        return None
    if path.suffix.lower() not in {".safetensors", ".sft"}:
        return None
    try:
        with path.open("rb") as handle:
            (length,) = struct.unpack("<Q", handle.read(8))
            if not 0 < length <= 64 * 1024 * 1024:
                return None
            header = json.loads(handle.read(length))
    except (OSError, ValueError, struct.error):
        return None
    keys: set[str] = set()
    zimage = False
    for key in header:
        for prefix in ("model.diffusion_model.", "diffusion_model."):
            if key.startswith(prefix):
                key = key[len(prefix) :]
                break
        keys.add(key)
        if _KREA2_KEY.match(key):
            return "krea2"
        if _QWEN_IMAGE_KEY.match(key):
            return "qwen_image"
        if _ZIMAGE_KEY.match(key):
            zimage = True
    if {
        "video_embedder.weight",
        "text_embedder.proj.weight",
        "shared_block_modulation.weight",
        "video_head_modulation.weight",
    } <= keys:
        return "moss_image"
    return "z_image" if zimage else None


def infer_lora_collection_family(directory: Path) -> str:
    manifest = directory / ".imago-collection.json"
    if manifest.is_file():
        try:
            data = json.loads(manifest.read_text(encoding="utf-8"))
            for item in data.get("items", []):
                compat = item.get("compatibility", {})
                for field in ("families", "base_models", "backends"):
                    vals = compat.get(field)
                    if isinstance(vals, list):
                        for v in vals:
                            if v in FAMILIES:
                                return v
        except (OSError, ValueError):
            pass
    return "krea2"


def plan_moves(model_root: Path) -> list[tuple[Path, Path]]:
    """Compute ordered ``(src, dst)`` filesystem moves without touching disk."""
    moves: list[tuple[Path, Path]] = []

    def add_table(subdir: str, table: dict[str, str]) -> None:
        base = model_root / subdir
        if not base.is_dir():
            return
        for old_rel, new_rel in table.items():
            src = base / old_rel
            dst = base / new_rel
            if src.exists() and src.resolve() != dst.resolve():
                moves.append((src, dst))

    add_table("diffusion_models", DIFFUSION_RENAMES)
    add_table("text_encoders", TEXT_ENCODER_RENAMES)
    add_table("vae", VAE_RENAMES)
    add_table("controlnet", CONTROLNET_RENAMES)
    add_table("loras/_internal", INTERNAL_LORA_RENAMES)
    add_table("loras", LORA_COLLECTION_RENAMES)

    planned_srcs = {src for src, _ in moves}

    # Catch any additional unmapped flat diffusion checkpoints by sniffing headers.
    dit_dir = model_root / "diffusion_models"
    if dit_dir.is_dir():
        for entry in sorted(dit_dir.iterdir()):
            if entry in planned_srcs or entry.name.startswith((".", "_")):
                continue
            if entry.is_dir() and entry.name in FAMILIES:
                continue
            if entry.is_file() and entry.suffix.lower() not in WEIGHT_SUFFIXES:
                continue
            family = sniff_safetensors_family(entry)
            if family:
                moves.append((entry, dit_dir / family / entry.name))

    # Catch any additional unmapped flat LoRA collections containing .imago-collection.json.
    lora_dir = model_root / "loras"
    if lora_dir.is_dir():
        for entry in sorted(lora_dir.iterdir()):
            if entry in planned_srcs or entry.name.startswith((".", "_")):
                continue
            if not entry.is_dir() or entry.name in FAMILIES:
                continue
            if (entry / ".imago-collection.json").is_file():
                family = infer_lora_collection_family(entry)
                moves.append((entry, lora_dir / family / entry.name))

    return moves


def rewrite_model_id(value: str) -> str:
    return DIFFUSION_RENAMES.get(value, value)


def rewrite_vae_id(value: str) -> str:
    return VAE_RENAMES.get(value, value)


def rewrite_lora_id(value: str) -> str:
    if value.startswith("_internal/"):
        tail = value[len("_internal/") :]
        if tail in INTERNAL_LORA_RENAMES:
            return "_internal/" + INTERNAL_LORA_RENAMES[tail]
        return value
    parts = value.split("/")
    if len(parts) == 2 and parts[0] in LORA_COLLECTION_RENAMES:
        return f"{LORA_COLLECTION_RENAMES[parts[0]]}/{parts[1]}"
    return value


def rewrite_recipes_json(path: Path, *, apply: bool) -> list[str]:
    changes: list[str] = []
    if not path.is_file():
        return changes
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    for recipe in data.get("recipes", []):
        params = recipe.get("params")
        if not isinstance(params, dict):
            continue
        if "workflow" not in recipe or not recipe.get("workflow"):
            relay = params.get("visual_relay_mode")
            inferred = "visual-guidance" if isinstance(relay, str) and relay != "off" else "text-to-image"
            recipe["workflow"] = inferred
            changes.append(f"recipe[{recipe.get('name')}].workflow: (missing) -> {inferred}")
        if isinstance(params.get("model"), str):
            new_model = rewrite_model_id(params["model"])
            if new_model != params["model"]:
                changes.append(f"recipe[{recipe.get('name')}].model: {params['model']} -> {new_model}")
                params["model"] = new_model
        if isinstance(params.get("decode_vae"), str):
            new_vae = rewrite_vae_id(params["decode_vae"])
            if new_vae != params["decode_vae"]:
                changes.append(f"recipe[{recipe.get('name')}].decode_vae: {params['decode_vae']} -> {new_vae}")
                params["decode_vae"] = new_vae
        if isinstance(params.get("loras"), list):
            for entry in params["loras"]:
                if isinstance(entry, dict) and isinstance(entry.get("name"), str):
                    new_lora = rewrite_lora_id(entry["name"])
                    if new_lora != entry["name"]:
                        changes.append(f"recipe[{recipe.get('name')}].lora: {entry['name']} -> {new_lora}")
                        entry["name"] = new_lora
    if changes and apply:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = path.with_name(f"{path.name}.bak-{stamp}")
        shutil.copy2(path, backup)
        tmp = path.with_name(f"{path.name}.tmp")
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    return changes


def rewrite_toml_config(path: Path, *, apply: bool) -> list[str]:
    changes: list[str] = []
    if not path.is_file():
        return changes
    orig = path.read_text(encoding="utf-8")
    updated = orig
    all_maps: list[tuple[str, str]] = [
        *DIFFUSION_RENAMES.items(),
        *TEXT_ENCODER_RENAMES.items(),
        *VAE_RENAMES.items(),
        *CONTROLNET_RENAMES.items(),
        *((f"_internal/{k}", f"_internal/{v}") for k, v in INTERNAL_LORA_RENAMES.items()),
        *((f"{k}/", f"{v}/") for k, v in LORA_COLLECTION_RENAMES.items()),
    ]
    for old, new in all_maps:
        quoted_old = f'"{old}"'
        quoted_new = f'"{new}"'
        if quoted_old in updated:
            changes.append(f"{path.name}: {old} -> {new}")
            updated = updated.replace(quoted_old, quoted_new)
    if changes and apply:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        shutil.copy2(path, path.with_name(f"{path.name}.bak-{stamp}"))
        tmp = path.with_name(f"{path.name}.tmp")
        tmp.write_text(updated, encoding="utf-8")
        os.replace(tmp, path)
    return changes


def verify_layout(model_root: Path) -> list[str]:
    """Return a list of layout violations under ``model_root`` (empty == clean)."""
    issues: list[str] = []

    dit_dir = model_root / "diffusion_models"
    if dit_dir.is_dir():
        for entry in sorted(dit_dir.iterdir()):
            if entry.name.startswith((".", "_")) or entry.name.startswith("put_"):
                continue
            if not entry.is_dir() or entry.name not in FAMILIES:
                issues.append(f"unclassified diffusion_models entry: {entry}")

    cn_dir = model_root / "controlnet"
    if cn_dir.is_dir():
        for entry in sorted(cn_dir.iterdir()):
            if entry.name.startswith((".", "_")) or entry.name.startswith("put_"):
                continue
            if not entry.is_dir() or entry.name not in FAMILIES:
                issues.append(f"unclassified controlnet entry: {entry}")

    lora_dir = model_root / "loras"
    if lora_dir.is_dir():
        for entry in sorted(lora_dir.iterdir()):
            if entry.name.startswith((".", "_")) or entry.name.startswith("put_"):
                continue
            if not entry.is_dir() or entry.name not in FAMILIES:
                issues.append(f"unclassified loras top-level entry: {entry}")
        internal = lora_dir / "_internal"
        if internal.is_dir():
            for entry in sorted(internal.iterdir()):
                if entry.is_file() and entry.suffix.lower() in WEIGHT_SUFFIXES:
                    issues.append(f"unclassified loras/_internal file: {entry}")

    for old_te in TEXT_ENCODER_RENAMES:
        if (model_root / "text_encoders" / old_te).exists():
            issues.append(f"unmigrated text_encoder: {old_te}")
    for old_vae in VAE_RENAMES:
        if (model_root / "vae" / old_vae).exists():
            issues.append(f"unmigrated vae: {old_vae}")

    return issues


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Migrate Imago model root to canonical family layout.")
    parser.add_argument("--model-root", type=Path, default=Path("/data/ComfyUI/models"))
    parser.add_argument("--imago-config", type=Path, default=Path("/data/imago/imago.toml"))
    parser.add_argument("--state-dir", type=Path, default=Path("/data/imago/state"))
    parser.add_argument("--dry-run", action="store_true", help="Print planned changes without modifying disk.")
    parser.add_argument("--apply", action="store_true", help="Execute moves and rewrite config/recipes.")
    parser.add_argument("--verify", action="store_true", help="Verify layout conformance after migration.")
    args = parser.parse_args(argv)

    if not (args.dry_run or args.apply or args.verify):
        args.dry_run = True

    model_root = args.model_root.expanduser().resolve()
    moves = plan_moves(model_root)
    toml_changes = rewrite_toml_config(args.imago_config, apply=args.apply)
    recipe_changes = rewrite_recipes_json(args.state_dir / "recipes.json", apply=args.apply)

    mode = "APPLY" if args.apply else "DRY-RUN"
    print(f"[{mode}] model_root={model_root}")
    print(f"  Planned filesystem moves: {len(moves)}")
    for src, dst in moves:
        rel_src = src.relative_to(model_root)
        rel_dst = dst.relative_to(model_root)
        print(f"    MOVE {rel_src} -> {rel_dst}")
        if args.apply:
            if dst.exists():
                raise RuntimeError(f"Refusing to overwrite existing destination: {dst}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))

    for line in toml_changes:
        print(f"    TOML {line}")
    for line in recipe_changes:
        print(f"    RECIPE {line}")

    if args.apply:
        for fam in FAMILIES:
            (model_root / "diffusion_models" / fam).mkdir(parents=True, exist_ok=True)

    if args.verify:
        issues = verify_layout(model_root)
        if issues:
            print(f"[VERIFY] FAILED ({len(issues)} issue(s)):")
            for issue in issues:
                print(f"  - {issue}")
            return 1
        print("[VERIFY] OK — canonical family layout verified with 0 issues.")

    return 0


if __name__ == "__main__":
    sys.exit(main())
