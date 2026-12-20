"""Validate native MOSS directory components without loading model tensors."""

import json
from pathlib import Path

from ...bundles import ModelBundle
from ...loaders import normalize_model_root


def validate_assets(model_root: str, bundle: ModelBundle) -> None:
    missing = bundle.missing(model_root)
    if missing:
        paths = ", ".join(component.asset for component in missing)
        raise FileNotFoundError(
            f"MOSS model bundle is incomplete: {paths}. "
            "Run tools/download_moss_image.py --variant "
            f"{'dmd' if bundle.backend == 'moss_image_dmd' else 'sft'}."
        )
    root = Path(normalize_model_root(model_root))
    for role, field, expected, index_name in (
        ("dit", "_class_name", "MOSSImageTransformer", "diffusion_pytorch_model.safetensors.index.json"),
        ("text_encoder", "model_type", "qwen3_5", "model.safetensors.index.json"),
        ("vae", "_class_name", "AutoencoderKLFlux2", None),
    ):
        component = bundle.component(role)
        directory = root / component.asset
        if role == "dit" and directory.is_file():
            from .checkpoint import validate_checkpoint

            latent_channels, text_dim, layers = validate_checkpoint(directory)
            if latent_channels != 128 or text_dim != 4096 or layers <= 22:
                raise ValueError(
                    "MOSS checkpoint is incompatible with the shared Qwen3.5/FLUX.2 components "
                    "or negative-branch block 22"
                )
            continue
        if role == "vae" and directory.is_file():
            if directory.suffix.lower() != ".safetensors" or directory.stat().st_size <= 0:
                raise ValueError(f"Unsupported MOSS VAE asset: {directory}")
            continue
        config_path = directory / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(config, dict) or config.get(field) != expected:
            raise ValueError(f"Unsupported MOSS component configuration: {config_path}")
        if index_name is None:
            continue
        index_path = directory / index_name
        index = json.loads(index_path.read_text(encoding="utf-8"))
        weights = index.get("weight_map") if isinstance(index, dict) else None
        if not isinstance(weights, dict) or not weights:
            raise ValueError(f"Invalid MOSS weight index: {index_path}")
        if any(
            not isinstance(name, str) or Path(name).name != name
            or not name.endswith(".safetensors") or name not in component.files
            for name in weights.values()
        ):
            raise ValueError(f"Invalid or undeclared MOSS shard path: {index_path}")
