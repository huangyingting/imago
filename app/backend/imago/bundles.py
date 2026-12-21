"""Model bundles: complete, compatible sets of model components.

Provisioning declares bundles in ``infra/models.yml``. This
package ships a generated copy, ``model_bundles.json``, so the runtime needs no
provisioning checkout. Regenerate it with::

    uv run python -m imago.bundles --write

A bundle names its backend and family, its license, and its components by
role (``dit``, ``text_encoder``, ``vae``, optional ``decode_vae``). The runtime
resolves a selected diffusion model to its bundle, so a request fails during
validation, not while loading tensors, when:

- a required component is missing; or
- the file belongs to a different model family.

Checkpoints that are installed but not declared stay usable. Their family is
read from the safetensors key layout. Krea2-shaped files become implicit
``local:<file>`` bundles that require only the checkpoint itself, which keeps
earlier behavior; preflight still reports a missing text encoder or VAE.
Files positively identified as another family are kept out of Krea2 choices.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import struct
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable

from .backends.base import LicensePolicy
from .loaders import available_models, normalize_model_root

BUNDLES_PATH = Path(__file__).with_name("model_bundles.json")
PROVISIONING_MANIFEST = (
    Path(__file__).resolve().parents[3] / "infra" / "models.yml"
)
BUNDLE_SCHEMA_VERSION = 2
LOCAL_BUNDLE_PREFIX = "local:"
REQUIRED_ROLES = {
    "krea2": ("dit", "text_encoder", "vae"),
    "moss_image": ("dit", "text_encoder", "tokenizer", "vae"),
    "moss_image_dmd": ("dit", "text_encoder", "tokenizer", "vae", "adapter"),
    "z_image": ("dit", "text_encoder", "tokenizer", "vae"),
    "qwen_image": ("dit", "text_encoder", "vae"),
}

_HEADER_LIMIT = 64 * 1024 * 1024
_STRIPPED_PREFIXES = ("model.diffusion_model.", "diffusion_model.")
_KREA2_KEY = re.compile(r"^blocks\.\d+\.attn\.qknorm\.")
_ZIMAGE_KEY = re.compile(r"^cap_embedder\.")
_QWEN_IMAGE_KEY = re.compile(r"^txt_in\.text_norm\.")


@dataclass(frozen=True)
class BundleComponent:
    """One asset a bundle needs, addressed relative to the model root."""

    role: str
    asset: str
    sha256: str | None = None
    size_bytes: int | None = None
    optional: bool = False
    files: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        parts = Path(self.asset).parts
        if (
            len(parts) < 2 or Path(self.asset).is_absolute()
            or any(part in {".", ".."} for part in parts)
            or "\\" in self.asset
        ):
            raise ValueError("bundle assets must stay inside a model category")
        if len(set(self.files)) != len(self.files) or any(
            not isinstance(name, str) or not name or Path(name).name != name
            or name in {".", ".."} or "\\" in name
            for name in self.files
        ):
            raise ValueError("bundle component files must be unique relative filenames")

    def paths(self, model_root: str) -> tuple[Path, ...]:
        root = Path(normalize_model_root(model_root)) / self.asset
        return tuple(root / name for name in self.files) if self.files else (root,)

    @property
    def kind(self) -> str:
        return self.asset.split("/", 1)[0]

    @property
    def name(self) -> str:
        return self.asset.split("/", 1)[1]

    def installed(self, model_root: str) -> bool:
        return all(
            path.is_file() and path.stat().st_size > 0 and os.access(path, os.R_OK)
            for path in self.paths(model_root)
        )

    def as_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "role": self.role,
            "asset": self.asset,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
        }
        if self.optional:
            payload["optional"] = True
        if self.files:
            payload["files"] = list(self.files)
        return payload


@dataclass(frozen=True)
class ModelBundle:
    bundle_id: str
    name: str
    model: str
    backend: str
    family: str
    variant: str
    license: LicensePolicy
    components: tuple[BundleComponent, ...]
    requirements: dict[str, Any] = field(default_factory=dict)
    declared: bool = True

    def component(self, role: str) -> BundleComponent:
        for component in self.components:
            if component.role == role:
                return component
        raise KeyError(role)

    def missing(self, model_root: str) -> tuple[BundleComponent, ...]:
        return tuple(
            component
            for component in self.components
            if not component.optional and not component.installed(model_root)
        )

    def as_json(self, model_root: str | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.bundle_id,
            "name": self.name,
            "backend": self.backend,
            "family": self.family,
            "variant": self.variant,
            "model": self.model,
            "declared": self.declared,
            "license": self.license.as_json(),
            "requirements": dict(self.requirements),
            "components": [c.as_json() for c in self.components],
        }
        if model_root is not None:
            missing = self.missing(model_root)
            payload["installed"] = not missing
            payload["missing"] = [c.role for c in missing]
        return payload


class BundleError(ValueError):
    """A selected model does not resolve to a complete, compatible bundle."""

    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _license(value: dict[str, Any] | None) -> LicensePolicy:
    value = value or {}
    return LicensePolicy(
        license_id=value.get("id"),
        commercial_use=value.get("commercial_use"),
        url=value.get("url"),
        terms=value.get("terms"),
    )


def _bundle_from_json(value: dict[str, Any]) -> ModelBundle:
    components = tuple(
        BundleComponent(
            role=entry["role"],
            asset=entry["asset"],
            sha256=entry.get("sha256"),
            size_bytes=entry.get("size_bytes"),
            optional=bool(entry.get("optional", False)),
            files=tuple(entry.get("files", ())),
        )
        for entry in value["components"]
    )
    bundle = ModelBundle(
        bundle_id=value["id"],
        name=value["name"],
        model=value["model"],
        backend=value["backend"],
        family=value["family"],
        variant=value.get("variant", ""),
        license=_license(value.get("license")),
        components=components,
        requirements=dict(value.get("requirements") or {}),
    )
    return bundle


@lru_cache(maxsize=1)
def declared_bundles() -> tuple[ModelBundle, ...]:
    payload = json.loads(BUNDLES_PATH.read_text(encoding="utf-8"))
    if payload.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise ValueError("unsupported model_bundles.json schema_version")
    return tuple(_bundle_from_json(entry) for entry in payload["bundles"])


@lru_cache(maxsize=256)
def _sniff_family(path: str, size: int, mtime_ns: int) -> str | None:
    del size, mtime_ns  # cache key only
    try:
        with open(path, "rb") as handle:
            (length,) = struct.unpack("<Q", handle.read(8))
            if not 0 < length <= _HEADER_LIMIT:
                return None
            header = json.loads(handle.read(length))
    except (OSError, ValueError, struct.error):
        return None
    zimage = False
    keys = set()
    for key in header:
        for prefix in _STRIPPED_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        keys.add(key)
        if _KREA2_KEY.match(key):
            return "krea2"
        if _ZIMAGE_KEY.match(key):
            zimage = True
        if _QWEN_IMAGE_KEY.match(key):
            return "qwen_image"
    if {
        "video_embedder.weight", "text_embedder.proj.weight",
        "shared_block_modulation.weight", "video_head_modulation.weight",
    } <= keys and any(
        name in keys for name in ("layers.0.proj.q.weight", "layers.0.proj.qkv.weight")
    ):
        return "moss_image"
    return "z_image" if zimage else None


def checkpoint_family(model_root: str, name: str) -> str | None:
    """Return the family a diffusion checkpoint's directory + key layout identifies."""
    from .model_layout import family_from_model_path

    path = Path(normalize_model_root(model_root)) / "diffusion_models" / name
    if path.is_dir():
        try:
            config = json.loads((path / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return family_from_model_path(name)
        return "moss_image" if isinstance(config, dict) and config.get("_class_name") == "MOSSImageTransformer" else family_from_model_path(name)
    if path.suffix.lower() not in {".safetensors", ".sft"}:
        return family_from_model_path(name)
    try:
        stat = path.stat()
    except OSError:
        return family_from_model_path(name)
    return _sniff_family(str(path), stat.st_size, stat.st_mtime_ns) or family_from_model_path(name)


def _family_backends(family: str) -> tuple[str, ...]:
    from .backends.registry import registered_descriptors

    return tuple(d.backend_id for d in registered_descriptors() if d.family == family)


def _finetune_backends(family: str) -> tuple[str, ...]:
    """Variants of ``family`` that undeclared local checkpoints may use."""
    from .backends.registry import descriptor_for

    return tuple(b for b in _family_backends(family) if descriptor_for(b).local_finetunes)


def _local_bundle(cfg: Any, name: str, backend_id: str) -> ModelBundle:
    from .backends.registry import descriptor_for

    descriptor = descriptor_for(backend_id)
    components = [BundleComponent("dit", f"diffusion_models/{name}")]
    requirements = {}
    if descriptor.local_finetune_assets == "configured":
        # An undeclared checkpoint makes no completeness promise: only the
        # checkpoint is required here and preflight reports the rest.
        te_name = cfg.text_encoder_model_name
        vae_name = cfg.vae_name
        components += [
            BundleComponent(
                "text_encoder",
                f"text_encoders/{te_name}",
                optional=True,
            ),
            BundleComponent("vae", f"vae/{vae_name}", optional=True),
        ]
    else:
        # Finetunes of other families reuse the conditioning and VAE of the
        # family's declared bundle; the checkpoint alone cannot render.
        template = template_bundle(descriptor.backend_id)
        if template is not None:
            components += [c for c in template.components if c.role != "dit"]
            requirements = {**template.requirements, "base_bundle": template.bundle_id}
    return ModelBundle(
        bundle_id=f"{LOCAL_BUNDLE_PREFIX}{name}",
        name=Path(name).stem,
        model=name,
        backend=descriptor.backend_id,
        family=descriptor.family,
        variant="local",
        license=descriptor.license,
        components=tuple(components),
        requirements=requirements,
        declared=False,
    )


def installed_bundles(
    cfg: Any,
    backend_id: str = "krea2",
) -> list[ModelBundle]:
    """Bundles whose diffusion checkpoint is installed, in picker order.

    Declared bundles are listed even when another component is missing so
    validation can say what is absent; ``ModelBundle.missing`` reports it.
    """
    declared = [
        bundle
        for bundle in declared_bundles()
        if bundle.backend == backend_id
    ]
    declared_assets = {
        bundle.component("dit").name for bundle in declared_bundles()
    }
    model_root = Path(normalize_model_root(cfg.model_root))
    bundles = [
        bundle for bundle in declared
        if (model_root / bundle.component("dit").asset).exists()
    ]
    names = {
        name
        for name in available_models("diffusion_models", cfg.model_root, recursive=True)
        if len(name.split("/")) == 2 and not name.split("/")[0].startswith((".", "_"))
    }
    for name in sorted(names, key=str.casefold):
        if name in declared_assets:
            continue
        family = checkpoint_family(cfg.model_root, name) or "krea2"
        if _finetune_backends(family) == (backend_id,):
            bundles.append(_local_bundle(cfg, name, backend_id))
    return sorted(bundles, key=lambda bundle: bundle.model.casefold())


def installed_model_names(cfg: Any, backend_id: str = "krea2") -> list[str]:
    """Diffusion checkpoint names a composer may offer for ``backend_id``."""
    return [bundle.model for bundle in installed_bundles(cfg, backend_id)]


def resolve_bundle(
    cfg: Any,
    model: str,
    backend_id: str = "krea2",
) -> ModelBundle:
    """Resolve declared or local component identities without requiring weights."""
    for bundle in declared_bundles():
        if model == bundle.model:
            if bundle.backend != backend_id:
                raise BundleError(
                    "model.family_mismatch",
                    f"{model} belongs to the {bundle.backend} bundle "
                    f"{bundle.bundle_id!r}, not {backend_id}",
                )
            break
    else:
        from .backends.registry import descriptor_for

        family = checkpoint_family(cfg.model_root, model)
        if family is not None and family != descriptor_for(backend_id).family:
            raise BundleError(
                "model.family_mismatch",
                f"{model} is a {family} checkpoint, not {backend_id}",
            )
        bundle = _local_bundle(cfg, model, backend_id)
    return bundle


def bundle_for_model(
    cfg: Any,
    model: str,
    backend_id: str = "krea2",
) -> ModelBundle:
    """Resolve ``model`` to a complete bundle for ``backend_id`` or raise."""
    bundle = resolve_bundle(cfg, model, backend_id)
    missing = bundle.missing(cfg.model_root)
    if missing:
        detail = ", ".join(f"{c.role} ({c.asset})" for c in missing)
        raise BundleError(
            "model.bundle_incomplete",
            f"model bundle {bundle.bundle_id!r} is incomplete: missing {detail}",
        )
    return bundle


def backend_for_model(model_root: str, model: str | None) -> str:
    """Backend that renders ``model``: its declared bundle's, else its layout's.

    Unrecognized or missing checkpoints stay on the default Krea 2 backend so
    existing requests keep their plans.
    """
    if not model:
        return "krea2"
    for bundle in declared_bundles():
        if model == bundle.model:
            return bundle.backend
    family = checkpoint_family(model_root, model)
    if family and not (
        Path(normalize_model_root(model_root)) / "diffusion_models" / model
    ).is_dir():
        # A standalone finetune resolves to the one variant that accepts
        # local finetunes (e.g. MOSS SFT, never an implicit DMD adapter).
        # A missing file resolves the same way so stored jobs naming a
        # deleted finetune still load and fail at render time.
        finetune = _finetune_backends(family)
        if len(finetune) == 1:
            return finetune[0]
    candidates = _family_backends(family) if family else ()
    if len(candidates) > 1:
        raise BundleError(
            "model.variant_ambiguous",
            f"{model} has the {family} architecture but its variant is unknown; "
            "declare a model bundle with the correct backend before using it",
        )
    if family and not candidates:
        raise BundleError("model.backend_unavailable", f"{model} is a {family} checkpoint but no backend is registered for it")
    return candidates[0] if candidates else "krea2"


def declared_bundle(bundle_id: str) -> ModelBundle | None:
    for bundle in declared_bundles():
        if bundle.bundle_id == bundle_id:
            return bundle
    return None


def template_bundle(backend_id: str) -> ModelBundle | None:
    """First declared bundle of ``backend_id``: components for its finetunes."""
    for bundle in declared_bundles():
        if bundle.backend == backend_id:
            return bundle
    return None


def component_sha256(model: str, role: str, name: str | None) -> str | None:
    """Pinned SHA-256 for a declared component, when ``name`` matches it."""
    if name is None:
        return None
    for bundle in declared_bundles():
        if model != bundle.model:
            continue
        # A decode VAE that falls back to the encoding VAE shares its asset.
        for component in bundle.components:
            if component.name == name and (
                component.role == role
                or {component.role, role} == {"vae", "decode_vae"}
            ):
                return component.sha256
    return None


def bundle_id_for_model(model: str | None) -> str | None:
    if model is None:
        return None
    for bundle in declared_bundles():
        if model == bundle.model:
            return bundle.bundle_id
    return f"{LOCAL_BUNDLE_PREFIX}{model}"


# -- generation from the provisioning manifest -------------------------------


def generate(manifest_text: str) -> dict[str, Any]:
    import yaml

    manifest = yaml.safe_load(manifest_text)
    assets = {
        asset["destination"]: asset
        for asset in (*manifest.get("model_assets", []), *manifest.get("comfyui_model_assets", []),
                      *manifest.get("lora_assets", []), *manifest.get("comfyui_lora_assets", []))
    }
    bundles = []
    seen = set()
    models = set()
    for entry in manifest.get("model_bundles", []):
        if entry["id"] in seen:
            raise ValueError(f"duplicate model bundle id: {entry['id']}")
        seen.add(entry["id"])
        components = []
        for component in entry["components"]:
            asset_name = component["asset"]
            asset = assets.get(asset_name)
            files = sorted(name.removeprefix(asset_name + "/") for name in assets if name.startswith(asset_name + "/"))
            if asset is None and not files:
                raise ValueError(
                    f"bundle {entry['id']!r} names unknown asset "
                    f"{component['asset']!r}"
                )
            payload = {
                "role": component["role"],
                "asset": component["asset"],
                "sha256": asset["sha256"] if asset else None,
                "size_bytes": asset["size_bytes"] if asset else sum(assets[f"{asset_name}/{name}"]["size_bytes"] for name in files),
            }
            if files:
                payload["files"] = files
            if component.get("optional"):
                payload["optional"] = True
            components.append(payload)
        roles = [component["role"] for component in components]
        if roles.count("dit") != 1:
            raise ValueError(f"bundle {entry['id']!r} needs exactly one dit")
        for role in entry.get("required_roles", REQUIRED_ROLES.get(entry["backend"], ("dit",))):
            if role not in roles:
                raise ValueError(f"bundle {entry['id']!r} lacks {role}")
        model = entry.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"bundle {entry['id']!r} needs a non-empty model ID")
        if model in models:
            raise ValueError(f"duplicate model ID: {model}")
        models.add(model)
        license_value = entry.get("license") or {}
        bundles.append({
            "id": entry["id"],
            "name": entry["name"],
            "model": model,
            "backend": entry["backend"],
            "family": entry["family"],
            "variant": entry.get("variant", ""),
            "license": {
                "id": license_value.get("id"),
                "commercial_use": license_value.get("commercial_use"),
                "terms": license_value.get("terms"),
                "url": license_value.get("url"),
            },
            "requirements": dict(entry.get("requirements") or {}),
            "components": components,
        })
    return {"schema_version": BUNDLE_SCHEMA_VERSION, "bundles": bundles}


def render(manifest_text: str) -> str:
    return json.dumps(generate(manifest_text), indent=2, sort_keys=True) + "\n"


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m imago.bundles")
    parser.add_argument("--manifest", type=Path, default=PROVISIONING_MANIFEST)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--write", action="store_true")
    group.add_argument("--check", action="store_true")
    args = parser.parse_args(list(argv) if argv is not None else None)
    expected = render(args.manifest.read_text(encoding="utf-8"))
    if args.write:
        BUNDLES_PATH.write_text(expected, encoding="utf-8")
        declared_bundles.cache_clear()
        return 0
    current = BUNDLES_PATH.read_text(encoding="utf-8")
    if current != expected:
        print(f"{BUNDLES_PATH} is stale; run with --write", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
