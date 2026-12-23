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
read from the safetensors key layout each backend descriptor declares
(``checkpoint_signature``) and they become implicit ``local:<file>`` bundles of
that family's backend. Files no backend recognizes are not offered.

The catalog also publishes, under ``training``, the training profile of every
family whose descriptor declares one (:mod:`imago.backends.training`), for the
training pipeline in ``app/training``.
"""

from __future__ import annotations

import argparse
import json
import os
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

_HEADER_LIMIT = 64 * 1024 * 1024
_STRIPPED_PREFIXES = ("model.diffusion_model.", "diffusion_model.", "transformer.")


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
    default: bool = False
    #: (name under ``loras/``, strength) a configuration starting from this
    #: bundle applies until a request chooses its own.
    loras: tuple[tuple[str, float], ...] = ()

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
        default=bool(value.get("default", False)),
        loras=tuple((entry["name"], float(entry["strength"])) for entry in value.get("loras", ())),
    )
    return bundle


@lru_cache(maxsize=1)
def declared_bundles() -> tuple[ModelBundle, ...]:
    payload = json.loads(BUNDLES_PATH.read_text(encoding="utf-8"))
    if payload.get("schema_version") != BUNDLE_SCHEMA_VERSION:
        raise ValueError("unsupported model_bundles.json schema_version")
    return tuple(_bundle_from_json(entry) for entry in payload["bundles"])


@lru_cache(maxsize=256)
def _header_keys(path: str, size: int, mtime_ns: int) -> frozenset[str]:
    """Tensor names in a safetensors header, without wrapper prefixes."""
    del size, mtime_ns  # cache key only
    try:
        with open(path, "rb") as handle:
            (length,) = struct.unpack("<Q", handle.read(8))
            if not 0 < length <= _HEADER_LIMIT:
                return frozenset()
            header = json.loads(handle.read(length))
    except (OSError, ValueError, struct.error):
        return frozenset()
    keys = set()
    for key in header:
        for prefix in _STRIPPED_PREFIXES:
            if key.startswith(prefix):
                key = key[len(prefix):]
                break
        keys.add(key)
    return frozenset(keys)


def _sniff_family(paths: Iterable[Path]) -> str | None:
    """The one family whose declared key layout matches the checkpoint's
    tensors (across every shard of a sharded checkpoint)."""
    from .backends.registry import registered_descriptors

    keys: frozenset[str] = frozenset()
    for path in paths:
        try:
            stat = path.stat()
        except OSError:
            return None
        keys |= _header_keys(str(path), stat.st_size, stat.st_mtime_ns)
    families = {
        descriptor.family
        for descriptor in registered_descriptors()
        if descriptor.checkpoint_signature is not None
        and descriptor.checkpoint_signature.matches(keys)
    }
    return families.pop() if len(families) == 1 else None


def checkpoint_weights_dir(path: Path) -> Path:
    """Diffusers repositories keep the transformer weights under ``transformer/``."""
    return path / "transformer" if (path / "transformer").is_dir() else path


def directory_checkpoint_files(path: Path) -> tuple[str, ...]:
    """The weight files of a directory checkpoint, relative to
    :func:`checkpoint_weights_dir`: the shards its index names, else its safetensors."""
    base = checkpoint_weights_dir(path)
    for index_name in ("diffusion_pytorch_model.safetensors.index.json", "model.safetensors.index.json"):
        try:
            weight_map = json.loads((base / index_name).read_text(encoding="utf-8")).get("weight_map")
        except (OSError, ValueError, AttributeError):
            continue
        if isinstance(weight_map, dict):
            files = tuple(dict.fromkeys(
                name for name in weight_map.values()
                if isinstance(name, str) and Path(name).name == name
            ))
            if files:
                return files
    return tuple(sorted(p.name for p in base.glob("*.safetensors") if p.is_file()))


def checkpoint_weight_files(path: Path) -> tuple[Path, ...]:
    """A checkpoint's weight files: the file itself, or a directory
    checkpoint's shards (see :func:`directory_checkpoint_files`)."""
    if not path.is_dir():
        return (path,)
    base = checkpoint_weights_dir(path)
    return tuple(base / name for name in directory_checkpoint_files(path))


def checkpoint_family(model_root: str, name: str) -> str | None:
    """Return the family a diffusion checkpoint's directory + key layout identifies."""
    from .backends.registry import registered_descriptors
    from .model_layout import family_from_model_path

    path = Path(normalize_model_root(model_root)) / "diffusion_models" / name
    if path.is_dir():
        base = checkpoint_weights_dir(path)
        try:
            config = json.loads((base / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            config = None
        class_name = config.get("_class_name") if isinstance(config, dict) else None
        family = next(
            (
                descriptor.family for descriptor in registered_descriptors()
                if class_name in descriptor.checkpoint_class_names
            ),
            None,
        )
        files = directory_checkpoint_files(path)
        return (
            family
            or (_sniff_family(base / file for file in files) if files else None)
            or family_from_model_path(name)
        )
    if path.suffix.lower() not in {".safetensors", ".sft"}:
        return family_from_model_path(name)
    return _sniff_family((path,)) or family_from_model_path(name)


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
    path = Path(normalize_model_root(cfg.model_root)) / "diffusion_models" / name
    if path.is_dir():
        weights = checkpoint_weights_dir(path).relative_to(path.parent.parent)
        dit = BundleComponent("dit", f"diffusion_models/{weights}", files=directory_checkpoint_files(path))
    else:
        dit = BundleComponent("dit", f"diffusion_models/{name}")
    components = [dit]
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


def _directory_checkpoints(model_root: Path) -> set[str]:
    """``family/name`` directories under ``diffusion_models`` that hold weights."""
    found = set()
    for family_dir in sorted((model_root / "diffusion_models").glob("*/")):
        if family_dir.name.startswith((".", "_")):
            continue
        for child in family_dir.iterdir():
            if child.is_dir() and not child.name.startswith((".", "_")) and directory_checkpoint_files(child):
                found.add(f"{family_dir.name}/{child.name}")
    return found


def installed_bundles(
    cfg: Any,
    backend_id: str,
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
    } | _directory_checkpoints(model_root)
    for name in sorted(names, key=str.casefold):
        if name in declared_assets:
            continue
        family = checkpoint_family(cfg.model_root, name)
        if family is not None and _finetune_backends(family) == (backend_id,):
            bundles.append(_local_bundle(cfg, name, backend_id))
    return sorted(bundles, key=lambda bundle: bundle.model.casefold())


def resolve_bundle(
    cfg: Any,
    model: str,
    backend_id: str,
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


def backend_for_model(model_root: str, model: str | None) -> str:
    """Backend that renders ``model``: its declared bundle's, else its layout's.

    A missing checkpoint resolves by its ``<family>/`` directory so stored
    jobs naming a deleted finetune still load and fail at render time.
    """
    if not model:
        raise BundleError("model.missing", "no diffusion model selected")
    for bundle in declared_bundles():
        if model == bundle.model:
            return bundle.backend
    family = checkpoint_family(model_root, model)
    if family and not (
        Path(normalize_model_root(model_root)) / "diffusion_models" / model
    ).is_dir():
        # A standalone finetune resolves to the one variant that accepts
        # local finetunes (never a variant that needs a specific adapter).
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
    if not family:
        if not (Path(normalize_model_root(model_root)) / "diffusion_models" / model).exists():
            raise FileNotFoundError(f"diffusion model not found: {model}")
        raise BundleError(
            "model.unrecognized",
            f"{model} is not a diffusion checkpoint any registered backend recognizes",
        )
    if not candidates:
        raise BundleError("model.backend_unavailable", f"{model} is a {family} checkpoint but no backend is registered for it")
    return candidates[0]


def declared_bundle(bundle_id: str) -> ModelBundle | None:
    for bundle in declared_bundles():
        if bundle.bundle_id == bundle_id:
            return bundle
    return None


def default_bundle() -> ModelBundle:
    """The declared bundle marked ``default``: what a configuration renders
    with until a recipe or request chooses another model."""
    defaults = [bundle for bundle in declared_bundles() if bundle.default]
    if len(defaults) != 1:
        raise ValueError("exactly one declared model bundle must be the default")
    return defaults[0]


def template_bundle(backend_id: str) -> ModelBundle | None:
    """First declared bundle of ``backend_id``: components for its finetunes."""
    for bundle in declared_bundles():
        if bundle.backend == backend_id:
            return bundle
    return None


def required_template_bundle(backend_id: str) -> ModelBundle:
    """:func:`template_bundle` for a backend whose own assets (adapters,
    controls, default components) come from its declared bundle."""
    bundle = template_bundle(backend_id)
    if bundle is None:
        raise BundleError(
            "model.bundle_undeclared", f"the {backend_id} backend requires a declared model bundle",
        )
    return bundle


def default_loras(model: str | None) -> tuple[tuple[str, float], ...]:
    """The LoRAs ``model``'s declared bundle applies by default; none for any
    other model."""
    return next((bundle.loras for bundle in declared_bundles() if bundle.model == model), ())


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

    from .backends.registry import descriptor_for

    manifest = yaml.safe_load(manifest_text)
    assets = {
        asset["destination"]: asset
        for asset in (*manifest.get("model_assets", []), *manifest.get("lora_assets", []))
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
        required = entry.get("required_roles") or descriptor_for(entry["backend"]).required_roles
        for role in required:
            if role not in roles:
                raise ValueError(f"bundle {entry['id']!r} lacks {role}")
        model = entry.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ValueError(f"bundle {entry['id']!r} needs a non-empty model ID")
        if model in models:
            raise ValueError(f"duplicate model ID: {model}")
        models.add(model)
        loras = []
        for lora in entry.get("loras") or ():
            if f"loras/{lora['name']}" not in assets:
                raise ValueError(f"bundle {entry['id']!r} names unknown LoRA {lora['name']!r}")
            loras.append({"name": lora["name"], "strength": float(lora["strength"])})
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
            **({"loras": loras} if loras else {}),
            **({"default": True} if entry.get("default") else {}),
        })
    return {
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "bundles": bundles,
        "training": _training_profiles(bundles),
    }


def _training_profiles(bundles: list[dict[str, Any]]) -> dict[str, Any]:
    """Training profiles by family, for the training pipeline, which runs
    outside this environment. A family trains from its backend's first
    declared bundle, so a family without one is not published."""
    from .backends.registry import registered_descriptors

    profiles: dict[str, Any] = {}
    for descriptor in registered_descriptors():
        profile = descriptor.training
        if profile is None:
            continue
        if descriptor.family in profiles:
            raise ValueError(f"family {descriptor.family!r} declares two training profiles")
        bundle = next((item for item in bundles if item["backend"] == descriptor.backend_id), None)
        if bundle is None:
            continue
        roles = {component["role"] for component in bundle["components"]}
        for asset in profile.assets:
            if asset.bundle_role and asset.bundle_role not in roles:
                raise ValueError(
                    f"{descriptor.backend_id} trains with the {asset.bundle_role} of bundle "
                    f"{bundle['id']!r}, which declares none"
                )
        profiles[descriptor.family] = {
            "backend": descriptor.backend_id,
            "family_label": descriptor.family_label or descriptor.display_name,
            "bundle": bundle["id"],
            **profile.as_json(),
        }
    return profiles


def _sorted_keys(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _sorted_keys(value[key]) for key in sorted(value)}
    if isinstance(value, list):
        return [_sorted_keys(item) for item in value]
    return value


def render(manifest_text: str) -> str:
    catalog = generate(manifest_text)
    # Training profiles keep their declared key order: trainers receive their
    # configuration templates exactly as the family wrote them.
    training = catalog.pop("training")
    return json.dumps({**_sorted_keys(catalog), "training": training}, indent=2) + "\n"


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
