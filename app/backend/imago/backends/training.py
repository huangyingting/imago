"""Training profiles: what a model family declares about training adapters for it.

A family that supports adapter training sets ``training`` on its descriptor.
``python -m imago.bundles --write`` publishes every profile in
``model_bundles.json`` (under ``training``, by family), because the training
pipeline in ``app/training`` runs outside the inference environment and reads
plain JSON. The pipeline holds the trainer drivers: how to install, run, resume
and verify a trainer. The profile holds every fact specific to the family:

- the model files training consumes, either a role of the family's first
  declared bundle (pinned by ``infra/models.yml``) or a pinned file that no
  bundle ships;
- the toolkit checkout that prepares and captions datasets;
- each trainer the family supports, with its pinned checkout and the recipe,
  configuration templates and output contract the trainer driver fills in;
- the adapter it produces, which must be a LoRA format the family loads;
- defaults for new projects and checkpoint evaluation.

Trainer settings are plain JSON the matching driver reads. In configuration
templates, a string value ``"$name"`` is replaced by the driver with the
project's value of ``name`` (paths, epochs, seeds); every other value is the
recipe and is written as declared, in the declared key order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping


@dataclass(frozen=True)
class PinnedFile:
    """A file pinned to a revision of a Hugging Face repository."""

    repository: str
    revision: str
    path: str
    size_bytes: int
    sha256: str

    def as_json(self) -> dict[str, Any]:
        return {
            "repository": self.repository,
            "revision": self.revision,
            "path": self.path,
            "size_bytes": self.size_bytes,
            "sha256": self.sha256,
        }


@dataclass(frozen=True)
class TrainingAsset:
    """A model file training consumes, named ``key`` in a project's
    ``[models]`` table. It is either the ``bundle_role`` component of the
    family's first declared bundle or a pinned ``file`` outside every bundle."""

    key: str
    bundle_role: str = ""
    file: PinnedFile | None = None

    def __post_init__(self) -> None:
        if not self.key or bool(self.bundle_role) == (self.file is not None):
            raise ValueError(
                f"training asset {self.key!r} needs exactly one of a bundle role or a pinned file"
            )

    def as_json(self) -> dict[str, Any]:
        if self.file is not None:
            return {"key": self.key, "file": self.file.as_json()}
        return {"key": self.key, "bundle_role": self.bundle_role}


@dataclass(frozen=True)
class Checkout:
    """A Git checkout pinned to ``revision``, optionally on a local ``branch``."""

    repository: str
    revision: str
    branch: str = ""

    def as_json(self) -> dict[str, Any]:
        payload = {"repository": self.repository, "revision": self.revision}
        if self.branch:
            payload["branch"] = self.branch
        return payload


@dataclass(frozen=True)
class Captioner:
    """The toolkit's caption backend and the training asset it loads."""

    backend: str
    asset: str

    def as_json(self) -> dict[str, Any]:
        return {"backend": self.backend, "asset": self.asset}


@dataclass(frozen=True)
class TrainedAdapter:
    """The adapter training produces: a LoRA ``format`` the family loads,
    the model parts it ``targets``, and the key prefix of every module."""

    format: str
    module_prefix: str
    targets: tuple[str, ...] = ("dit",)

    def as_json(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "module_prefix": self.module_prefix,
            "targets": list(self.targets),
        }


@dataclass(frozen=True)
class Trainer:
    """A trainer the family supports: the driver ``kind``, its pinned
    ``checkout`` (none when it runs from the toolkit), and the ``settings``
    that driver reads (recipe, templates, output contract, defaults)."""

    kind: str
    checkout: Checkout | None = None
    settings: Mapping[str, Any] = field(default_factory=dict)

    def as_json(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"kind": self.kind}
        if self.checkout is not None:
            payload["checkout"] = self.checkout.as_json()
        payload["settings"] = dict(self.settings)
        return payload


@dataclass(frozen=True)
class TrainingProfile:
    """Everything the training pipeline needs to know about one family."""

    #: Native training resolution (width, height): dataset buckets, previews
    #: and evaluation renders.
    resolution: tuple[int, int]
    assets: tuple[TrainingAsset, ...]
    #: Checkout whose environment prepares and captions datasets.
    toolkit: Checkout
    captioner: Captioner
    adapter: TrainedAdapter
    #: Supported trainers; a new project uses the first unless told otherwise.
    trainers: tuple[Trainer, ...]
    #: Sample prompts written for new projects; ``{trigger}`` is replaced.
    sample_prompts: tuple[str, ...]
    #: Free GPU memory training requires before it starts.
    minimum_free_vram_gib: int
    #: LoRA strength checkpoints are evaluated at.
    evaluation_strength: float

    def __post_init__(self) -> None:
        keys = [asset.key for asset in self.assets]
        if len(set(keys)) != len(keys):
            raise ValueError("training assets must have unique keys")
        if self.captioner.asset not in keys:
            raise ValueError(f"the captioner loads undeclared asset {self.captioner.asset!r}")
        kinds = [trainer.kind for trainer in self.trainers]
        if not kinds or len(set(kinds)) != len(kinds):
            raise ValueError("a training profile declares each of at least one trainer once")
        if not self.sample_prompts or any("{trigger}" not in prompt for prompt in self.sample_prompts):
            raise ValueError("every sample prompt must contain {trigger}")

    def as_json(self) -> dict[str, Any]:
        return {
            "resolution": list(self.resolution),
            "assets": [asset.as_json() for asset in self.assets],
            "toolkit": self.toolkit.as_json(),
            "captioner": self.captioner.as_json(),
            "adapter": self.adapter.as_json(),
            "trainers": [trainer.as_json() for trainer in self.trainers],
            "sample_prompts": list(self.sample_prompts),
            "minimum_free_vram_gib": self.minimum_free_vram_gib,
            "evaluation_strength": self.evaluation_strength,
        }
