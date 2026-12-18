"""Pure asset declarations shared by preflight and GPU admission."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ..loaders import normalize_model_root
from ..planning import ExecutionPlan
from .configuration import RuntimeEnvironment

if TYPE_CHECKING:
    from ..bundles import ModelBundle


@runtime_checkable
class BundleValidationBackend(Protocol):
    def validate_assets(self, model_root: str, bundle: ModelBundle) -> None: ...


def foundation_assets(
    environment: RuntimeEnvironment, plan: ExecutionPlan,
) -> tuple[tuple[str, Path], ...]:
    foundation = plan.render.foundation
    root = Path(normalize_model_root(environment.model_root))
    return (
        ("dit", root / "diffusion_models" / foundation.model),
        ("text_encoder", root / "text_encoders" / foundation.text_encoder),
        ("vae", root / "vae" / foundation.vae),
        ("decode_vae", root / "vae" / foundation.decode_vae),
        *(
            ("adapter", root / "loras" / adapter.model)
            for adapter in (*foundation.static_adapters, *foundation.runtime_adapters)
        ),
    )


def qwen_vl_tokenizer_files() -> tuple[Path, ...]:
    root = Path(__file__).parent.parent / "qwen_tokenizer"
    return tuple(root / name for name in ("merges.txt", "vocab.json", "tokenizer_config.json"))
