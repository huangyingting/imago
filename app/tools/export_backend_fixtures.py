"""Export the per-model backend JSON the Studio receives, for frontend tests.

The Studio must not restate per-model presets (steps, samplers, schedulers,
workflows), so its tests consume exactly what ``/v1/defaults`` publishes.
Run after changing descriptors, sampling profiles or declared bundles:

    cd app && .venv/bin/python tools/export_backend_fixtures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
FIXTURE = APP / "frontend" / "tests" / "fixtures" / "model-backends.json"
#: File name of the undeclared checkpoint exported for each backend that
#: accepts local finetunes, after the family directory and checkpoint prefix.
LOCAL_FINETUNE = "local-finetune__bf16.safetensors"


def models() -> dict[str, tuple[str, str | None]]:
    """Checkpoint -> (backend, declared name): every declared bundle's model,
    plus one undeclared local finetune of each backend that accepts them."""
    sys.path.insert(0, str(APP / "backend"))
    from imago.backends.registry import registered_descriptors
    from imago.bundles import declared_bundles

    selected = {bundle.model: (bundle.backend, bundle.name) for bundle in declared_bundles()}
    for descriptor in registered_descriptors():
        if descriptor.local_finetunes:
            prefix = next(iter(descriptor.checkpoint_prefixes), "")
            selected[f"{descriptor.family}/{prefix}{LOCAL_FINETUNE}"] = (descriptor.backend_id, None)
    return selected


def render() -> str:
    sys.path.insert(0, str(APP / "backend"))
    from imago.http_api import model_backend_payload

    payload = {
        model: model_backend_payload(
            model,
            backend_id,
            decode_vaes=[
                "qwen-image-16ch__bf16.safetensors",
                "flux2-vae__bf16.safetensors",
            ],
            declared_name=declared_name,
        )
        for model, (backend_id, declared_name) in models().items()
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(render(), encoding="utf-8")
    print(f"wrote {FIXTURE.relative_to(APP)}")
