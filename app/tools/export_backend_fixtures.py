"""Export the per-model backend JSON the Studio receives, for frontend tests.

The Studio must not restate per-model presets (steps, samplers, schedulers,
workflows), so its tests consume exactly what ``/v1/defaults`` publishes.
Run after changing descriptors or sampling profiles:

    cd app && .venv/bin/python tools/export_backend_fixtures.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
FIXTURE = APP / "frontend" / "tests" / "fixtures" / "model-backends.json"

#: Representative checkpoints: one per backend plus MOSS profile variants.
MODELS = {
    "krea2/krea2-moody-mix__v7.0-bf16.safetensors": "krea2",
    "moss_image_sft": "moss_image",
    "moss_image/moss-moody-mix__v7.2-fp8.safetensors": "moss_image",
    "moss_image/moss-pornmaster__v2-int8_convrot.safetensors": "moss_image",
    "moss_image_sft_dmd": "moss_image_dmd",
    "qwen_image/qwen-image-2.1__bf16.safetensors": "qwen_image",
    "z_image/z-image-turbo__bf16.safetensors": "z_image",
}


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
        )
        for model, backend_id in MODELS.items()
    }
    return json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n"


if __name__ == "__main__":
    FIXTURE.parent.mkdir(parents=True, exist_ok=True)
    FIXTURE.write_text(render(), encoding="utf-8")
    print(f"wrote {FIXTURE.relative_to(APP)}")
