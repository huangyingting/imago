#!/usr/bin/env python3
"""Install the pinned official MOSS-Image-SFT bundle without remote Python."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

from krea2pipe.loaders import DEFAULT_MODEL_ROOT
from krea2pipe.moss import (
    DMD_NAME, DMD_REPO, DMD_REVISION,
    MODEL_NAME, MODEL_REPO, MODEL_REVISION, require_bundle,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", default=DEFAULT_MODEL_ROOT)
    parser.add_argument("--variant", choices=("sft", "dmd"), default="sft")
    args = parser.parse_args()
    root = Path(args.model_root).expanduser().resolve()
    snapshot_download(
        MODEL_REPO,
        revision=MODEL_REVISION,
        local_dir=root / "diffusion_models" / MODEL_NAME,
        allow_patterns=[
            "model_index.json", "LICENSE", "README.md",
            "transformer/*.json", "transformer/*.safetensors",
            "text_encoder/*.json", "text_encoder/*.safetensors",
            "tokenizer/*", "vae/*.json", "vae/*.safetensors",
        ],
    )
    if args.variant == "dmd":
        snapshot_download(
            DMD_REPO,
            revision=DMD_REVISION,
            local_dir=root / "diffusion_models" / DMD_NAME,
            allow_patterns=["README.md", "lora.safetensors"],
        )
        print(f"Installed {require_bundle(DMD_NAME, str(root))}")
    print(f"Installed {require_bundle(MODEL_NAME, str(root))}")


if __name__ == "__main__":
    main()
