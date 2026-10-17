"""Local, offline MOSS-Image-SFT assets and native inference."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import Tensor

if TYPE_CHECKING:
    from .pipeline import Krea2Models
    from .workflow import WorkflowConfig

logger = logging.getLogger(__name__)
MODEL_NAME = "MOSS-Image-SFT"
MODEL_REPO = "OpenMOSS-Team/MOSS-Image-SFT"
MODEL_REVISION = "fc5de0d56fc910cbca6f6625a70f5f582b26deb1"


def is_moss_model(name: str) -> bool:
    return Path(name).name.casefold() == MODEL_NAME.casefold()


def require_bundle(name: str, model_root: str) -> Path:
    from .loaders import resolve_model

    root = Path(resolve_model("diffusion_models", name, model_root))
    if not root.is_dir():
        raise FileNotFoundError(
            f"MOSS-Image-SFT bundle not found: {root}. "
            "Run tools/download_moss_image.py to install the official model."
        )
    for component, expected in (
        ("", "MOSSImagePipeline"),
        ("transformer", "MOSSImageTransformer"),
        ("text_encoder", "qwen3_5"),
        ("vae", "AutoencoderKLFlux2"),
    ):
        path = root / component / ("config.json" if component else "model_index.json")
        config = json.loads(path.read_text())
        field = "model_type" if component == "text_encoder" else "_class_name"
        if not isinstance(config, dict) or config.get(field) != expected:
            raise ValueError(f"Unsupported MOSS component configuration: {path}")
        if component:
            index = root / component / (
                "model.safetensors.index.json" if component == "text_encoder"
                else "diffusion_pytorch_model.safetensors.index.json"
            )
            if index.is_file():
                index_data = json.loads(index.read_text())
                mapping = index_data.get("weight_map") if isinstance(index_data, dict) else None
                if not isinstance(mapping, dict) or not mapping:
                    raise ValueError(f"Invalid MOSS weight index: {index}")
                weights = list(mapping.values())
                if any(
                    not isinstance(weight, str)
                    or Path(weight).name != weight
                    or not weight.endswith(".safetensors")
                    for weight in weights
                ):
                    raise ValueError(f"Invalid MOSS shard path: {index}")
            else:
                weights = {
                    "model.safetensors" if component == "text_encoder"
                    else "diffusion_pytorch_model.safetensors"
                }
            for weight in weights:
                path = root / component / weight
                if not path.is_file() or not path.stat().st_size:
                    raise FileNotFoundError(f"MOSS weight shard not found or empty: {path}")
    for filename in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        path = root / "tokenizer" / filename
        if not path.is_file():
            raise FileNotFoundError(f"MOSS tokenizer file not found: {path}")
    return root


def validate_moss_settings(cfg: WorkflowConfig) -> None:
    """Never reuse Krea-only adapters, latents, or sampling programs on MOSS."""
    unsupported = {
        "LoRAs": any(strength for _, strength in cfg.loras),
        "Identity Edit": cfg.edit_enabled,
        "Style Reference": cfg.style_reference_enabled,
        "structure control": cfg.structure_control_enabled,
        "visual relay": cfg.visual_relay_mode != "off",
        "Fast performance": cfg.performance_mode != "standard",
        "Explore variation": cfg.variation_mode != "stable",
        "tiled redraw": cfg.run_tiled_redraw,
        "anatomy review": cfg.anatomy_review,
        "seed variance": bool(cfg.seed_variance_strength),
        "prompt adherence": bool(cfg.prompt_adherence_strength) or cfg.prompt_adherence_text_scale != 1,
        "negative-conditioning guidance": bool(cfg.negative_guidance_strength),
        "separate decode VAE": cfg.decode_vae_name is not None,
        "packed DiT backends": cfg.fp8_backend not in {"auto", "convert"} or cfg.int8_backend not in {"auto", "convert"},
    }
    for feature, enabled in unsupported.items():
        if enabled:
            raise ValueError(f"MOSS-Image-SFT does not support {feature}")
    if cfg.sampler_name != "euler" or cfg.scheduler != "moss":
        raise ValueError("MOSS-Image-SFT requires sampler=euler and scheduler=moss (shift 5)")
    width, height = cfg.resolve_size()
    if width % 16 or height % 16:
        raise ValueError("MOSS-Image-SFT dimensions must be multiples of 16")


class MossPipeline:
    """Use the official DiT equations, Qwen3.5 conditioning and FLUX.2 VAE."""

    def __init__(self, config: Krea2Models):
        self.config = config
        self.device, self.dtype = config.device, config.dtype
        self.root = require_bundle(config.dit_model_name, config.model_root)
        self._dit = None
        self._text_encoder = None
        self._tokenizer = None
        self._vae = None

    @property
    def dit(self):
        if self._dit is None:
            from .models.moss_image import MOSSImageTransformer

            logger.info("loading MOSS-Image-SFT diffusion model %s", self.root)
            self._dit = MOSSImageTransformer.from_pretrained(
                self.root / "transformer", torch_dtype=self.dtype,
                local_files_only=True,
            ).eval().requires_grad_(False).to(self.device)
        return self._dit

    @torch.inference_mode()
    def encode_prompt(self, prompt: str) -> Tensor:
        if self._text_encoder is None:
            from transformers import AutoModel, AutoTokenizer

            logger.info("loading MOSS Qwen3.5 text encoder %s", self.root)
            self._tokenizer = AutoTokenizer.from_pretrained(
                self.root / "tokenizer", local_files_only=True,
                trust_remote_code=False,
            )
            self._text_encoder = AutoModel.from_pretrained(
                self.root / "text_encoder", dtype=self.dtype,
                local_files_only=True, trust_remote_code=False,
            ).eval().requires_grad_(False).to(self.device)
        formatted = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}], tokenize=False,
            add_generation_prompt=True, enable_thinking=True,
        )
        inputs = self._tokenizer(formatted, return_tensors="pt")
        if inputs.input_ids.shape[1] > 4096:
            raise ValueError("MOSS prompt exceeds 4096 tokens including the chat template")
        inputs = inputs.to(self.device)
        return self._text_encoder(**inputs, use_cache=False, return_dict=True).last_hidden_state

    def encode_prompt_weighted(self, prompt: str) -> Tensor:
        # Parentheses and JSON are literal MOSS prompt content, not Krea weights.
        return self.encode_prompt(prompt)

    @staticmethod
    def empty_latent(width: int, height: int, batch_size: int = 1) -> Tensor:
        return torch.zeros(batch_size, 128, height // 16, width // 16)

    @torch.inference_mode()
    def sample(
        self, cond: Tensor, latent: Tensor, seed: int, steps: int, cfg: float,
        sampler_name: str, scheduler: str, *, negative_cond: Tensor | None = None,
        latent_is_empty: bool = True, prompt_adherence_strength: float = 0,
        prompt_adherence_text_scale: float = 1, negative_guidance_strength: float = 0,
        negative_guidance_steps: int = 5, runtime_adapter_windows: tuple = (),
    ) -> Tensor:
        from .models.moss_image import moss_sigmas

        if sampler_name != "euler" or scheduler != "moss" or not latent_is_empty:
            raise ValueError("MOSS supports text-to-image Euler/moss sampling only")
        if prompt_adherence_strength or prompt_adherence_text_scale != 1 or negative_guidance_strength or runtime_adapter_windows:
            raise ValueError("MOSS does not support Krea conditioning enhancements")
        if cfg != 1 and negative_cond is None:
            raise ValueError("MOSS CFG requires negative conditioning")
        batch = latent.shape[0]
        positive = cond.expand(batch, -1, -1)
        negative = negative_cond.expand(batch, -1, -1) if negative_cond is not None else None
        noise = torch.randn(
            latent.shape, generator=torch.Generator("cpu").manual_seed(seed),
            dtype=torch.float32,
        ).to(self.device)
        sigmas = moss_sigmas(steps).to(self.device)
        for sigma, next_sigma in zip(sigmas[:-1], sigmas[1:]):
            prediction = self.dit(noise, sigma * 1000, positive).float()
            if cfg != 1:
                uncond = self.dit(noise, sigma * 1000, negative, skip_layers=(22,)).float()
                prediction = uncond + cfg * (prediction - uncond)
            noise = noise + (next_sigma - sigma) * prediction
        return noise

    @torch.inference_mode()
    def vae_decode(self, latent: Tensor) -> Tensor:
        if self._vae is None:
            from diffusers import AutoencoderKLFlux2

            self._vae = AutoencoderKLFlux2.from_pretrained(
                self.root / "vae", torch_dtype=torch.float32, local_files_only=True,
            ).eval().requires_grad_(False).to(self.device)
            self._vae.enable_tiling()
        z = latent.to(device=self.device, dtype=torch.float32)
        bn, eps = self._vae.bn, self._vae.config.batch_norm_eps
        z = z * (bn.running_var + eps).sqrt().to(z).view(1, -1, 1, 1) + bn.running_mean.to(z).view(1, -1, 1, 1)
        b, c, h, w = z.shape
        z = z.reshape(b, c // 4, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(b, c // 4, 2 * h, 2 * w)
        image = self._vae.decode(z, return_dict=False)[0]
        return ((image.float().clamp(-1, 1) + 1) / 2).movedim(1, -1)

    def release_dit(self) -> None:
        self._dit = None
        self._text_encoder = None
        self._tokenizer = None
        self._vae = None
