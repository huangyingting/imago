"""SeedVR2 one-step diffusion upscaler - single image / short clip runner.

This mirrors ``projects/inference_seedvr2_7b.py`` from the official SeedVR
repository (``generation_step`` + ``generation_loop``), reduced to
single-process inference and extended with resolution limits and color correction.
"""

from __future__ import annotations

import gc
import logging
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
from omegaconf import OmegaConf
from torch import Tensor
from torchvision.transforms import Compose, Lambda, Normalize

from ..components import COMPONENTS, Component, ComponentCache
from ..models.vae import DEFAULT_UPSCALE_NYQUIST_DEGRID_LIMIT, suppress_vae_nyquist_grid
from ..resolution import SEEDVR2_MULTIPLE
from .color_fix import apply_color_correction
from .config import load_config
from .infer import FP8_BACKENDS as FP8_BACKENDS, VideoDiffusionInfer
from .parallel import ensure_model_device, get_device
from .seed import set_seed
from .transforms.divisible_crop import DivisibleCrop
from .transforms.na_resize import NaResize

logger = logging.getLogger(__name__)

CONFIG_DIR = Path(__file__).parent / "configs"
#: Text embeddings of the fixed positive / negative prompt, released with the
#: SeedVR2 weights (``pos_emb.pt`` / ``neg_emb.pt`` in the official repo).
EMBED_FILES = ("pos_emb.pt", "neg_emb.pt")
@dataclass
class SeedVR2Config:
    """SeedVR2 inference and output settings."""

    dit_model: str = "seedvr2_ema_7b_fp16.safetensors"
    vae_model: str = "ema_vae_fp16.safetensors"
    variant: str = "7b"
    model_dir: Optional[str] = None
    embeds_dir: Optional[str] = None

    seed: int = 1234567892
    resolution: int = 4096
    max_resolution: int = 4096
    sample_steps: int = 1
    cfg_scale: float = 1.0
    cfg_rescale: float = 0.0
    color_correction: str = "lab"
    degrid: bool = True
    cond_noise_scale: float = 0.0

    device: str = "cuda"
    dtype: str = "bfloat16"
    fp8_backend: str = "auto"
    acceleration_mode: str = "standard"
    #: keep the DiT on the GPU between the encode / decode phases (needs ~17 GB
    #: extra VRAM but avoids two model transfers)
    keep_dit_resident: bool = True

    #: Spatially tiled VAE encode/decode settings.
    #: Stride ``1088 - 64 = 1024`` aligns with 4096/3072/2048 outputs so 4K
    #: 4:3 uses 12 tiles instead of 20 while keeping raised-cosine blending.
    vae_tile: int = 1088
    vae_tile_overlap: int = 64
    #: Tiles per VAE call; ``None`` adapts to free VRAM (A100/H100 safe).
    vae_tile_batch_size: Optional[int] = None

    def config_path(self) -> Path:
        return CONFIG_DIR / f"main_{self.variant}.yaml"


def default_model_dir() -> str:
    from ..loaders import DEFAULT_MODEL_ROOT

    return os.path.join(DEFAULT_MODEL_ROOT, "SEEDVR2")


def _weight_path(name: str, model_dir: str) -> str:
    name = os.path.expanduser(name)
    return name if os.path.isabs(name) else os.path.join(model_dir, name)


def _resolve(name: str, model_dir: str) -> str:
    path = _weight_path(name, model_dir)
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"missing SeedVR2 weight at {path!r}. Download it from "
            "https://huggingface.co/ByteDance-Seed/SeedVR2-7B"
        )
    return path


def resolve_embeddings(
    cfg: SeedVR2Config, *, require_negative: bool = True
) -> tuple[Path, Path]:
    candidates = []
    if cfg.embeds_dir:
        embeds_dir = Path(cfg.embeds_dir).expanduser()
        if not embeds_dir.is_absolute() and cfg.model_dir:
            embeds_dir = Path(cfg.model_dir) / embeds_dir
        candidates.append(embeds_dir)
    candidates.append(Path(__file__).parent / "embeddings")
    if cfg.model_dir:
        candidates.append(Path(cfg.model_dir))
    candidates.append(Path(default_model_dir()))
    required = EMBED_FILES if require_negative else EMBED_FILES[:1]
    for base in candidates:
        if all((base / name).is_file() for name in required):
            return base / EMBED_FILES[0], base / EMBED_FILES[1]
    raise FileNotFoundError(
        " / ".join(required) + " not found (searched: "
        + ", ".join(str(c) for c in candidates)
        + "). They ship with the SeedVR repository and the SeedVR2 weights."
    )


def _vae_memory_limit(
    device: torch.device,
    configured: dict[str, float],
) -> dict[str, float]:
    """Scale VAE chunk budget up on 40+ GiB GPUs (A100/H100) to avoid micro-slicing."""
    limit = dict(configured)
    if device.type == "cuda" and torch.cuda.is_available():
        try:
            total_bytes = torch.cuda.get_device_properties(device).total_memory
        except (AssertionError, RuntimeError):
            total_bytes = 0
        if total_bytes >= 40 * (1024 ** 3):
            limit["conv_max_mem"] = max(float(limit.get("conv_max_mem", 0.5)), 4.0)
            limit["norm_max_mem"] = max(float(limit.get("norm_max_mem", 0.5)), 4.0)
    return limit


class SeedVR2Upscaler:
    """Loads the SeedVR2 DiT + VAE once and upscales images with it."""

    def __init__(self, cfg: SeedVR2Config | None = None):
        self.cfg = cfg or SeedVR2Config()
        self.model_dir = self.cfg.model_dir or default_model_dir()
        self.device = get_device(self.cfg.device)
        self.dtype = getattr(torch, self.cfg.dtype)
        self.runner: VideoDiffusionInfer | None = None
        self._request_lock = threading.RLock()
        self._runtime_settings: tuple | None = None
        self._embedding_cache: dict[str, tuple[tuple, Tensor]] = {}

    def _configure_runtime(self, runner: VideoDiffusionInfer) -> None:
        cfg = self.cfg
        # ``None`` lets each encode/decode size the batch from free VRAM.
        tile_batch_size = (
            max(1, int(cfg.vae_tile_batch_size))
            if cfg.vae_tile_batch_size is not None
            else None
        )
        settings = (
            cfg.cfg_scale, cfg.cfg_rescale, cfg.sample_steps,
            cfg.vae_tile, cfg.vae_tile_overlap, tile_batch_size,
        )
        if settings == self._runtime_settings:
            return
        previous = self._runtime_settings
        self._runtime_settings = None
        runner.config.diffusion.cfg.scale = cfg.cfg_scale
        runner.config.diffusion.cfg.rescale = cfg.cfg_rescale
        runner.config.diffusion.timesteps.sampling.steps = cfg.sample_steps
        if previous is None or cfg.sample_steps != previous[2]:
            runner.configure_diffusion()
        runner.vae_tiling = (
            ((cfg.vae_tile, cfg.vae_tile), (cfg.vae_tile_overlap, cfg.vae_tile_overlap))
            if cfg.vae_tile else None
        )
        runner.vae_tile_batch_size = tile_batch_size
        self._runtime_settings = settings

    # --- setup -------------------------------------------------------------
    def load(self) -> VideoDiffusionInfer:
        """``configure_runner`` of the official inference script."""
        if self.runner is not None:
            self._configure_runtime(self.runner)
            return self.runner
        cfg = self.cfg
        config = load_config(str(cfg.config_path()))
        OmegaConf.set_readonly(config, False)
        config.dit.dtype = cfg.dtype
        config.vae.dtype = cfg.dtype
        config.vae.checkpoint = _resolve(cfg.vae_model, self.model_dir)
        config.diffusion.cfg.scale = cfg.cfg_scale
        config.diffusion.cfg.rescale = cfg.cfg_rescale
        config.diffusion.timesteps.sampling.steps = cfg.sample_steps

        runner = VideoDiffusionInfer(config, device=self.device)
        runner.configure_dit_model(
            checkpoint=_resolve(cfg.dit_model, self.model_dir),
            fp8_backend=cfg.fp8_backend,
            acceleration_mode=cfg.acceleration_mode,
        )
        runner.configure_vae_model()
        if hasattr(runner.vae, "set_memory_limit"):
            runner.vae.set_memory_limit(
                **_vae_memory_limit(self.device, dict(runner.config.vae.memory_limit))
            )
        self._configure_runtime(runner)
        self.runner = runner
        return runner

    def unload(self) -> None:
        with self._request_lock:
            from .dit.rope import RotaryEmbeddingBase

            RotaryEmbeddingBase.get_axial_freqs.cache_clear()
            self.runner = None
            self._runtime_settings = None
            self._embedding_cache.clear()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # --- inference ---------------------------------------------------------
    def _load_text_embed(self, path: Path, role: str) -> Tensor:
        path = path.resolve()
        stat = path.stat()
        device = self.device
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        key = (
            path, stat.st_dev, stat.st_ino, stat.st_size,
            stat.st_mtime_ns, stat.st_ctime_ns, device, self.dtype,
        )
        cached = self._embedding_cache.get(role)
        if cached is None or cached[0] != key:
            embed = torch.load(path, weights_only=True, map_location="cpu").to(
                device, self.dtype
            )
            self._embedding_cache[role] = key, embed
            return embed
        return cached[1]

    def _text_embeds(self) -> dict[str, list[Tensor]]:
        require_negative = self.cfg.cfg_scale != 1.0
        pos_path, neg_path = resolve_embeddings(
            self.cfg, require_negative=require_negative
        )
        return {
            "texts_pos": [self._load_text_embed(pos_path, "positive")],
            "texts_neg": [self._load_text_embed(neg_path, "negative")]
            if require_negative else [],
        }

    @staticmethod
    def _cut_videos(video: Tensor) -> Tensor:
        """Pad the temporal axis to ``4n + 1`` frames (from the official script)."""
        t = video.size(1)
        if t == 1 or (t - 1) % 4 == 0:
            return video
        padding = video[:, -1:].repeat(1, 4 - ((t - 1) % 4), 1, 1)
        return torch.cat([video, padding], dim=1)

    def _generation_step(self, cond_latents: list[Tensor],
                         text_embeds: dict[str, list[Tensor]],
                         independent: bool = False) -> list[Tensor]:
        runner = self.runner
        assert runner is not None
        device = self.device
        noises = []
        aug_noises = []
        for latent in cond_latents:
            if independent:
                # Independent images deliberately reset to the configured seed.
                set_seed(self.cfg.seed, same_across_ranks=True)
            noises.append(torch.randn_like(latent))
            aug_noises.append(torch.randn_like(latent))

        def _add_noise(x: Tensor, aug_noise: Tensor) -> Tensor:
            t = torch.tensor([1000.0], device=device) * self.cfg.cond_noise_scale
            shape = torch.tensor(x.shape[1:], device=device)[None]
            t = runner.timestep_transform(t, shape)
            return runner.schedule.forward(x, aug_noise, t)

        conditions = [
            runner.get_condition(noise, task="sr",
                                 latent_blur=_add_noise(latent_blur, aug_noise))
            for noise, aug_noise, latent_blur in zip(noises, aug_noises, cond_latents)
        ]
        text_embeds = {
            key: value * len(cond_latents) if len(value) == 1 else value
            for key, value in text_embeds.items()
        }

        with torch.no_grad(), torch.autocast(
            device.type,
            self.dtype,
            enabled=device.type == "cuda" and self.dtype != torch.float32,
        ):
            if independent and len(cond_latents) > 1:
                # Preserve batch_size=1 DiT numerics, then group same-shaped VAE
                # decodes. Variable-length attention across multiple images is
                # faster but measurably changes pixels.
                output_latents = []
                for i, (noise, condition) in enumerate(zip(noises, conditions)):
                    one_text = {
                        key: [value[i]] if value else []
                        for key, value in text_embeds.items()
                    }
                    output_latents.extend(runner.inference_latents(
                        noises=[noise],
                        conditions=[condition],
                        dit_offload=not self.cfg.keep_dit_resident,
                        **one_text,
                    ))
                ensure_model_device(runner.vae, device)
                video_tensors = runner.vae_decode(output_latents)
            else:
                video_tensors = runner.inference(
                    noises=noises,
                    conditions=conditions,
                    dit_offload=not self.cfg.keep_dit_resident,
                    **text_embeds,
                )

        return [
            (v[:, None] if v.ndim == 3 else v).permute(1, 0, 2, 3)
            for v in video_tensors
        ]

    @torch.no_grad()
    def _upscale_videos(self, images: list[Tensor], independent: bool) -> list[Tensor]:
        with self._request_lock:
            runner = self.load()
            try:
                return self._upscale_videos_unlocked(images, independent, runner)
            finally:
                runner.clear_vae_temporal_caches()

    def _upscale_videos_unlocked(
        self,
        images: list[Tensor],
        independent: bool,
        runner: VideoDiffusionInfer,
    ) -> list[Tensor]:
        cfg = self.cfg
        device = self.device
        set_seed(cfg.seed, same_across_ranks=True)

        video_transform = Compose([
            NaResize(resolution=cfg.resolution, mode="side", downsample_only=False,
                     max_resolution=cfg.max_resolution),
            Lambda(lambda x: torch.clamp(x, 0.0, 1.0)),
            DivisibleCrop((SEEDVR2_MULTIPLE, SEEDVR2_MULTIPLE)),
            Normalize(0.5, 0.5),
            Lambda(lambda x: x.permute(1, 0, 2, 3)),
        ])

        cond_latents = []
        input_videos = []
        ori_lengths = []
        for image in images:
            video = image[..., :3].permute(0, 3, 1, 2).to(device).float()
            cond = video_transform(video)
            ori_lengths.append(cond.size(1))
            input_videos.append(cond)
            cond_latents.append(self._cut_videos(cond))
            logger.info("SeedVR2 input %s -> %s", tuple(video.shape[-2:]),
                        tuple(cond.shape[-2:]))

        if not cfg.keep_dit_resident:
            ensure_model_device(runner.dit, "cpu")
        ensure_model_device(runner.vae, device)
        cond_latents = runner.vae_encode(cond_latents)
        if not cfg.keep_dit_resident:
            ensure_model_device(runner.vae, "cpu")

        samples = self._generation_step(
            cond_latents, self._text_embeds(), independent=independent
        )
        del cond_latents

        outputs = []
        for sample, ori_length, input_video in zip(samples, ori_lengths, input_videos):
            if ori_length < sample.shape[0]:
                sample = sample[:ori_length]
            reference = (
                input_video[:, None] if input_video.ndim == 3 else input_video
            ).permute(1, 0, 2, 3)[: sample.shape[0]]
            sample = apply_color_correction(
                cfg.color_correction, sample.float(),
                reference.float().to(sample.device),
                fast=cfg.acceleration_mode == "turbo",
            )
            sample = sample.clamp(-1, 1).mul_(0.5).add_(0.5)
            if cfg.degrid:
                sample = suppress_vae_nyquist_grid(
                    sample, limit=DEFAULT_UPSCALE_NYQUIST_DEGRID_LIMIT
                )
            outputs.append(
                sample.permute(0, 2, 3, 1).contiguous().cpu().float()
            )
        return outputs

    @torch.no_grad()
    def upscale(self, image: Tensor) -> Tensor:
        """Upscale one video represented as ``(T, H, W, C)``."""
        return self._upscale_videos([image], independent=False)[0]

    @torch.no_grad()
    def upscale_images(self, image: Tensor) -> Tensor:
        """Upscale independent ``(B, H, W, C)`` images in one model call."""
        outputs = self._upscale_videos(
            [image[i:i + 1] for i in range(image.shape[0])],
            independent=True,
        )
        return outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=0)


OWNER = "finish:seedvr2"
#: Requests share one upscaler and set its per-request settings.
_REQUEST_LOCK = threading.RLock()


def weight_paths(cfg: SeedVR2Config) -> tuple[Path, Path]:
    """The DiT and VAE checkpoints ``cfg`` loads."""
    model_dir = cfg.model_dir or default_model_dir()
    return Path(_resolve(cfg.dit_model, model_dir)), Path(_resolve(cfg.vae_model, model_dir))


def upscaler_component(cfg: SeedVR2Config) -> Component:
    """The DiT + VAE pair ``cfg`` loads, as one shared model component."""
    model_dir = cfg.model_dir or default_model_dir()
    return Component(
        OWNER, "dit", (
            Path(_weight_path(cfg.dit_model, model_dir)), Path(_weight_path(cfg.vae_model, model_dir)),
        ),
        (cfg.variant, cfg.dtype, cfg.fp8_backend, cfg.acceleration_mode), str(cfg.device),
    )


def _upscaler_modules(upscaler: SeedVR2Upscaler) -> tuple[torch.nn.Module, ...]:
    runner = getattr(upscaler, "runner", None)
    if runner is None:
        return ()
    return tuple(
        module for module in (getattr(runner, "dit", None), getattr(runner, "vae", None))
        if isinstance(module, torch.nn.Module)
    )


def _forget_rope_frequencies() -> None:
    from .dit.rope import RotaryEmbeddingBase

    RotaryEmbeddingBase.get_axial_freqs.cache_clear()


def upscaler_loaded(cfg: SeedVR2Config, components: ComponentCache = COMPONENTS) -> bool:
    """Whether ``cfg``'s models are already on the GPU from an earlier call."""
    upscaler = components.resident(upscaler_component(cfg))
    return upscaler is not None and upscaler.runner is not None


def release_upscaler(components: ComponentCache = COMPONENTS) -> None:
    """Drop every loaded upscaler and free its VRAM."""
    for component in components.loaded(OWNER):
        upscaler = components.resident(component)
        if upscaler is not None:
            upscaler.unload()
    components.drop(OWNER)
    _forget_rope_frequencies()


def seedvr2_upscale(
    image: Tensor, cfg: SeedVR2Config | None = None, *,
    components: ComponentCache = COMPONENTS, **overrides,
) -> Tensor:
    """Upscale an IMAGE batch, reusing the models loaded by a previous call.

    The 7B DiT takes ~7 s to load, so the upscaler is a shared component: it
    stays loaded until memory pressure moves it to host memory.
    Images are split into independent one-frame jobs;
    ``SeedVR2Upscaler.upscale`` remains the lower-level video API.
    """
    cfg = cfg or SeedVR2Config()
    if overrides:
        cfg = SeedVR2Config(**{**cfg.__dict__, **overrides})
    component = upscaler_component(cfg)
    components.listen(component, _forget_rope_frequencies)
    with _REQUEST_LOCK:
        upscaler = components.get(component, lambda: SeedVR2Upscaler(cfg), modules=_upscaler_modules)
        upscaler.cfg = cfg
        return upscaler.upscale_images(image)
