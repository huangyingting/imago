"""Native Qwen-Image-2.1 backend (text-to-image, multi-image editing, RGBA alpha, and refine)."""

from __future__ import annotations

import gc
import logging
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

import torch
from torch import Tensor

from .. import accel, image_ops, loaders, performance, sampling, upscale
from ..bundles import resolve_bundle
from ..loaders import normalize_model_root
from ..memory_admission import GIB, batch_activation_bytes, weights_reservation
from ..models.qwen_image21 import (
    QwenImage21Transformer2DModel,
    prefix_kv_cache,
    process_latent_in,
    process_latent_out,
)
from ..models.text_encoder import QWEN3VL_8B_CONFIG, Qwen3VLTextEncoder
from ..models.vae import suppress_vae_nyquist_grid
from ..residency import RESIDENCY, ComponentKey, MemoryReservation, tensor_bytes
from .base import RedrawRequest, RenderRequest, StageTimer
from .configuration import RuntimeEnvironment, model_dtype
from .descriptors import QWEN_IMAGE_DESCRIPTOR
from .render_planning import CompiledRender

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from ..planning import ExecutionPlan
    from ..workflow import WorkflowConfig

BACKEND_ID = "qwen_image"
QWEN_IMAGE21_SHIFT = 0.69
REMOVE_BACKGROUND_PROMPT = "Remove the background, and output a PNG image"
_ALPHA_PROMPT_RE = re.compile(
    r"transparent|alpha\s+channel|\brgba\b|output\s+a\s+png|透明|去背景|无背景",
    re.IGNORECASE,
)


def prompt_requests_alpha(prompt: str) -> bool:
    """Return True when the prompt explicitly asks for transparent/RGBA PNG output."""
    return bool(_ALPHA_PROMPT_RE.search(prompt or ""))
TRANSPARENT_PROMPT_PREFIX = "This is an RGBA format image with transparency. "
TRANSPARENT_PROMPT_SUFFIX = ". The image has an alpha channel and a transparent background."

_FULL_FRAME_MAX_PIXELS = 4_200_000
_REFINE_TILE_SIZE = 1536
_REFINE_TILE_OVERLAP = 256
_OPAQUE_ALPHA_THRESHOLD = 253.0 / 255.0
# Fallback VAE decode tiles (pixels) when a one-pass decode does not fit.
_DECODE_TILE = 1024
_DECODE_TILE_STRIDE = 768


@dataclass(frozen=True)
class QwenImageModels:
    dit: Path
    text_encoder: Path
    vae: Path
    device: str
    dtype: torch.dtype
    asset_identity: tuple[tuple[str, int, int, int, int], ...] = ()
    acceleration_mode: str = "standard"


def model_config(environment: RuntimeEnvironment, plan: ExecutionPlan) -> QwenImageModels:
    foundation = plan.render.foundation
    bundle = resolve_bundle(environment, foundation.model, foundation.backend_id)
    root = Path(normalize_model_root(environment.model_root))
    files = dict.fromkeys(
        path for component in bundle.components for path in component.paths(environment.model_root)
    )
    return QwenImageModels(
        dit=root / bundle.component("dit").asset,
        text_encoder=root / bundle.component("text_encoder").asset,
        vae=root / bundle.component("vae").asset,
        device=environment.device,
        dtype=model_dtype(plan),
        asset_identity=tuple(
            (str(path), stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino)
            for path in files
            if path.is_file()
            for stat in (path.stat(),)
        ),
        acceleration_mode=foundation.acceleration_mode,
    )


def edit_canvas_dimensions(
    source_width: int,
    source_height: int,
    resolution: int | None = 1024,
) -> tuple[int, int]:
    """Compute 32-aligned edit dimensions matching the Qwen-Image-2.1 reference spec."""
    if source_width <= 0 or source_height <= 0:
        raise ValueError("source image dimensions must be positive")
    budget = 1024 if resolution is None else int(resolution)
    if budget > 0:
        ratio = source_width / source_height
        width = round(math.sqrt(budget * budget * ratio) / 32.0) * 32
        height = round(math.sqrt(budget * budget / ratio) / 32.0) * 32
    else:
        width = round(source_width / 32.0) * 32
        height = round(source_height / 32.0) * 32
    return max(32, min(4096, width)), max(32, min(4096, height))


def prepare_reference_image(
    image: Tensor,
    resolution: int | None = 1024,
) -> tuple[Tensor, Tensor]:
    """Resize one BHWC reference image to 32-aligned size for both VLM and RGBA VAE.

    Returns ``(vlm_rgb, vae_rgba)`` where ``vlm_rgb`` composites any alpha over
    white (matching the Qwen-Image-2.1 conditioning spec) and ``vae_rgba`` preserves
    all 4 channels (padding opaque alpha ``1.0`` for RGB inputs).
    """
    if image.ndim != 4 or image.shape[0] < 1 or image.shape[-1] not in (3, 4):
        raise ValueError("each Qwen Image 2.1 reference must be a BHWC RGB or RGBA tensor")
    single = image[:1].float().clamp(0.0, 1.0)
    src_h, src_w = int(single.shape[1]), int(single.shape[2])
    target_w, target_h = edit_canvas_dimensions(src_w, src_h, resolution)
    if (target_w, target_h) != (src_w, src_h):
        resized = image_ops.resize_bhwc(single, "lanczos", target_w, target_h)
    else:
        resized = single
    if resized.shape[-1] == 4:
        rgb = resized[..., :3]
        alpha = resized[..., 3:4]
        vlm_rgb = (rgb * alpha + (1.0 - alpha)).clamp(0.0, 1.0)
        vae_rgba = resized
    else:
        vlm_rgb = resized
        opaque = torch.ones_like(resized[..., :1])
        vae_rgba = torch.cat([resized, opaque], dim=-1)
    return vlm_rgb, vae_rgba


def validate_settings(cfg: WorkflowConfig) -> None:
    unsupported = {
        "LoRAs": any(strength for _, strength in cfg.loras),
        "Identity Edit": cfg.edit_enabled,
        "Style Reference": cfg.style_reference_enabled,
        "structure control": cfg.structure_control_enabled,
        "visual relay": cfg.visual_relay_mode != "off",
        "Fast performance": cfg.performance_mode != "standard",
        "Explore variation": cfg.variation_mode != "stable",
        "anatomy review": cfg.anatomy_review,
        "seed variance": bool(cfg.seed_variance_strength),
        "prompt adherence": bool(cfg.prompt_adherence_strength) or cfg.prompt_adherence_text_scale != 1,
        "negative-conditioning guidance": bool(cfg.negative_guidance_strength),
        "separate decode VAE": cfg.decode_vae_name is not None,
    }
    for feature, enabled in unsupported.items():
        if enabled:
            raise ValueError(f"Qwen Image 2.1 does not support {feature}")
    if cfg.edit_mode is not None and cfg.edit_mode not in QWEN_IMAGE_DESCRIPTOR.edit_modes:
        raise ValueError(f"Qwen Image 2.1 does not support edit mode {cfg.edit_mode!r}")
    if cfg.edit_mask_image is not None:
        raise ValueError("Qwen Image 2.1 does not use separate mask files; mark regions directly or describe them in the prompt")
    if cfg.sampler_name not in QWEN_IMAGE_DESCRIPTOR.samplers:
        raise ValueError(
            f"Qwen Image 2.1 does not support sampler {cfg.sampler_name!r}; "
            f"choose one of {', '.join(QWEN_IMAGE_DESCRIPTOR.samplers)}"
        )
    if cfg.scheduler not in QWEN_IMAGE_DESCRIPTOR.schedulers:
        raise ValueError(
            f"Qwen Image 2.1 does not support scheduler {cfg.scheduler!r}; "
            f"choose one of {', '.join(QWEN_IMAGE_DESCRIPTOR.schedulers)}"
        )
    if cfg.cfg < 1.0:
        raise ValueError("Qwen Image 2.1 requires CFG >= 1")
    width, height = cfg.resolve_size()
    if width % 32 or height % 32:
        raise ValueError("Qwen Image 2.1 dimensions must be multiples of 32")


def compile_render(cfg: WorkflowConfig) -> CompiledRender:
    from ..planning import DenoisePhase, DenoiseProgram, GuidancePlan

    validate_settings(cfg)
    editing = bool(cfg.edit_source_image)
    extra_refs = tuple(cfg.edit_reference_images)
    roles = (
        ("source", *(f"reference-{i}" for i in range(2, len(extra_refs) + 2)))
        if editing
        else ()
    )
    conditioning = "edit" if editing else "text"
    guidance = GuidancePlan("cfg" if cfg.cfg != 1 else "none", float(cfg.cfg))
    return CompiledRender(
        strategy="single-pass",
        conditioning=conditioning,
        roles=roles,
        denoise=DenoiseProgram(
            "qwen-image-2.1",
            1,
            cfg.sampler_name,
            cfg.scheduler,
            cfg.steps,
            float(cfg.cfg),
            (DenoisePhase(0, cfg.steps),),
            guidance=guidance,
        ),
        static_adapters=(),
    )


def _detect_dit_config(state_dict: dict[str, Tensor]) -> dict[str, Any]:
    head_dim = int(state_dict["transformer_blocks.0.attn.norm_q.weight"].shape[0])
    inner_dim = int(state_dict["img_in.weight"].shape[0])
    in_channels = int(state_dict["img_in.weight"].shape[1])
    out_channels = int(state_dict["proj_out.weight"].shape[0])
    context_in_dim = int(state_dict["txt_in.text_norm.weight"].shape[0])
    block_indices = {
        int(key.split(".")[1])
        for key in state_dict
        if key.startswith("transformer_blocks.") and key.split(".")[1].isdigit()
    }
    num_layers = max(block_indices) + 1 if block_indices else 32
    gate_up = state_dict.get("transformer_blocks.0.img_mlp.gate_up.weight")
    if gate_up is not None:
        mlp_ratio = int(gate_up.shape[0]) // 2 // inner_dim
        fused_mlp = True
    else:
        mlp_ratio = int(state_dict["transformer_blocks.0.img_mlp.proj.weight"].shape[0]) // inner_dim
        fused_mlp = False
    return {
        "in_channels": in_channels,
        "out_channels": out_channels,
        "num_layers": num_layers,
        "attention_head_dim": head_dim,
        "num_attention_heads": inner_dim // head_dim,
        "context_in_dim": context_in_dim,
        "mlp_ratio": mlp_ratio,
        "fused_mlp": fused_mlp,
    }


def _feather_mask(
    tile_h: int,
    tile_w: int,
    top: int,
    left: int,
    full_h: int,
    full_w: int,
    overlap: int,
) -> Tensor:
    wy = torch.ones(tile_h, dtype=torch.float32)
    wx = torch.ones(tile_w, dtype=torch.float32)
    if top > 0 and overlap > 0:
        r = min(overlap, tile_h)
        wy[:r] = torch.linspace(0.0, 1.0, r + 2)[1:-1]
    if top + tile_h < full_h and overlap > 0:
        r = min(overlap, tile_h)
        wy[-r:] = torch.linspace(1.0, 0.0, r + 2)[1:-1]
    if left > 0 and overlap > 0:
        r = min(overlap, tile_w)
        wx[:r] = torch.linspace(0.0, 1.0, r + 2)[1:-1]
    if left + tile_w < full_w and overlap > 0:
        r = min(overlap, tile_w)
        wx[-r:] = torch.linspace(1.0, 0.0, r + 2)[1:-1]
    return (wy[:, None] * wx[None, :]).unsqueeze(-1)


class QwenImageRuntime:
    """Lazy, residency-managed runtime for Qwen-Image-2.1."""

    def __init__(self, models: QwenImageModels):
        self.models = models
        self._dit: QwenImage21Transformer2DModel | None = None
        self._text_encoder: Qwen3VLTextEncoder | None = None
        self._vae = None
        self._model_sampling = sampling.FlowModelSampling(shift=QWEN_IMAGE21_SHIFT)
        self._prompt_cache: OrderedDict[str, tuple[Tensor, list[int]]] = OrderedDict()

    @property
    def dit(self) -> QwenImage21Transformer2DModel:
        if self._dit is None:
            from safetensors.torch import load_file

            with performance.PERFORMANCE.measure(
                "model_load", "qwen_image:dit", model=self.models.dit.name
            ):
                raw = load_file(str(self.models.dit))
                stripped: dict[str, Tensor] = {}
                for key, val in raw.items():
                    for prefix in ("model.diffusion_model.", "diffusion_model."):
                        if key.startswith(prefix):
                            key = key[len(prefix) :]
                            break
                    stripped[key] = val
                del raw
                cfg_dict = _detect_dit_config(stripped)
                with torch.device("meta"):
                    model = QwenImage21Transformer2DModel(**cfg_dict)
                model.load_state_dict(stripped, strict=True, assign=True)
                del stripped
                model = model.to(self.models.device, dtype=self.models.dtype).eval().requires_grad_(False)
                accel.tune_backends()
                converted = model.optimize_for_inference(
                    int8_turbo=(self.models.acceleration_mode == "turbo")
                )
                if converted > 0:
                    logger.info(
                        "Qwen-Image-2.1: quantized %d transformer linears to ConvRot INT8 (turbo)",
                        converted,
                    )
                if torch.device(self.models.device).type == "cuda" and hasattr(model, "transformer_blocks"):
                    for block in model.transformer_blocks:
                        block._compiled_cached = accel.compile_module(
                            block._forward_cached_impl, dynamic=True
                        )
                    accel.compile_repeated_blocks(model.transformer_blocks)
                self._dit = model
        return self._dit

    @property
    def text_encoder(self) -> Qwen3VLTextEncoder:
        if self._text_encoder is None:
            with performance.PERFORMANCE.measure(
                "model_load", "qwen_image:text_encoder", model=self.models.text_encoder.name
            ):
                self._text_encoder = Qwen3VLTextEncoder(
                    str(self.models.text_encoder),
                    device=self.models.device,
                    dtype=self.models.dtype,
                    keep_loaded=True,
                    model_config=QWEN3VL_8B_CONFIG,
                )
        return self._text_encoder

    @property
    def vae(self):
        if self._vae is None:
            from diffusers import AutoencoderKLQwenImage21
            from safetensors.torch import load_file

            with performance.PERFORMANCE.measure(
                "model_load", "qwen_image:vae", model=self.models.vae.name
            ):
                with torch.device("meta"):
                    vae = AutoencoderKLQwenImage21()
                state = load_file(str(self.models.vae))
                vae.load_state_dict(state, strict=True, assign=True)
                del state
                self._vae = vae.to(self.models.device, dtype=self.models.dtype).eval().requires_grad_(False)
        return self._vae

    @torch.no_grad()
    def encode_vae(self, image_rgba_bhwc: Tensor) -> Tensor:
        """Encode BHWC [0, 1] RGBA (or RGB) tensor -> normalized 64-ch latent ``(B, 64, H//16, W//16)``."""
        img = image_rgba_bhwc.to(self.models.device, dtype=self.models.dtype)
        if img.shape[-1] == 3:
            img = torch.cat([img, torch.ones_like(img[..., :1])], dim=-1)
        x = (img * 2.0 - 1.0).movedim(-1, 1).unsqueeze(2)  # (B, 4, 1, H, W)
        latent = self.vae.encode(x).latent_dist.mode().squeeze(2)  # (B, 64, H//16, W//16)
        return process_latent_in(latent)

    def _decode_latent(self, z: Tensor) -> Tensor:
        """Decode in one pass when it fits; otherwise in overlapping tiles,
        which bounds activation memory at any resolution."""
        try:
            return self.vae.decode(z).sample
        except torch.cuda.OutOfMemoryError:
            pass
        # Retried outside the handler so the failed attempt's tensors are freed.
        torch.cuda.empty_cache()
        logger.warning(
            "Qwen Image VAE decode ran out of memory at %dx%d latent; retrying tiled",
            z.shape[-1], z.shape[-2],
        )
        self.vae.enable_tiling(
            tile_sample_min_height=_DECODE_TILE,
            tile_sample_min_width=_DECODE_TILE,
            tile_sample_stride_height=_DECODE_TILE_STRIDE,
            tile_sample_stride_width=_DECODE_TILE_STRIDE,
        )
        try:
            return self.vae.decode(z).sample
        finally:
            self.vae.disable_tiling()

    @torch.no_grad()
    def decode_vae(
        self,
        latent: Tensor,
        *,
        preserve_alpha: bool = False,
        degrid: bool = True,
    ) -> Tensor:
        """Decode normalized 64-ch latent -> BHWC float32 [0, 1] (RGBA if transparent or requested, else RGB)."""
        z = process_latent_out(latent.to(self.models.device, dtype=self.models.dtype)).unsqueeze(2)
        # One item at a time: VAE activations grow with the batch, throughput does not.
        decoded = torch.cat([self._decode_latent(item) for item in z.split(1)]).squeeze(2)  # (B, 4, H, W)
        rgba_bchw = (decoded.float() * 0.5 + 0.5).clamp_(0.0, 1.0)
        rgb = suppress_vae_nyquist_grid(rgba_bchw[:, :3]) if degrid else rgba_bchw[:, :3]
        if preserve_alpha or float(rgba_bchw[:, 3].min().item()) < _OPAQUE_ALPHA_THRESHOLD:
            return torch.cat([rgb, rgba_bchw[:, 3:4]], dim=1).movedim(1, -1).contiguous()
        return rgb.movedim(1, -1).contiguous()

    @torch.no_grad()
    def encode_prompt(self, prompt: str) -> Tensor:
        cond, _ = self.encode_conditioning(prompt)
        return cond

    @torch.no_grad()
    def encode_conditioning(
        self,
        prompt: str,
        vlm_images: Sequence[Tensor] = (),
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> tuple[Tensor, list[int]]:
        if not vlm_images:
            cached = self._prompt_cache.get(prompt)
            if cached is not None:
                self._prompt_cache.move_to_end(prompt)
                return cached[0], list(cached[1])
        cond, slots = self.text_encoder.encode_qwen_image21(
            prompt,
            vlm_images,
            keep_vision=False,
            reference_keys=reference_keys,
        )
        if not vlm_images:
            self._prompt_cache[prompt] = (cond, list(slots))
            if len(self._prompt_cache) > 16:
                self._prompt_cache.popitem(last=False)
        return cond, slots

    @torch.no_grad()
    def sample_latent(
        self,
        positive: Tensor,
        *,
        negative: Tensor | None,
        ref_latents: Sequence[Tensor],
        image_slots: Sequence[int],
        negative_image_slots: Sequence[int],
        width: int,
        height: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        seed: int,
        batch_size: int = 1,
        init_latent: Tensor | None = None,
        denoise: float = 1.0,
    ) -> Tensor:
        batch = init_latent.shape[0] if init_latent is not None else batch_size
        if batch > 1:
            # One image per sampling run, seeded seed + i: each runs the same
            # compiled batch-1 graph as a single render (turbo's batched INT8
            # rounded differently), and batching gained at most ~5% on an H100.
            def item(value: Tensor | None, index: int) -> Tensor | None:
                if value is not None and value.shape[0] == batch:
                    return value[index : index + 1]
                return value

            return torch.cat([
                self.sample_latent(
                    item(positive, index), negative=item(negative, index),
                    ref_latents=ref_latents, image_slots=image_slots,
                    negative_image_slots=negative_image_slots,
                    width=width, height=height, steps=steps, cfg=cfg,
                    sampler_name=sampler_name, scheduler=scheduler,
                    seed=sampling.item_seed(seed, index), batch_size=1,
                    init_latent=item(init_latent, index), denoise=denoise,
                )
                for index in range(batch)
            ])
        accel.tune_backends()
        dit = self.dit
        device = self.models.device
        dtype = self.models.dtype

        sigmas = sampling.calculate_sigmas(self._model_sampling, scheduler, steps, denoise=denoise).to(device)
        lat_h, lat_w = height // 16, width // 16
        if init_latent is not None:
            latent_image = init_latent.to(device=device, dtype=torch.float32)
            noise = sampling.prepare_noise(latent_image, seed).to(device)
            x = self._model_sampling.noise_scaling(sigmas[:1], noise, latent_image)
        else:
            empty = torch.zeros((batch_size, 64, lat_h, lat_w), device=device, dtype=torch.float32)
            noise = sampling.prepare_noise(empty, seed).to(device)
            x = noise * sigmas[0]

        pos_cond = positive.to(device=device, dtype=dtype)
        if pos_cond.shape[0] != batch_size:
            pos_cond = pos_cond.expand(batch_size, -1, -1)
        neg_cond = None
        if negative is not None and cfg != 1.0:
            neg_cond = negative.to(device=device, dtype=dtype)
            if neg_cond.shape[0] != batch_size:
                neg_cond = neg_cond.expand(batch_size, -1, -1)
        refs = tuple(ref.to(device=device, dtype=dtype) for ref in ref_latents)

        with prefix_kv_cache() as kv_cache:
            def denoiser(x_in: Tensor, sigma: Tensor) -> Tensor:
                sigma_1d = sigma.reshape(-1)
                if sigma_1d.shape[0] == 1 and x_in.shape[0] > 1:
                    sigma_1d = sigma_1d.expand(x_in.shape[0])
                x_cast = x_in.to(dtype)
                pred_pos = dit(
                    x_cast,
                    sigma_1d,
                    pos_cond,
                    ref_latents=refs,
                    image_slots=image_slots,
                    prefix_cache=kv_cache,
                    cache_key="pos",
                ).float()
                if neg_cond is not None and cfg != 1.0:
                    pred_neg = dit(
                        x_cast,
                        sigma_1d,
                        neg_cond,
                        ref_latents=refs,
                        image_slots=negative_image_slots,
                        prefix_cache=kv_cache,
                        cache_key="neg",
                    ).float()
                    pred = pred_neg + float(cfg) * (pred_pos - pred_neg)
                else:
                    pred = pred_pos
                return self._model_sampling.calculate_denoised(sigma_1d, pred, x_in.float())

            sampler_fn = sampling.SAMPLERS[sampler_name]
            return sampler_fn(
                denoiser,
                x.float(),
                sigmas,
                seed=seed,
                model_sampling=self._model_sampling,
            )

    @torch.no_grad()
    def refine_image(
        self,
        image: Tensor,
        prompt: str | Tensor,
        *,
        steps: int,
        denoise: float,
        seed: int,
        sampler_name: str = "euler",
        scheduler: str = "simple",
        degrid: bool = True,
    ) -> Tensor:
        _, full_h, full_w, channels = image.shape
        if denoise <= 0.0:
            # An empty sigma schedule would sample a zero-batch latent.
            return image
        positive = (
            prompt
            if isinstance(prompt, Tensor)
            else self.encode_conditioning(prompt)[0]
        )
        if image.shape[0] > 1:
            # The sampler and the tiled accumulator work on one image; refine
            # each batch item with its own seed, as Z-Image does.
            return torch.cat(
                [
                    self.refine_image(
                        image[idx : idx + 1],
                        positive,
                        steps=steps,
                        denoise=denoise,
                        seed=(seed + idx) % (1 << 63),
                        sampler_name=sampler_name,
                        scheduler=scheduler,
                        degrid=degrid,
                    )
                    for idx in range(image.shape[0])
                ],
                dim=0,
            )

        if full_h * full_w <= _FULL_FRAME_MAX_PIXELS:
            init_latent = self.encode_vae(image)
            samples = self.sample_latent(
                positive,
                negative=None,
                ref_latents=(),
                image_slots=(),
                negative_image_slots=(),
                width=full_w,
                height=full_h,
                steps=steps,
                cfg=1.0,
                sampler_name=sampler_name,
                scheduler=scheduler,
                seed=seed,
                init_latent=init_latent,
                denoise=denoise,
            )
            # decode_vae adds alpha whenever the decode is not fully opaque;
            # a refine returns exactly the channels it was given.
            return self.decode_vae(
                samples, preserve_alpha=(channels == 4), degrid=degrid
            )[..., : 4 if channels == 4 else 3].cpu()

        tile_h = min(full_h, (_REFINE_TILE_SIZE // 32) * 32)
        tile_w = min(full_w, (_REFINE_TILE_SIZE // 32) * 32)
        step_y = max(32, tile_h - _REFINE_TILE_OVERLAP)
        step_x = max(32, tile_w - _REFINE_TILE_OVERLAP)

        def positions(full: int, size: int, step: int) -> list[int]:
            if full <= size:
                return [0]
            coords = list(range(0, full - size, step))
            if not coords or coords[-1] != full - size:
                coords.append(full - size)
            return coords

        ys = positions(full_h, tile_h, step_y)
        xs = positions(full_w, tile_w, step_x)
        accum_device = self.models.device
        out_ch = 4 if channels == 4 else 3
        accum = torch.zeros((full_h, full_w, out_ch), dtype=torch.float32, device=accum_device)
        weights = torch.zeros((full_h, full_w, 1), dtype=torch.float32, device=accum_device)
        tile_index = 0
        for top in ys:
            for left in xs:
                crop = image[:, top : top + tile_h, left : left + tile_w, :]
                init_latent = self.encode_vae(crop)
                samples = self.sample_latent(
                    positive,
                    negative=None,
                    ref_latents=(),
                    image_slots=(),
                    negative_image_slots=(),
                    width=tile_w,
                    height=tile_h,
                    steps=steps,
                    cfg=1.0,
                    sampler_name=sampler_name,
                    scheduler=scheduler,
                    seed=(seed + tile_index) % (1 << 63),
                    init_latent=init_latent,
                    denoise=denoise,
                )
                decoded = self.decode_vae(
                    samples, preserve_alpha=(out_ch == 4), degrid=degrid
                )[0][..., :out_ch].to(accum_device)
                mask = _feather_mask(
                    tile_h, tile_w, top, left, full_h, full_w, _REFINE_TILE_OVERLAP
                ).to(accum_device)
                accum[top : top + tile_h, left : left + tile_w, :] += decoded * mask
                weights[top : top + tile_h, left : left + tile_w, :] += mask
                tile_index += 1
        blended = (accum / weights.clamp_min(1e-6)).clamp(0.0, 1.0)
        return blended.unsqueeze(0).cpu()

    def component_bytes(self, role: str) -> int:
        return tensor_bytes(getattr(self, f"_{role}"))

    def release(self) -> None:
        self._dit = self._text_encoder = self._vae = None
        self._prompt_cache.clear()

    def release_component(self, role: str) -> None:
        if role not in {"dit", "text_encoder", "vae"}:
            raise ValueError(f"unknown Qwen-Image-2.1 component: {role}")
        setattr(self, f"_{role}", None)
        if role == "text_encoder":
            self._prompt_cache.clear()


@dataclass
class QwenImageRenderSession:
    runtime: QwenImageRuntime
    conditioning: Tensor
    negative_conditioning: Tensor | None
    image_slots: tuple[int, ...]
    negative_image_slots: tuple[int, ...]
    ref_latents: tuple[Tensor, ...]
    rendered_prompt: str
    width: int
    height: int
    steps: int
    cfg: float
    sampler_name: str
    scheduler: str
    batch_size: int = 1
    preserve_alpha: bool = False
    vae_degrid: bool = True

    def sample_latent(self, seed: int) -> Tensor:
        return self.runtime.sample_latent(
            self.conditioning,
            negative=self.negative_conditioning,
            ref_latents=self.ref_latents,
            image_slots=self.image_slots,
            negative_image_slots=self.negative_image_slots,
            width=self.width,
            height=self.height,
            steps=self.steps,
            cfg=self.cfg,
            sampler_name=self.sampler_name,
            scheduler=self.scheduler,
            seed=seed,
            batch_size=self.batch_size,
        )

    def decode(self, samples: Tensor) -> Tensor:
        return self.runtime.decode_vae(
            samples,
            preserve_alpha=self.preserve_alpha,
            degrid=self.vae_degrid,
        )

    def sample(self, seed: int) -> Tensor:
        return self.decode(self.sample_latent(seed))


class QwenImageBackend:
    descriptor = QWEN_IMAGE_DESCRIPTOR

    def __init__(self, residency=RESIDENCY):
        self._lock = threading.RLock()
        self._runtimes: dict[QwenImageModels, QwenImageRuntime] = {}
        self.residency = residency

    def _register_runtime(self, runtime: QwenImageRuntime) -> QwenImageRuntime:
        dtype_name = str(runtime.models.dtype).removeprefix("torch.")
        for role, label in (
            ("dit", runtime.models.dit.name),
            ("text_encoder", runtime.models.text_encoder.name),
            ("vae", runtime.models.vae.name),
        ):
            def release_role(rt=runtime, name=role):
                with self._lock:
                    rt.release_component(name)
                    self.residency.forget_owner(BACKEND_ID, (name,))

            self.residency.register(
                ComponentKey(BACKEND_ID, role, label, dtype_name),
                release_role,
                lambda rt=runtime, name=role: rt.component_bytes(name),
            )
        return runtime

    @staticmethod
    def capabilities() -> dict[str, Any]:
        from ..planning import QWEN_IMAGE_CAPABILITIES

        return dict(QWEN_IMAGE_CAPABILITIES)

    @staticmethod
    def compile_render(cfg: Any) -> CompiledRender:
        return compile_render(cfg)

    def validate_assets(self, model_root: str, bundle) -> None:
        missing = bundle.missing(model_root)
        if missing:
            detail = ", ".join(f"{c.role} ({c.asset})" for c in missing)
            raise FileNotFoundError(
                f"Qwen Image 2.1 bundle {bundle.bundle_id!r} is incomplete: missing {detail}"
            )

    def validate_lora(
        self,
        name: str,
        model_root: str,
        *,
        model_path: str | Path | None = None,
    ) -> Path:
        del name, model_root, model_path
        raise ValueError(f"{self.descriptor.display_name} does not support LoRAs")

    def installed_models(self, model_root: str) -> list[str]:
        return loaders.installed_bundle_models(self, model_root)

    @staticmethod
    def edit_canvas_dimensions(
        width: int, height: int, resolution: int | None,
    ) -> tuple[int, int]:
        return edit_canvas_dimensions(width, height, resolution)

    def memory_reservation(
        self,
        environment: RuntimeEnvironment,
        cfg: Any,
        plan: ExecutionPlan,
    ) -> MemoryReservation | None:
        models = model_config(environment, plan)
        width, height = cfg.resolve_size()
        # Measured peaks: 34.6 GiB at 1024x1024 and 54.3 GiB at 2048x2048 (the
        # 64-channel VAE decode dominates); each further batch image ~0.1 GiB.
        activations = max(4 * GIB, batch_activation_bytes(
            width, height, cfg.batch_size,
            base=GIB, first_per_pixel=5120, extra_per_pixel=128,
        ))
        res = weights_reservation(
            BACKEND_ID,
            environment,
            (
                ("dit", models.dit),
                ("text_encoder", models.text_encoder),
                ("vae", models.vae),
            ),
            element_bytes=2,
            activation_bytes=activations,
            signature=(
                models.dit.name,
                models.text_encoder.name,
                models.vae.name,
                str(models.dtype),
                models.acceleration_mode,
                width,
                height,
                cfg.batch_size,
            ),
        )
        if res is not None and models.acceleration_mode == "turbo" and models.dit.is_file():
            from dataclasses import replace
            # ConvRot INT8 halves the 14.2 GB BF16 DiT linear weights on GPU.
            saved = int(models.dit.stat().st_size * 0.48)
            res = replace(res, weights_bytes=max(GIB, res.weights_bytes - saved))
        return res

    def runtime(self, cfg: Any, plan: ExecutionPlan | None = None) -> QwenImageRuntime:
        from ..planning import resolve_execution_plan

        environment = RuntimeEnvironment.from_config(cfg)
        resolved = plan or resolve_execution_plan(cfg)
        models = model_config(environment, resolved)
        with self._lock:
            runtime = self._runtimes.get(models)
            if runtime is None:
                for previous in self._runtimes.values():
                    previous.release()
                self._runtimes.clear()
                self.residency.forget_owner(BACKEND_ID)
                gc.collect()
                runtime = QwenImageRuntime(models)
                self._runtimes[models] = runtime
            return self._register_runtime(runtime)

    def conditioning_runtime(self, cfg: Any) -> QwenImageRuntime:
        return self.runtime(cfg)

    def isolated_runtime(self, cfg: Any, plan: ExecutionPlan) -> QwenImageRuntime:
        models = model_config(RuntimeEnvironment.from_config(cfg), plan)
        return QwenImageRuntime(models)

    def prepare_render(
        self,
        runtime: QwenImageRuntime,
        request: RenderRequest,
        *,
        stage: StageTimer,
        say,
    ) -> QwenImageRenderSession:
        inputs = request.inputs
        denoise = request.plan.render.denoise
        edit_mode = inputs.edit_mode
        raw_refs = list(request.references)
        prompt = request.prompt
        if edit_mode == "remove_background" and not prompt.strip():
            prompt = REMOVE_BACKGROUND_PROMPT

        vlm_images: list[Tensor] = []
        ref_latents: list[Tensor] = []
        width, height = request.width, request.height
        if raw_refs:
            say(f"[1/8] preparing {len(raw_refs)} reference image{'s' if len(raw_refs) != 1 else ''} (Qwen Image 2.1)")
            with stage("edit_source_encode"):
                resolution = getattr(inputs, "edit_resolution", None)
                for index, ref in enumerate(raw_refs):
                    vlm_rgb, vae_rgba = prepare_reference_image(ref, resolution=resolution)
                    if index == 0 and getattr(inputs, "edit_use_source_size", False):
                        height, width = int(vae_rgba.shape[1]), int(vae_rgba.shape[2])
                    vlm_images.append(vlm_rgb)
                    ref_latents.append(runtime.encode_vae(vae_rgba))

        say("[1/8] encoding prompt (Qwen Image 2.1)")
        with stage("text_encode"):
            pos, pos_slots = runtime.encode_conditioning(
                prompt,
                vlm_images,
                reference_keys=request.reference_keys if vlm_images else None,
            )
            neg: Tensor | None = None
            neg_slots: list[int] = []
            if denoise.cfg != 1.0:
                neg, neg_slots = runtime.encode_conditioning(
                    inputs.negative_prompt or "",
                    vlm_images,
                    reference_keys=request.reference_keys if vlm_images else None,
                )

        preserve_alpha = bool(
            edit_mode == "remove_background"
            or prompt_requests_alpha(prompt)
        )
        return QwenImageRenderSession(
            runtime=runtime,
            conditioning=pos,
            negative_conditioning=neg,
            image_slots=tuple(pos_slots),
            negative_image_slots=tuple(neg_slots),
            ref_latents=tuple(ref_latents),
            rendered_prompt=prompt,
            width=width,
            height=height,
            steps=denoise.steps,
            cfg=float(denoise.cfg),
            sampler_name=denoise.sampler,
            scheduler=denoise.scheduler,
            batch_size=request.plan.intent.batch_size,
            preserve_alpha=preserve_alpha,
            vae_degrid=inputs.vae_degrid,
        )

    def redraw(self, runtime: QwenImageRuntime, request: RedrawRequest) -> Tensor:
        image = request.image
        params = request.params
        _, src_h, src_w, _ = image.shape
        target_w = max(32, int(round((src_w * float(params.upscale_by)) / 32.0)) * 32)
        target_h = max(32, int(round((src_h * float(params.upscale_by)) / 32.0)) * 32)
        prepared = image
        if target_w != src_w or target_h != src_h:
            if request.upscale_model is not None and prepared.shape[-1] == 3:
                prepared = upscale.upscale_with_model(
                    request.upscale_model,
                    prepared,
                    device=runtime.models.device,
                    output_size=(target_w, target_h),
                    **({} if request.upscale_degrid else {"degrid": False}),
                )
            else:
                prepared = image_ops.resize_bhwc(prepared, "lanczos", target_w, target_h)
        conditioning: str | Tensor = (
            request.prompt
            if request.prompt
            else request.conditioning
            if isinstance(request.conditioning, Tensor)
            else str(request.conditioning or "")
        )
        return runtime.refine_image(
            prepared,
            conditioning,
            steps=params.steps,
            denoise=params.denoise,
            seed=params.seed,
            sampler_name=params.sampler_name if params.sampler_name in QWEN_IMAGE_DESCRIPTOR.samplers else "euler",
            scheduler=params.scheduler if params.scheduler in QWEN_IMAGE_DESCRIPTOR.schedulers else "simple",
            degrid=request.vae_degrid,
        )

    def release(self) -> None:
        with self._lock:
            for runtime in self._runtimes.values():
                runtime.release()
            self._runtimes.clear()
            self.residency.forget_owner(BACKEND_ID)
        gc.collect()
