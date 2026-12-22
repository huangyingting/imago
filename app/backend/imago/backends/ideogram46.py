"""Ideogram 4.6 dev backend (text-to-image, multi-reference editing, and refine).

Uses the ``ideogram-ai/Ideogram-4.6-dev-Comfy`` 34-layer DiT with Imago's shared
Qwen3-VL-8B text encoder (13 tapped decoder layers -> 53,248-dim conditioning)
and shared 32-channel Flux2 VAE (normalized with Ideogram 4.6's 128-dim
per-channel shift/scale constants).
"""

from __future__ import annotations

import gc
import logging
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .. import image_ops, loaders, sampling, upscale
from ..bundles import resolve_bundle, resolve_ideogram46_magic_prompt_lora
from ..loaders import normalize_model_root
from ..memory_admission import GIB, batch_activation_bytes, weights_reservation
from ..model_layout import DEFAULT_IDEOGRAM46_MAGIC_PROMPT_LORA
from ..models.ideogram46 import (
    DEFAULT_ALPHA,
    DEFAULT_MU,
    DEFAULT_STD,
    MAX_REFERENCE_TOKENS,
    build_sequence_positions,
    compute_schedule_steps,
    diff_snapback,
    load_ideogram46_transformer,
    normalize_and_pack_reference_latent,
    patch_and_normalize_latent,
    resolve_dit_files,
    unpatch_and_denormalize_latent,
)
from ..models.ideogram46_magic_prompt import (
    expand_magic_prompt as _expand_magic_prompt,
    is_magic_prompt_caption,
)
from ..models.vae import (
    decode_tiled,
    decode_within_memory,
    diffusers_tiling_suspended,
    suppress_vae_nyquist_grid,
)
from ..planning import (
    DenoisePhase,
    DenoiseProgram,
    ExecutionPlan,
    GuidancePlan,
)
from ..residency import RESIDENCY, ComponentKey, MemoryReservation, tensor_bytes
from .base import RedrawRequest, RenderRequest, StageTimer
from .configuration import RuntimeEnvironment, model_dtype
from .descriptors import IDEOGRAM46_DESCRIPTOR
from .moss_image import load_flux2_vae
from .render_planning import CompiledRender

logger = logging.getLogger(__name__)

BACKEND_ID = "ideogram46"
_MAX_PIXELS = 4096 * 4096
_MIN_SIDE = 256
_MAX_SIDE = 8192
_MAX_ASPECT = 6.0
# Flux2 32-channel VAE decode peak activation budget per output pixel.
_DECODE_BYTES_PER_PIXEL = 4352
_REFINE_TILED_THRESHOLD = 4_200_000


def _snap_dimension(value: float, multiple: int) -> int:
    snapped = int(round(value / multiple)) * multiple
    return max(_MIN_SIDE, min(_MAX_SIDE, snapped))


def _fit_dimensions(
    width: int,
    height: int,
    *,
    multiple: int,
    max_pixels: int = _MAX_PIXELS,
) -> tuple[int, int]:
    """Scale ``(width, height)`` to fit ``max_pixels`` and snap to ``multiple``."""
    w = float(max(1, width))
    h = float(max(1, height))
    if w * h > max_pixels:
        scale = math.sqrt(max_pixels / (w * h))
        w *= scale
        h *= scale
    if max(w, h) > _MAX_SIDE:
        scale = _MAX_SIDE / max(w, h)
        w *= scale
        h *= scale
    out_w = _snap_dimension(w, multiple)
    out_h = _snap_dimension(h, multiple)
    while out_w * out_h > max_pixels and max(out_w, out_h) > _MIN_SIDE:
        if out_w >= out_h:
            out_w = max(_MIN_SIDE, out_w - multiple)
        else:
            out_h = max(_MIN_SIDE, out_h - multiple)
    return out_w, out_h


def edit_canvas_dimensions(
    width: int,
    height: int,
    resolution: int | None = None,
) -> tuple[int, int]:
    """Return a 16-aligned output canvas matching source aspect (optional long-side cap)."""
    if width <= 0 or height <= 0:
        raise ValueError("source dimensions must be positive")
    if resolution is not None and resolution > 0:
        scale = float(resolution) / float(max(width, height))
        return _fit_dimensions(
            int(round(width * scale)),
            int(round(height * scale)),
            multiple=16,
        )
    return _fit_dimensions(width, height, multiple=16)


def prepare_reference_image(
    image_bhwc: Tensor,
    *,
    resolution: int | None = None,
) -> Tensor:
    """Prepare one BHWC ``[0, 1]`` RGB reference image at 32-aligned dimensions."""
    img = image_bhwc[:1, :, :, :3]
    _, src_h, src_w, _ = img.shape
    if resolution is not None and resolution > 0 and max(src_w, src_h) > resolution:
        scale = float(resolution) / float(max(src_w, src_h))
        target_w, target_h = _fit_dimensions(
            int(round(src_w * scale)),
            int(round(src_h * scale)),
            multiple=32,
        )
    else:
        target_w, target_h = _fit_dimensions(src_w, src_h, multiple=32)
    if target_w != src_w or target_h != src_h:
        img = image_ops.resize_bhwc(img, "lanczos", target_w, target_h)
    return img


def validate_settings(cfg: Any) -> None:
    """Validate an Ideogram 4.6 WorkflowConfig before planning or queueing."""
    unsupported = {
        "LoRAs": any(strength for _, strength in getattr(cfg, "loras", ())),
        "Identity Edit": bool(getattr(cfg, "edit_enabled", False)),
        "Style Reference": bool(getattr(cfg, "style_reference_enabled", False)),
        "structure control": bool(getattr(cfg, "structure_control_enabled", False)),
        "visual relay": getattr(cfg, "visual_relay_mode", "off") != "off",
        "Fast performance": getattr(cfg, "performance_mode", "standard") != "standard",
        "Explore variation": getattr(cfg, "variation_mode", "stable") != "stable",
        "anatomy review": bool(getattr(cfg, "anatomy_review", False)),
        "seed variance": bool(getattr(cfg, "seed_variance_strength", 0)),
        "prompt adherence": (
            bool(getattr(cfg, "prompt_adherence_strength", 0))
            or float(getattr(cfg, "prompt_adherence_text_scale", 1.0)) != 1.0
        ),
        "negative-conditioning guidance": bool(getattr(cfg, "negative_guidance_strength", 0)),
        "separate decode VAE": getattr(cfg, "decode_vae_name", None) is not None,
    }
    for feature, enabled in unsupported.items():
        if enabled:
            raise ValueError(f"Ideogram 4.6 does not support {feature}")

    edit_mode = getattr(cfg, "edit_mode", None)
    if edit_mode is not None and edit_mode not in IDEOGRAM46_DESCRIPTOR.edit_modes:
        raise ValueError(
            "Ideogram 4.6 supports instruction editing only; "
            f"unsupported edit mode {edit_mode!r}"
        )
    if getattr(cfg, "edit_mask_image", None) is not None:
        raise ValueError("Ideogram 4.6 does not support masked inpainting")
    edit_source = getattr(cfg, "edit_source_image", None)
    if edit_source and float(getattr(cfg, "edit_strength", 1.0)) != 1.0:
        raise ValueError(
            "Ideogram 4.6 instruction editing requires edit.strength=1"
        )
    extra_refs = tuple(getattr(cfg, "edit_reference_images", ()) or ())
    total_refs = (1 if edit_source else 0) + len(extra_refs)
    if total_refs > IDEOGRAM46_DESCRIPTOR.max_references["edit"]:
        raise ValueError(
            f"Ideogram 4.6 accepts at most {IDEOGRAM46_DESCRIPTOR.max_references['edit']} "
            f"reference images (got {total_refs})"
        )

    if float(getattr(cfg, "cfg", 1.0)) != 1.0:
        raise ValueError("Ideogram 4.6 is CFG-free and requires cfg=1")
    sampler = getattr(cfg, "sampler_name", "euler")
    if sampler not in IDEOGRAM46_DESCRIPTOR.samplers:
        allowed = ", ".join(IDEOGRAM46_DESCRIPTOR.samplers)
        raise ValueError(
            f"Ideogram 4.6 supports samplers ({allowed}) (got {sampler!r})"
        )
    scheduler = getattr(cfg, "scheduler", "logit_normal")
    if scheduler not in IDEOGRAM46_DESCRIPTOR.schedulers:
        raise ValueError(
            f"Ideogram 4.6 requires scheduler 'logit_normal' (got {scheduler!r})"
        )
    steps = int(getattr(cfg, "steps", 12))
    if steps < 1 or steps > 100:
        raise ValueError(f"Ideogram 4.6 steps must be between 1 and 100 (got {steps})")

    width, height = cfg.resolve_size()
    if width % 16 != 0 or height % 16 != 0:
        raise ValueError(
            f"Ideogram 4.6 dimensions must be multiples of 16 (got {width}x{height})"
        )
    if width < _MIN_SIDE or height < _MIN_SIDE:
        raise ValueError(
            f"Ideogram 4.6 dimensions must be at least {_MIN_SIDE}px (got {width}x{height})"
        )
    if width > _MAX_SIDE or height > _MAX_SIDE:
        raise ValueError(
            f"Ideogram 4.6 dimensions must be at most {_MAX_SIDE}px (got {width}x{height})"
        )
    if width * height > _MAX_PIXELS:
        raise ValueError(
            f"Ideogram 4.6 pixel area must be at most {_MAX_PIXELS} (got {width}x{height})"
        )
    if max(width, height) / float(min(width, height)) > _MAX_ASPECT:
        raise ValueError(
            f"Ideogram 4.6 aspect ratio must be at most 6:1 (got {width}x{height})"
        )


def compile_render(cfg: Any) -> CompiledRender:
    """Compile an Ideogram 4.6 render plan from a validated WorkflowConfig."""
    validate_settings(cfg)
    editing = bool(getattr(cfg, "edit_source_image", None))
    extra_refs = tuple(getattr(cfg, "edit_reference_images", ()) or ())
    roles = (
        ("source", *(f"reference-{i}" for i in range(2, len(extra_refs) + 2)))
        if editing
        else ()
    )
    conditioning = "edit" if editing else "text"
    steps = int(cfg.steps)
    return CompiledRender(
        strategy="single-pass",
        conditioning=conditioning,
        roles=roles,
        denoise=DenoiseProgram(
            "ideogram-4.6",
            1,
            cfg.sampler_name,
            cfg.scheduler,
            steps,
            1.0,
            (DenoisePhase(0, steps),),
            guidance=GuidancePlan("none", 1.0),
        ),
        static_adapters=(),
    )


@dataclass(frozen=True)
class Ideogram46Models:
    dit: Path
    text_encoder: Path
    vae: Path
    magic_prompt_lora: Path | None = None
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    asset_identity: tuple[tuple[str, int, int, int, int], ...] = ()
    acceleration_mode: str = "standard"
    fp8_backend: str = "auto"
    int8_backend: str = "auto"


def model_config(
    environment: RuntimeEnvironment,
    plan: ExecutionPlan,
) -> Ideogram46Models:
    foundation = plan.render.foundation
    bundle = resolve_bundle(environment, foundation.model, foundation.backend_id)
    root = Path(normalize_model_root(environment.model_root))
    lora_path = resolve_ideogram46_magic_prompt_lora(environment.model_root)
    files = dict.fromkeys(
        path for component in bundle.components for path in component.paths(environment.model_root)
    )
    if lora_path is not None:
        files[lora_path] = None
    return Ideogram46Models(
        dit=root / bundle.component("dit").asset,
        text_encoder=root / bundle.component("text_encoder").asset,
        vae=root / bundle.component("vae").asset,
        magic_prompt_lora=lora_path,
        device=environment.device,
        dtype=model_dtype(plan),
        asset_identity=tuple(
            (str(path), stat.st_size, stat.st_mtime_ns, stat.st_dev, stat.st_ino)
            for path in files
            if path.is_file()
            for stat in (path.stat(),)
        ),
        acceleration_mode=foundation.acceleration_mode,
        fp8_backend=foundation.fp8_backend,
        int8_backend=foundation.int8_backend,
    )


class Ideogram46Runtime:
    """Lazy-loaded Ideogram 4.6 DiT, Qwen3-VL-8B text encoder, and Flux2 VAE."""

    def __init__(self, models: Ideogram46Models) -> None:
        self.models = models
        self._dit: Any = None
        self._text_encoder: Any = None
        self._vae: Any = None
        self._prompt_cache: OrderedDict[tuple[str, bool], Tensor] = OrderedDict()
        self._magic_prompt_cache: OrderedDict[tuple[Any, ...], str] = OrderedDict()

    def _ensure_dit(self) -> Any:
        if self._dit is None:
            int8_turbo = self.models.acceleration_mode == "turbo"
            self._dit = load_ideogram46_transformer(
                self.models.dit,
                device=self.models.device,
                dtype=self.models.dtype,
                int8_turbo=int8_turbo,
                int8_backend=self.models.int8_backend,
                fp8_backend=self.models.fp8_backend,
            )
        return self._dit

    def _ensure_text_encoder(self) -> Any:
        if self._text_encoder is None:
            from ..models.text_encoder import QWEN3VL_8B_CONFIG, Qwen3VLTextEncoder

            self._text_encoder = Qwen3VLTextEncoder(
                str(self.models.text_encoder),
                device=self.models.device,
                dtype=self.models.dtype,
                keep_loaded=True,
                fp8_backend=self.models.fp8_backend,
                int8_backend=self.models.int8_backend,
                model_config=QWEN3VL_8B_CONFIG,
            )
        return self._text_encoder

    def _ensure_vae(self) -> Any:
        if self._vae is None:
            self._vae = load_flux2_vae(self.models.vae, self.models.device)
        return self._vae

    @torch.inference_mode()
    def expand_magic_prompt(
        self,
        prompt: str,
        *,
        width: int | None = None,
        height: int | None = None,
        references: tuple[Tensor, ...] = (),
        reference_keys: tuple[str, ...] = (),
        seed: int = 0,
    ) -> str:
        """Expand ``prompt`` via the Ideogram 4.6 Magic Prompt LoRA (reversible hooks)."""
        if not prompt or not prompt.strip():
            return prompt
        if is_magic_prompt_caption(prompt):
            return prompt.strip()
        lora_path = self.models.magic_prompt_lora
        if lora_path is None or not lora_path.is_file():
            raise FileNotFoundError(
                "Ideogram 4.6 Magic Prompt requires the Magic Prompt LoRA at "
                f"loras/{DEFAULT_IDEOGRAM46_MAGIC_PROMPT_LORA}"
            )
        if references:
            ref_sig: tuple[Any, ...] = (
                reference_keys
                if len(reference_keys) == len(references)
                else tuple(
                    (tuple(ref.shape), round(float(ref.float().mean().item()), 6))
                    for ref in references
                )
            )
        else:
            ref_sig = ()
        cache_key = (prompt, None if references else width, None if references else height, ref_sig, int(seed))
        cached = self._magic_prompt_cache.get(cache_key)
        if cached is not None:
            self._magic_prompt_cache.move_to_end(cache_key)
            return cached
        encoder = self._ensure_text_encoder()
        expanded = _expand_magic_prompt(
            encoder,
            lora_path,
            prompt,
            width=width,
            height=height,
            references=references,
            seed=seed,
        )
        self._magic_prompt_cache[cache_key] = expanded
        if len(self._magic_prompt_cache) > 16:
            self._magic_prompt_cache.popitem(last=False)
        return expanded

    @torch.inference_mode()
    def encode_prompt(self, prompt: str) -> Tensor:
        """Encode a literal text prompt for T2I (ModelRuntime protocol)."""
        return self.encode_conditioning(prompt, has_references=False)

    @torch.inference_mode()
    def encode_conditioning(self, prompt: str, *, has_references: bool = False) -> Tensor:
        add_gen = not has_references
        cache_key = (prompt, add_gen)
        cached = self._prompt_cache.get(cache_key)
        if cached is not None:
            self._prompt_cache.move_to_end(cache_key)
            return cached.to(device=self.models.device)
        encoder = self._ensure_text_encoder()
        features = encoder.encode_ideogram46(
            prompt, add_generation_prompt=add_gen,
        )
        self._prompt_cache[cache_key] = features.detach().cpu()
        if len(self._prompt_cache) > 16:
            self._prompt_cache.popitem(last=False)
        return features

    @torch.inference_mode()
    def _encode_vae_raw(self, image_bhwc: Tensor) -> Tensor:
        vae = self._ensure_vae()
        vae_dtype = next(vae.parameters()).dtype
        # BHWC [0, 1] -> BCHW [-1, 1]; keep diffusers' own VAE tiling active for encoding.
        x = (image_bhwc[:, :, :, :3].permute(0, 3, 1, 2).float() * 2.0 - 1.0)
        x = x.to(device=self.models.device, dtype=vae_dtype)
        encoded = vae.encode(x)
        return encoded.latent_dist.mode().float()

    @torch.inference_mode()
    def encode_reference_image(
        self,
        image_bhwc: Tensor,
        *,
        resolution: int | None = None,
    ) -> tuple[Tensor, tuple[int, int]]:
        prepared = prepare_reference_image(image_bhwc, resolution=resolution)
        z_mean = self._encode_vae_raw(prepared)
        return normalize_and_pack_reference_latent(z_mean)

    @torch.inference_mode()
    def encode_output_latent(self, image_bhwc: Tensor) -> Tensor:
        z_mean = self._encode_vae_raw(image_bhwc)
        return patch_and_normalize_latent(z_mean)

    @torch.inference_mode()
    def decode_vae(
        self,
        z_tokens: Tensor,
        *,
        grid_h: int,
        grid_w: int,
        degrid: bool = True,
    ) -> Tensor:
        vae = self._ensure_vae()
        vae_dtype = next(vae.parameters()).dtype
        z_lat = unpatch_and_denormalize_latent(z_tokens, grid_h, grid_w).to(
            device=self.models.device, dtype=vae_dtype,
        )

        def _decode(latent: Tensor) -> Tensor:
            if latent.is_cuda:
                latent = latent.contiguous(memory_format=torch.channels_last)
            return vae.decode(latent, return_dict=False)[0]

        images: list[Tensor] = []
        with diffusers_tiling_suspended(vae):
            for item in z_lat.split(1):
                decoded = decode_within_memory(
                    item,
                    untiled=_decode,
                    tiled=lambda latent: decode_tiled(_decode, latent, scale=8),
                    bytes_needed=item.shape[-2] * item.shape[-1] * 8 * 8 * _DECODE_BYTES_PER_PIXEL,
                    device=self.models.device,
                    label="Ideogram 4.6",
                )
                rgb_bchw = (decoded.float().clamp(-1.0, 1.0) + 1.0) * 0.5
                if degrid:
                    rgb_bchw = suppress_vae_nyquist_grid(rgb_bchw)
                images.append(rgb_bchw.movedim(1, -1).cpu())
        return torch.cat(images, dim=0)

    @torch.inference_mode()
    def sample_latent(
        self,
        llm_features: Tensor,
        *,
        width: int,
        height: int,
        steps: int,
        seed: int,
        batch_size: int = 1,
        sampler_name: str = "euler",
        ref_tokens: Tensor | None = None,
        ref_grids: tuple[tuple[int, int], ...] = (),
        init_latent: Tensor | None = None,
        denoise: float = 1.0,
        mu: float = DEFAULT_MU,
        std: float = DEFAULT_STD,
        alpha: float = DEFAULT_ALPHA,
    ) -> Tensor:
        dit = self._ensure_dit()
        device = torch.device(self.models.device)
        grid_h, grid_w = height // 16, width // 16
        n_img = grid_h * grid_w
        num_text = int(llm_features.shape[1])

        ref_batch: Tensor | None = None
        if ref_tokens is not None and ref_tokens.shape[0] > 0:
            if ref_tokens.shape[0] > MAX_REFERENCE_TOKENS:
                raise ValueError(
                    f"Ideogram 4.6 reference tokens ({ref_tokens.shape[0]}) exceed "
                    f"maximum ({MAX_REFERENCE_TOKENS})"
                )
            ref_batch = ref_tokens.unsqueeze(0).to(device=device, dtype=self.models.dtype)

        llm_embeds, ref_embeds = dit.project_conditioning(
            llm_features.to(device=device, dtype=self.models.dtype),
            ref_batch,
        )
        pos_ids = build_sequence_positions(
            num_text, list(ref_grids), grid_h, grid_w, device=device,
        )
        cos, sin = dit.rotary_emb(pos_ids)
        pairs, t_start = compute_schedule_steps(
            height, width, steps, mu=mu, std=std, alpha=alpha, denoise=denoise,
        )
        if sampler_name != "euler":
            t_values = [pairs[0][0], *(t_next for _, t_next in pairs)]
            sigmas = torch.tensor(
                [0.0 if t >= 1.0 else max(0.0, min(1.0, 1.0 - t)) for t in t_values],
                device=device,
                dtype=torch.float32,
            )
            model_sampling = sampling.FlowModelSampling(shift=0.0)

            def _denoise(x: Tensor, sigma: Tensor) -> Tensor:
                t_tensor = (1.0 - sigma.float()).clamp(0.0, 1.0).to(device=device)
                v = dit.forward_step(
                    x, llm_embeds, ref_embeds, t_tensor, cos, sin, segment_ids=None,
                )
                return -v.float()

        results: list[Tensor] = []
        for idx in range(batch_size):
            item_seed = sampling.item_seed(seed, idx)
            gen = torch.Generator(device="cpu").manual_seed(item_seed)
            noise = torch.randn(
                (1, n_img, dit.config.in_channels),
                generator=gen,
                dtype=torch.float32,
            ).to(device=device)
            if sampler_name == "euler":
                if init_latent is not None and denoise < 1.0:
                    clean = init_latent[idx : idx + 1].to(device=device, dtype=torch.float32)
                    z = t_start * clean + (1.0 - t_start) * noise
                else:
                    z = noise

                for t_curr, t_next in pairs:
                    t_tensor = torch.full((1,), t_curr, device=device, dtype=torch.float32)
                    v = dit.forward_step(
                        z, llm_embeds, ref_embeds, t_tensor, cos, sin, segment_ids=None,
                    )
                    z = z + v.float() * (t_next - t_curr)
            else:
                if init_latent is not None and denoise < 1.0:
                    clean = init_latent[idx : idx + 1].to(device=device, dtype=torch.float32)
                else:
                    clean = torch.zeros_like(noise)
                z = sampling.sample(
                    _denoise,
                    noise,
                    clean,
                    sigmas,
                    sampler_name,
                    model_sampling,
                    seed=item_seed,
                    disable_pbar=True,
                )
            results.append(z)
        return torch.cat(results, dim=0)

    @torch.inference_mode()
    def _refine_single_frame(
        self,
        image_bhwc: Tensor,
        llm_features: Tensor,
        *,
        steps: int,
        denoise: float,
        seed: int,
        sampler_name: str = "euler",
        degrid: bool = True,
    ) -> Tensor:
        if float(denoise) <= 0.0:
            return image_bhwc[:, :, :, :3].float().clamp(0.0, 1.0)
        _, h, w, _ = image_bhwc.shape
        init_lat = self.encode_output_latent(image_bhwc)
        sampled = self.sample_latent(
            llm_features,
            width=w,
            height=h,
            steps=steps,
            seed=seed,
            batch_size=int(image_bhwc.shape[0]),
            sampler_name=sampler_name,
            init_latent=init_lat,
            denoise=denoise,
        )
        return self.decode_vae(sampled, grid_h=h // 16, grid_w=w // 16, degrid=degrid)

    @torch.inference_mode()
    def refine_image(
        self,
        image_bhwc: Tensor,
        conditioning: str | Tensor,
        *,
        steps: int = 12,
        denoise: float = 0.35,
        seed: int = 0,
        sampler_name: str = "euler",
        traversal: str = "linear",
        degrid: bool = True,
    ) -> Tensor:
        if traversal not in {"linear", "checkerboard", "disabled"}:
            raise ValueError(
                f"Ideogram 4.6 unsupported redraw traversal {traversal!r}"
            )
        if traversal == "disabled" or float(denoise) <= 0.0:
            return image_bhwc[:, :, :, :3].float().clamp(0.0, 1.0)
        llm_features = (
            conditioning
            if isinstance(conditioning, Tensor)
            else self.encode_prompt(str(conditioning or ""))
        )
        _, target_h, target_w, _ = image_bhwc.shape
        if target_w * target_h <= _REFINE_TILED_THRESHOLD:
            return self._refine_single_frame(
                image_bhwc,
                llm_features,
                steps=steps,
                denoise=denoise,
                seed=seed,
                sampler_name=sampler_name,
                degrid=degrid,
            )

        tile_w = min(1536, (target_w // 16) * 16)
        tile_h = min(1536, (target_h // 16) * 16)
        overlap_x = min(256, max(32, (tile_w // 4 // 16) * 16))
        overlap_y = min(256, max(32, (tile_h // 4 // 16) * 16))

        def _positions(full: int, size: int, ov: int) -> list[int]:
            if full <= size:
                return [0]
            step = max(16, size - ov)
            coords = list(range(0, full - size, step))
            if not coords or coords[-1] != full - size:
                coords.append(full - size)
            return coords

        xs = _positions(target_w, tile_w, overlap_x)
        ys = _positions(target_h, tile_h, overlap_y)
        acc = torch.zeros_like(image_bhwc, dtype=torch.float32)
        wsum = torch.zeros((image_bhwc.shape[0], target_h, target_w, 1), dtype=torch.float32)
        ramp_x = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, overlap_x)))
        ramp_y = 0.5 * (1.0 - torch.cos(torch.linspace(0.0, math.pi, overlap_y)))
        coords = [(yi, xi) for yi in range(len(ys)) for xi in range(len(xs))]
        if traversal == "checkerboard":
            coords = (
                [c for c in coords if (c[0] + c[1]) % 2 == 0]
                + [c for c in coords if (c[0] + c[1]) % 2 == 1]
            )
        for tile_idx, (yi, xi) in enumerate(coords):
            y = ys[yi]
            x = xs[xi]
            tile = image_bhwc[:, y : y + tile_h, x : x + tile_w, :]
            out_tile = self._refine_single_frame(
                tile,
                llm_features,
                steps=steps,
                denoise=denoise,
                seed=(seed + tile_idx) % (1 << 64),
                sampler_name=sampler_name,
                degrid=degrid,
            )
            my = torch.ones(tile_h, dtype=torch.float32)
            mx = torch.ones(tile_w, dtype=torch.float32)
            if yi > 0:
                my[:overlap_y] = ramp_y
            if yi < len(ys) - 1:
                my[-overlap_y:] = ramp_y.flip(0)
            if xi > 0:
                mx[:overlap_x] = ramp_x
            if xi < len(xs) - 1:
                mx[-overlap_x:] = ramp_x.flip(0)
            mask = (my[:, None] * mx[None, :])[None, :, :, None]
            acc[:, y : y + tile_h, x : x + tile_w, :] += out_tile * mask
            wsum[:, y : y + tile_h, x : x + tile_w, :] += mask
        return (acc / wsum.clamp_min(1e-6)).clamp(0.0, 1.0)

    def component_bytes(self, role: str) -> int:
        return tensor_bytes(getattr(self, f"_{role}"))

    def release(self) -> None:
        self._dit = self._text_encoder = self._vae = None
        self._prompt_cache.clear()
        self._magic_prompt_cache.clear()

    def release_component(self, role: str) -> None:
        if role not in {"dit", "text_encoder", "vae"}:
            raise ValueError(f"unknown Ideogram 4.6 model component: {role}")
        setattr(self, f"_{role}", None)
        if role == "text_encoder":
            self._prompt_cache.clear()
            self._magic_prompt_cache.clear()


@dataclass
class Ideogram46RenderSession:
    runtime: Ideogram46Runtime
    conditioning: Tensor
    rendered_prompt: str
    width: int
    height: int
    steps: int
    sampler_name: str = "euler"
    batch_size: int = 1
    ref_tokens: Tensor | None = None
    ref_grids: tuple[tuple[int, int], ...] = ()
    snapback_source: Tensor | None = None
    vae_degrid: bool = True
    negative_conditioning: Any = None

    def sample_latent(self, seed: int) -> Tensor:
        return self.runtime.sample_latent(
            self.conditioning,
            width=self.width,
            height=self.height,
            steps=self.steps,
            seed=seed,
            batch_size=self.batch_size,
            sampler_name=self.sampler_name,
            ref_tokens=self.ref_tokens,
            ref_grids=self.ref_grids,
        )

    def decode(self, samples: Tensor) -> Tensor:
        decoded = self.runtime.decode_vae(
            samples,
            grid_h=self.height // 16,
            grid_w=self.width // 16,
            degrid=self.vae_degrid,
        )
        if (
            self.snapback_source is not None
            and decoded.shape[1:3] == self.snapback_source.shape[1:3]
        ):
            return diff_snapback(self.snapback_source, decoded)
        return decoded

    def sample(self, seed: int) -> Tensor:
        return self.decode(self.sample_latent(seed))


class Ideogram46Backend:
    descriptor = IDEOGRAM46_DESCRIPTOR

    def __init__(self, residency=RESIDENCY) -> None:
        self._lock = threading.RLock()
        self._runtimes: dict[Ideogram46Models, Ideogram46Runtime] = {}
        self.residency = residency

    def _register_runtime(self, runtime: Ideogram46Runtime) -> Ideogram46Runtime:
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
        from ..planning import IDEOGRAM46_CAPABILITIES

        return dict(IDEOGRAM46_CAPABILITIES)

    @staticmethod
    def compile_render(cfg: Any) -> CompiledRender:
        return compile_render(cfg)

    def validate_assets(self, model_root: str, bundle) -> None:
        missing = bundle.missing(model_root)
        if missing:
            detail = ", ".join(f"{c.role} ({c.asset})" for c in missing)
            raise FileNotFoundError(
                f"Ideogram 4.6 bundle {bundle.bundle_id!r} is incomplete: missing {detail}"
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
        width: int,
        height: int,
        resolution: int | None = None,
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
        activations = max(
            4 * GIB,
            batch_activation_bytes(
                width,
                height,
                cfg.batch_size,
                base=2 * GIB,
                first_per_pixel=_DECODE_BYTES_PER_PIXEL,
                extra_per_pixel=128,
            ),
        )
        edit_source = getattr(cfg, "edit_source_image", None)
        extra_refs = tuple(getattr(cfg, "edit_reference_images", ()) or ())
        num_refs = (1 if edit_source else 0) + len(extra_refs)
        if num_refs > 0:
            ref_res = int(getattr(cfg, "edit_resolution", None) or 1024)
            ref_pixels = min(_MAX_PIXELS, ref_res * ref_res)
            activations += max(512 * (1 << 20), ref_pixels * 256)
        dit_files = resolve_dit_files(models.dit)
        assets = tuple(("dit", shard) for shard in dit_files) + (
            ("text_encoder", models.text_encoder),
            ("vae", models.vae),
        )
        res = weights_reservation(
            BACKEND_ID,
            environment,
            assets,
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
                num_refs,
            ),
        )
        if res is not None:
            # Normalize sharded DiT asset labels to match _register_runtime keys.
            res = replace(
                res,
                assets=(
                    ("dit", models.dit.name),
                    ("text_encoder", models.text_encoder.name),
                    ("vae", models.vae.name),
                ),
            )
        return res

    def runtime(self, cfg: Any, plan: ExecutionPlan | None = None) -> Ideogram46Runtime:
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
                runtime = Ideogram46Runtime(models)
                self._runtimes[models] = runtime
            return self._register_runtime(runtime)

    def conditioning_runtime(self, cfg: Any) -> Ideogram46Runtime:
        return self.runtime(cfg)

    def isolated_runtime(self, cfg: Any, plan: ExecutionPlan) -> Ideogram46Runtime:
        models = model_config(RuntimeEnvironment.from_config(cfg), plan)
        return Ideogram46Runtime(models)

    def prepare_render(
        self,
        runtime: Ideogram46Runtime,
        request: RenderRequest,
        *,
        stage: StageTimer,
        say,
    ) -> Ideogram46RenderSession:
        inputs = request.inputs
        denoise = request.plan.render.denoise
        raw_refs = list(request.references)
        width, height = request.width, request.height

        ref_tokens_list: list[Tensor] = []
        ref_grids: list[tuple[int, int]] = []
        snapback_source: Tensor | None = None
        if raw_refs:
            say(
                f"[1/8] encoding {len(raw_refs)} reference image"
                f"{'s' if len(raw_refs) != 1 else ''} (Ideogram 4.6)"
            )
            with stage("edit_source_encode"):
                resolution = getattr(inputs, "edit_resolution", None)
                prepared_refs = [
                    prepare_reference_image(ref, resolution=resolution) for ref in raw_refs
                ]
                total_ref_tokens = sum(
                    (int(ref.shape[1]) // 32) * (int(ref.shape[2]) // 32)
                    for ref in prepared_refs
                )
                if total_ref_tokens > MAX_REFERENCE_TOKENS:
                    raise ValueError(
                        f"Ideogram 4.6 reference tokens ({total_ref_tokens}) exceed "
                        f"limit of {MAX_REFERENCE_TOKENS} (~4096px² total). "
                        "Reduce edit_resolution or the number of reference images."
                    )
                use_source_size = bool(getattr(inputs, "edit_use_source_size", False))
                if use_source_size:
                    width, height = edit_canvas_dimensions(
                        int(raw_refs[0].shape[2]),
                        int(raw_refs[0].shape[1]),
                        resolution,
                    )
                if len(raw_refs) == 1:
                    if prepared_refs[0].shape[1:3] == (height, width):
                        snapback_source = prepared_refs[0]
                    elif use_source_size:
                        snapback_source = image_ops.resize_bhwc(
                            raw_refs[0][:, :, :, :3], "lanczos", width, height,
                        )
                for prepared in prepared_refs:
                    tokens, grid = runtime.encode_reference_image(prepared, resolution=None)
                    ref_tokens_list.append(tokens)
                    ref_grids.append(grid)

        ref_tokens = torch.cat(ref_tokens_list, dim=0) if ref_tokens_list else None

        effective_prompt = request.prompt
        if inputs.magic_prompt:
            say("[1/8] expanding Magic Prompt (Ideogram 4.6)")
            with stage("magic_prompt"):
                effective_prompt = runtime.expand_magic_prompt(
                    request.prompt,
                    width=width,
                    height=height,
                    references=tuple(raw_refs),
                    reference_keys=tuple(request.reference_keys),
                    seed=inputs.seed,
                )

        say("[1/8] encoding prompt (Ideogram 4.6)")
        with stage("text_encode"):
            conditioning = runtime.encode_conditioning(
                effective_prompt,
                has_references=bool(raw_refs),
            )

        return Ideogram46RenderSession(
            runtime=runtime,
            conditioning=conditioning,
            rendered_prompt=effective_prompt,
            width=width,
            height=height,
            steps=denoise.steps,
            sampler_name=denoise.sampler,
            batch_size=request.plan.intent.batch_size,
            ref_tokens=ref_tokens,
            ref_grids=tuple(ref_grids),
            snapback_source=snapback_source,
            vae_degrid=inputs.vae_degrid,
        )

    def redraw(self, runtime: Ideogram46Runtime, request: RedrawRequest) -> Tensor:
        image = request.image
        params = request.params
        if params.order not in {"linear", "checkerboard", "disabled"}:
            raise ValueError(
                f"Ideogram 4.6 unsupported redraw traversal {params.order!r}"
            )
        _, src_h, src_w, _ = image.shape
        target_w = max(_MIN_SIDE, int(round(src_w * float(params.upscale_by) / 16.0)) * 16)
        target_h = max(_MIN_SIDE, int(round(src_h * float(params.upscale_by) / 16.0)) * 16)
        if target_w > _MAX_SIDE or target_h > _MAX_SIDE:
            raise ValueError(
                f"Ideogram 4.6 redraw dimensions must be at most {_MAX_SIDE}px "
                f"(got {target_w}x{target_h})"
            )
        if target_w * target_h > _MAX_PIXELS:
            raise ValueError(
                f"Ideogram 4.6 redraw pixel area must be at most {_MAX_PIXELS} "
                f"(got {target_w}x{target_h})"
            )
        prepared = image[:, :, :, :3]
        if target_w != src_w or target_h != src_h:
            if request.upscale_model is not None:
                prepared = upscale.upscale_with_model(
                    request.upscale_model,
                    prepared,
                    device=runtime.models.device,
                    output_size=(target_w, target_h),
                    **({} if request.upscale_degrid else {"degrid": False}),
                )
            else:
                prepared = image_ops.resize_bhwc(prepared, "lanczos", target_w, target_h)
        if params.order == "disabled" or float(params.denoise) <= 0.0:
            return prepared
        if params.sampler_name not in IDEOGRAM46_DESCRIPTOR.samplers:
            allowed = ", ".join(IDEOGRAM46_DESCRIPTOR.samplers)
            raise ValueError(
                f"Ideogram 4.6 redraw supports samplers ({allowed}) (got {params.sampler_name!r})"
            )
        if params.scheduler not in IDEOGRAM46_DESCRIPTOR.schedulers:
            raise ValueError(
                f"Ideogram 4.6 redraw requires scheduler 'logit_normal' (got {params.scheduler!r})"
            )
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
            sampler_name=params.sampler_name,
            traversal=params.order,
            degrid=request.vae_degrid,
        )

    def release(self) -> None:
        with self._lock:
            for runtime in self._runtimes.values():
                runtime.release()
            self._runtimes.clear()
            self.residency.forget_owner(BACKEND_ID)
        gc.collect()
