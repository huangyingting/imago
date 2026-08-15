"""Krea 2 diffusion pipeline: LoRAs, text conditioning, sampling, and VAE."""

from __future__ import annotations

import gc
import logging
import math
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from numbers import Real

import torch
from torch import Tensor

from . import accel, edit, loaders, sampling
from .models import vae as vae_module
from .models.dit import SingleStreamDiT
from .models.vae import WanVAE
from .prompting import EXPANSION_SYSTEM_PROMPT

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Krea2Models:
    model_root: str = loaders.DEFAULT_MODEL_ROOT
    dit_model_name: str = "moodyKrea2Mix_v50BF16.safetensors"
    text_encoder_model_name: str = "qwen3vl_4b_bf16.safetensors"
    vae_name: str = "qwen_image_vae.safetensors"
    loras: tuple[tuple[str, float], ...] = field(default_factory=tuple)
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    fp8_backend: str = "auto"
    int8_backend: str = "auto"

    def __post_init__(self) -> None:
        object.__setattr__(self, "loras", tuple(self.loras))


class Krea2Pipeline:
    """Own the lazily loaded models and expose generation operations."""

    def __init__(self, config: Krea2Models | None = None):
        self.config = config or Krea2Models()
        self.device = self.config.device
        self.dtype = self.config.dtype
        self.model_sampling = sampling.FlowModelSampling(shift=1.15)
        self._dit: SingleStreamDiT | None = None
        self._dit_lock = threading.Lock()
        self._vae: WanVAE | None = None
        self._text_encoder = None
        self._sampler_cache_lock = threading.Lock()
        self._conditioning_source: Tensor | None = None
        self._conditioning_version: int | None = None
        self._prepared_contexts: OrderedDict[tuple[int, float, float], Tensor] = (
            OrderedDict()
        )
        self._frequency_cache: OrderedDict[tuple, Tensor] = OrderedDict()
        self._schedule_cache: OrderedDict[tuple, Tensor] = OrderedDict()
        self._weighted_prompt_cache: OrderedDict[str, Tensor] = OrderedDict()
        self._grounded_cache: OrderedDict[tuple, Tensor] = OrderedDict()
        self._edit_source_cache: OrderedDict[
            tuple, tuple[tuple[Tensor, ...], bool]
        ] = OrderedDict()
        self._projected_source_cache: OrderedDict[
            tuple, edit.PreparedSources
        ] = OrderedDict()

    # --- lazy loaders ----------------------------------------------------------
    @property
    def dit(self) -> SingleStreamDiT:
        if self._dit is not None:
            return self._dit
        with self._dit_lock:
            if self._dit is not None:
                return self._dit
            dit = loaders.load_dit(
                self.config.dit_model_name,
                self.device,
                self.dtype,
                self.config.model_root,
                self.config.fp8_backend,
                self.config.int8_backend,
            )
            for lora_name, strength in self.config.loras:
                from .lora import apply_lora, load_lora_file

                path = loaders.require_model(
                    "loras", lora_name, self.config.model_root, f"LoRA {lora_name!r}"
                )
                apply_lora(
                    dit,
                    load_lora_file(path),
                    strength,
                    lora_name=lora_name,
                )
            loaders.finalize_dit_quantization(dit)
            # Compute-dtype weights benefit from one reusable compiled graph.
            # Packed backends already own the GEMM and currently graph-break.
            if not (
                getattr(dit, "_uses_marlin", False)
                or getattr(dit, "_uses_int8", False)
            ):
                accel.compile_repeated_blocks(dit.blocks)
            self._dit = dit
            return dit

    @property
    def vae(self) -> WanVAE:
        if self._vae is None:
            self._vae = loaders.load_vae(
                self.config.vae_name, self.device, self.dtype, self.config.model_root
            )
        return self._vae

    @property
    def text_encoder(self):
        if self._text_encoder is None:
            self._text_encoder = loaders.load_text_encoder(
                self.config.text_encoder_model_name,
                self.device,
                self.dtype,
                self.config.model_root,
                self.config.fp8_backend,
                self.config.int8_backend,
            )
        return self._text_encoder

    def free_text_encoder(self) -> None:
        """Drop the Qwen3-VL weights once conditioning has been computed."""
        if self._text_encoder is not None:
            self._text_encoder = None
            gc.collect()
            torch.cuda.empty_cache()

    # --- conditioning and latent operations -----------------------------------
    def encode_prompt(self, prompt: str) -> Tensor:
        """Encode text to ``(1, seq, txtlayers*txtdim)`` conditioning."""
        return self.text_encoder.encode(prompt)

    def encode_prompt_weighted(self, prompt: str) -> Tensor:
        """Encode CFG negative text with ``(concept:weight)`` syntax."""
        with self._sampler_cache_lock:
            cached = self._weighted_prompt_cache.get(prompt)
            if cached is not None:
                self._weighted_prompt_cache.move_to_end(prompt)
                return cached
        conditioning = self.text_encoder.encode_weighted(prompt)
        with self._sampler_cache_lock:
            return self._remember(
                self._weighted_prompt_cache,
                prompt,
                conditioning,
                max_entries=8,
            )

    def encode_grounded(
        self,
        prompt: str,
        references: list[Tensor],
        grounding_px: int = 768,
        system_prompt: str = "",
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> Tensor:
        """Encode an edit instruction with its Qwen3-VL image references."""
        cache_key = (
            prompt,
            grounding_px,
            system_prompt,
            reference_keys,
        )
        if reference_keys is not None:
            with self._sampler_cache_lock:
                cached = self._grounded_cache.get(cache_key)
                if cached is not None:
                    self._grounded_cache.move_to_end(cache_key)
                    return cached
        conditioning = self.text_encoder.encode_grounded(
            prompt,
            references,
            grounding_px,
            system_prompt,
        )
        if reference_keys is None:
            return conditioning
        with self._sampler_cache_lock:
            return self._remember(
                self._grounded_cache,
                cache_key,
                conditioning,
                max_entries=8,
            )

    def encode_grounded_weighted(
        self,
        prompt: str,
        references: list[Tensor],
        grounding_px: int = 768,
        system_prompt: str = "",
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> Tensor:
        """Encode grounded CFG negative text with weighted concepts."""
        cache_key = (
            "weighted",
            prompt,
            grounding_px,
            system_prompt,
            reference_keys,
        )
        if reference_keys is not None:
            with self._sampler_cache_lock:
                cached = self._grounded_cache.get(cache_key)
                if cached is not None:
                    self._grounded_cache.move_to_end(cache_key)
                    return cached
        conditioning = self.text_encoder.encode_grounded_weighted(
            prompt,
            references,
            grounding_px,
            system_prompt,
        )
        if reference_keys is None:
            return conditioning
        with self._sampler_cache_lock:
            return self._remember(
                self._grounded_cache,
                cache_key,
                conditioning,
                max_entries=8,
            )

    def expand_theme(
        self,
        theme: str,
        seed: int,
        system_prompt: str = EXPANSION_SYSTEM_PROMPT,
    ) -> str:
        """Generate one image prompt with the same resident Qwen model used for encoding."""
        return self.text_encoder.generate_prompt(theme, seed, system_prompt=system_prompt)

    def analyze_images(
        self,
        images: list[Tensor],
        prompt: str,
        **kwargs,
    ) -> str:
        """Flag only proven severe extra, missing, detached, or displaced anatomy."""
        return self.text_encoder.analyze_images(images, prompt, **kwargs)

    @staticmethod
    def empty_latent(width: int, height: int, batch_size: int = 1) -> Tensor:
        """Create an empty 16-channel latent batch."""
        return torch.zeros([batch_size, 16, height // 8, width // 8], dtype=torch.float32)

    @torch.no_grad()
    def vae_encode(self, image: Tensor) -> Tensor:
        """Encode BHWC pixels in ``[0, 1]`` to ``(B, 16, h, w)`` latents."""
        pixels = image[:, :, :, :3]
        h = (pixels.shape[1] // 8) * 8
        w = (pixels.shape[2] // 8) * 8
        if h != pixels.shape[1] or w != pixels.shape[2]:
            y_off = (pixels.shape[1] % 8) // 2
            x_off = (pixels.shape[2] % 8) // 2
            pixels = pixels[:, y_off:y_off + h, x_off:x_off + w]
        x = pixels.movedim(-1, 1).unsqueeze(2).to(self.device, self.dtype)  # B,C,1,H,W
        x = x * 2.0 - 1.0
        latent = self.vae.encode(x)
        return latent.squeeze(2).float()

    @torch.no_grad()
    def vae_decode(self, latent: Tensor) -> Tensor:
        """Decode ``(B, 16, h, w)`` latents to BHWC pixels in ``[0, 1]``."""
        z = latent.to(self.device, self.dtype)
        if z.ndim == 4:
            z = z.unsqueeze(2)
        pixels = self.vae.decode(z)
        pixels = torch.clamp((pixels.float() + 1.0) / 2.0, min=0.0, max=1.0)
        return pixels.squeeze(2).movedim(1, -1).cpu()

    @staticmethod
    def _tensor_version(tensor: Tensor) -> int | None:
        try:
            return tensor._version
        except RuntimeError:
            return None

    @staticmethod
    def _remember(
        cache: OrderedDict,
        key: object,
        value,
        max_entries: int = 4,
    ):
        cache[key] = value
        cache.move_to_end(key)
        while len(cache) > max_entries:
            cache.popitem(last=False)
        return value

    def _prepare_context(
        self,
        cond: Tensor,
        batch_size: int,
        prompt_adherence_strength: float,
        prompt_adherence_text_scale: float,
    ) -> Tensor:
        dit = self.dit
        version = self._tensor_version(cond)
        key = (
            batch_size,
            prompt_adherence_strength,
            prompt_adherence_text_scale,
        )
        with self._sampler_cache_lock:
            if version is None:
                return dit.prepare_context(
                    cond.to(self.device, self.dtype),
                    batch_size,
                    prompt_adherence_strength,
                    prompt_adherence_text_scale,
                )
            if (
                self._conditioning_source is not cond
                or self._conditioning_version != version
            ):
                self._conditioning_source = cond
                self._conditioning_version = version
                self._prepared_contexts.clear()
            context = self._prepared_contexts.get(key)
            if context is not None:
                self._prepared_contexts.move_to_end(key)
                return context
            return self._remember(
                self._prepared_contexts,
                key,
                dit.prepare_context(
                    cond.to(self.device, self.dtype),
                    batch_size,
                    prompt_adherence_strength,
                    prompt_adherence_text_scale,
                ),
            )

    def _prepare_frequencies(self, latent: Tensor, text_length: int) -> Tensor:
        dit = self.dit
        key = (
            latent.shape[0],
            latent.shape[-2],
            latent.shape[-1],
            text_length,
            str(latent.device),
        )
        with self._sampler_cache_lock:
            freqs = self._frequency_cache.get(key)
            if freqs is not None:
                self._frequency_cache.move_to_end(key)
                return freqs
            return self._remember(
                self._frequency_cache,
                key,
                dit.prepare_frequencies(
                    latent.shape[0],
                    latent.shape[-2],
                    latent.shape[-1],
                    text_length,
                    latent.device,
                ),
            )

    def _prepare_sigmas(
        self,
        scheduler: str,
        steps: int,
        denoise: float,
        start_step: int | None,
        last_step: int | None,
        force_full_denoise: bool,
    ) -> Tensor:
        key = (
            scheduler,
            steps,
            denoise,
            start_step,
            last_step,
            force_full_denoise,
        )
        with self._sampler_cache_lock:
            sigmas = self._schedule_cache.get(key)
            if sigmas is not None:
                self._schedule_cache.move_to_end(key)
                return sigmas
            sigmas = sampling.calculate_sigmas(
                self.model_sampling,
                scheduler,
                steps,
                denoise,
            )
            sigmas = sampling.slice_sigmas(
                sigmas,
                start_step,
                last_step,
                force_full_denoise,
            )
            return self._remember(self._schedule_cache, key, sigmas)

    def _make_denoiser(
        self,
        cond: Tensor,
        latent: Tensor,
        prompt_adherence_strength: float,
        prompt_adherence_text_scale: float,
    ):
        dit = self.dit
        context = self._prepare_context(
            cond,
            latent.shape[0],
            prompt_adherence_strength,
            prompt_adherence_text_scale,
        )
        freqs = self._prepare_frequencies(latent, context.shape[1])
        def denoise(x: Tensor, sigma: Tensor) -> Tensor:
            if context.shape[0] not in (1, x.shape[0]):
                raise ValueError(
                    f"conditioning batch {context.shape[0]} cannot drive latent batch {x.shape[0]}"
                )
            out = dit(
                x.to(self.dtype),
                sigma.to(self.device).float(),
                context,
                context_is_prepared=True,
                freqs=freqs,
            )
            return out.float()

        return denoise

    def _make_edit_denoiser(
        self,
        cond: Tensor,
        latent: Tensor,
        source_latents: list[Tensor],
        *,
        subject_boost: float,
        scene_boost: float,
        subject_boost_mask: Tensor | None,
        prompt_adherence_strength: float,
        prompt_adherence_text_scale: float,
        prepared_sources: edit.PreparedSources | None = None,
    ):
        context = self._prepare_context(
            cond,
            latent.shape[0],
            prompt_adherence_strength,
            prompt_adherence_text_scale,
        )
        prepared = edit.prepare_edit(
            self.dit,
            source_latents,
            latent,
            context.shape[1],
            subject_boost=subject_boost,
            scene_boost=scene_boost,
            subject_boost_mask=subject_boost_mask,
            prepared_sources=prepared_sources,
        )
        def denoise(x: Tensor, sigma: Tensor) -> Tensor:
            output = edit.edit_forward(
                self.dit,
                x.to(self.dtype),
                sigma.to(self.device).float(),
                context,
                prepared,
            )
            return output.float()

        return denoise

    @staticmethod
    def _guided_denoiser(positive, negative, cfg: float):
        def denoise(x: Tensor, sigma: Tensor) -> Tensor:
            negative_output = negative(x, sigma)
            positive_output = positive(x, sigma)
            return negative_output + cfg * (
                positive_output - negative_output
            )

        return denoise

    @staticmethod
    def _negative_conditioning_denoiser(
        positive,
        negative,
        strength: float,
        guidance_steps: int,
    ):
        step = 0

        def denoise(x: Tensor, sigma: Tensor) -> Tensor:
            nonlocal step
            if step >= guidance_steps:
                return positive(x, sigma)
            step += 1
            negative_output = negative(x, sigma)
            positive_output = positive(x, sigma)
            return positive_output + strength * (
                positive_output - negative_output
            )

        return denoise

    @staticmethod
    def _validate_guidance_settings(
        cfg: float,
        negative_cond: Tensor | None,
        negative_guidance_strength: float,
        negative_guidance_steps: int,
    ) -> None:
        strength = negative_guidance_strength
        if (
            isinstance(strength, bool)
            or not isinstance(strength, Real)
            or not math.isfinite(strength)
            or not 0 <= strength <= 1
        ):
            raise ValueError(
                "negative-conditioning guidance strength must be between 0 and 1"
            )
        if cfg != 1.0 and strength:
            raise ValueError(
                "negative-conditioning guidance requires cfg=1"
            )
        if (cfg != 1.0 or strength) and negative_cond is None:
            raise ValueError(
                "guided sampling requires negative conditioning"
            )
        if (
            isinstance(negative_guidance_steps, bool)
            or not isinstance(negative_guidance_steps, int)
            or negative_guidance_steps <= 0
        ):
            raise ValueError(
                "negative-conditioning guidance steps must be a positive integer"
            )

    def _run_sample(
        self,
        make_denoiser,
        latent: Tensor,
        seed: int,
        steps: int,
        sampler_name: str,
        scheduler: str,
        denoise: float,
        start_step: int | None,
        last_step: int | None,
        force_full_denoise: bool,
        add_noise: bool,
        disable_pbar: bool,
        latent_is_empty: bool | None,
    ) -> Tensor:
        sigmas = self._prepare_sigmas(
            scheduler,
            steps,
            denoise,
            start_step,
            last_step,
            force_full_denoise,
        )
        if len(sigmas) <= 1:
            return latent

        if add_noise:
            noise = sampling.prepare_noise(latent, seed).to(self.device)
        else:
            noise = torch.zeros_like(latent, device=self.device)
        latent_image = latent.to(self.device)
        if latent_is_empty is None:
            latent_is_empty = bool(torch.count_nonzero(latent_image) == 0)
        if not latent_is_empty:
            latent_image = vae_module.process_latent_in(latent_image)

        samples = sampling.sample(
            make_denoiser(latent_image),
            noise,
            latent_image,
            sigmas,
            sampler_name,
            self.model_sampling,
            seed=seed,
            disable_pbar=disable_pbar,
        )
        return vae_module.process_latent_out(samples.float())

    @torch.no_grad()
    def sample(
        self,
        cond: Tensor,
        latent: Tensor,
        seed: int,
        steps: int,
        cfg: float = 1.0,
        sampler_name: str = "euler_ancestral",
        scheduler: str = "sgm_uniform",
        denoise: float = 1.0,
        start_step: int | None = None,
        last_step: int | None = None,
        force_full_denoise: bool = True,
        add_noise: bool = True,
        disable_pbar: bool = False,
        latent_is_empty: bool | None = None,
        prompt_adherence_strength: float = 0.0,
        prompt_adherence_text_scale: float = 1.0,
        negative_cond: Tensor | None = None,
        negative_guidance_strength: float = 0.0,
        negative_guidance_steps: int = 5,
    ) -> Tensor:
        """Sample a latent batch; known empty/non-empty inputs can skip a device sync."""
        self._validate_guidance_settings(
            cfg,
            negative_cond,
            negative_guidance_strength,
            negative_guidance_steps,
        )

        def make_denoiser(latent_image: Tensor):
            positive = self._make_denoiser(
                cond,
                latent_image,
                prompt_adherence_strength,
                prompt_adherence_text_scale,
            )
            if cfg == 1.0 and not negative_guidance_strength:
                return positive
            negative = self._make_denoiser(
                negative_cond,
                latent_image,
                prompt_adherence_strength,
                prompt_adherence_text_scale,
            )
            if negative_guidance_strength:
                return self._negative_conditioning_denoiser(
                    positive,
                    negative,
                    negative_guidance_strength,
                    negative_guidance_steps,
                )
            return self._guided_denoiser(positive, negative, cfg)

        return self._run_sample(
            make_denoiser,
            latent,
            seed,
            steps,
            sampler_name,
            scheduler,
            denoise,
            start_step,
            last_step,
            force_full_denoise,
            add_noise,
            disable_pbar,
            latent_is_empty,
        )

    @torch.no_grad()
    def prepare_edit_sources(
        self,
        references: list[Tensor],
        width: int,
        height: int,
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> list[Tensor]:
        """Pixel-fit and VAE-encode clean reference latents before sampling."""
        cache_key = (reference_keys, width, height)
        if reference_keys is not None:
            with self._sampler_cache_lock:
                cached = self._edit_source_cache.get(cache_key)
                if cached is not None:
                    self._edit_source_cache.move_to_end(cache_key)
                    return list(cached)
        target = self.empty_latent(width, height)
        source_latents: list[Tensor] = []
        for reference in references:
            fitted = edit.fit_reference_pixels(
                reference,
                target.shape[-2],
                target.shape[-1],
            )
            source = self.vae_encode(fitted)
            source = vae_module.process_latent_in(
                source.to(self.device)
            ).to(self.dtype)
            source_latents.append(source)
        if reference_keys is not None:
            with self._sampler_cache_lock:
                self._remember(
                    self._edit_source_cache,
                    cache_key,
                    tuple(source_latents),
                    max_entries=4,
                )
        return source_latents

    def prepare_edit_mask(
        self,
        mask: Tensor,
        reference: Tensor,
        width: int,
        height: int,
    ) -> Tensor:
        """Apply the subject reference's pixel geometry to its fidelity mask."""
        target = self.empty_latent(width, height)
        return edit.fit_reference_mask(
            mask,
            reference,
            target.shape[-2],
            target.shape[-1],
        )

    @torch.no_grad()
    def sample_edit(
        self,
        cond: Tensor,
        source_latents: list[Tensor],
        latent: Tensor,
        seed: int,
        steps: int,
        cfg: float = 1.0,
        sampler_name: str = "euler",
        scheduler: str = "simple",
        *,
        negative_cond: Tensor | None = None,
        subject_boost: float = 1.0,
        scene_boost: float = 1.0,
        subject_boost_mask: Tensor | None = None,
        disable_pbar: bool = False,
        prompt_adherence_strength: float = 0.0,
        prompt_adherence_text_scale: float = 1.0,
        source_cache_key: tuple | None = None,
        negative_guidance_strength: float = 0.0,
        negative_guidance_steps: int = 5,
    ) -> Tensor:
        """Sample a Krea2 in-context edit from clean source references."""
        self._validate_guidance_settings(
            cfg,
            negative_cond,
            negative_guidance_strength,
            negative_guidance_steps,
        )

        def make_denoiser(latent_image: Tensor):
            options = {
                "subject_boost": subject_boost,
                "scene_boost": scene_boost,
                "subject_boost_mask": subject_boost_mask,
                "prompt_adherence_strength": prompt_adherence_strength,
                "prompt_adherence_text_scale": prompt_adherence_text_scale,
            }
            projected_key = (
                source_cache_key,
                tuple(latent_image.shape),
                str(latent_image.device),
            )
            prepared_sources = None
            if source_cache_key is not None:
                with self._sampler_cache_lock:
                    prepared_sources = self._projected_source_cache.get(
                        projected_key
                    )
                    if prepared_sources is not None:
                        self._projected_source_cache.move_to_end(projected_key)
            if prepared_sources is None:
                prepared_sources = edit.project_edit_sources(
                    self.dit,
                    source_latents,
                    latent_image,
                )
                if source_cache_key is not None:
                    with self._sampler_cache_lock:
                        self._remember(
                            self._projected_source_cache,
                            projected_key,
                            prepared_sources,
                            max_entries=4,
                        )
            positive = self._make_edit_denoiser(
                cond,
                latent_image,
                source_latents,
                prepared_sources=prepared_sources,
                **options,
            )
            if cfg == 1.0 and not negative_guidance_strength:
                return positive
            negative = self._make_edit_denoiser(
                negative_cond,
                latent_image,
                source_latents,
                prepared_sources=prepared_sources,
                **options,
            )
            if negative_guidance_strength:
                return self._negative_conditioning_denoiser(
                    positive,
                    negative,
                    negative_guidance_strength,
                    negative_guidance_steps,
                )
            return self._guided_denoiser(positive, negative, cfg)

        return self._run_sample(
            make_denoiser,
            latent,
            seed,
            steps,
            sampler_name,
            scheduler,
            1.0,
            None,
            None,
            True,
            True,
            disable_pbar,
            True,
        )

    @torch.no_grad()
    def txt2img(self, cond: Tensor, width: int, height: int, seed: int, steps: int,
                sampler_name: str = "euler_ancestral", scheduler: str = "sgm_uniform",
                cfg: float = 1.0, prompt_adherence_strength: float = 0.0,
                prompt_adherence_text_scale: float = 1.0) -> Tensor:
        latent = self.empty_latent(width, height)
        out = self.sample(
            cond,
            latent,
            seed,
            steps,
            cfg,
            sampler_name,
            scheduler,
            latent_is_empty=True,
            prompt_adherence_strength=prompt_adherence_strength,
            prompt_adherence_text_scale=prompt_adherence_text_scale,
        )
        return self.vae_decode(out)
