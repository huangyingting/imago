"""Krea 2 diffusion pipeline: LoRAs, text conditioning, sampling, and VAE."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Hashable, Iterable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from numbers import Real
from pathlib import Path

import torch
from torch import Tensor

from .. import accel, image_ops, loaders, lora, performance, sampling, vae_decode
from . import krea2_conditioning, krea2_edit as edit, krea2_loading, krea2_style_reference as style_reference
from ..models import krea2_vae
from ..models.krea2_dit import SingleStreamDiT
from ..degrid import suppress_vae_nyquist_grid
from ..models.krea2_vae import WanVAE
from ..models.qwen_chat import IMAGE_SLOT, chat_template
from ..components import COMPONENTS, Component, ComponentCache, ComponentRuntime
from .base import RefineSettings
from .configuration import settings_options
from .krea2_contract import DESCRIPTOR, IDENTITY_EDIT_SYSTEM_PROMPT, PROMPT_SYSTEM, SHIFT, bundled_asset
from ..lru import LruCache, tensor_version

if TYPE_CHECKING:
    # Imported where used: the encoder module loads transformers.
    from ..models.text_encoder import Qwen3VLTextEncoder
    from ..planning import ExecutionPlan
    from .base import RenderRequest

#: Pixel budget of each style image the vision tower reads.
STYLE_REFERENCE_VLM_PIXELS = 384 * 384


def edit_template(image_count: int, system_prompt: str = "") -> str:
    """Identity Edit's chat template: the reference images, then the prompt."""
    if image_count < 1:
        raise ValueError("grounded edit conditioning requires at least one image")
    return chat_template(system=system_prompt.strip() or IDENTITY_EDIT_SYSTEM_PROMPT, images=image_count)


def style_reference_template(image_count: int) -> str:
    """The Ostris style-reference prompt inside Krea 2's chat template."""
    if not 1 <= image_count <= 2:
        raise ValueError("style reference requires one or two images")
    vision = "".join(
        f"Picture {index}: {IMAGE_SLOT}"
        for index in range(1, image_count + 1)
    )
    return chat_template(system=PROMPT_SYSTEM, user_prefix=vision)


def encode_grounded(
    encoder: Qwen3VLTextEncoder,
    prompt: str,
    references: list[Tensor],
    grounding_px: int = 768,
    system_prompt: str = "",
    *,
    weighted: bool = False,
    reference_keys: tuple[str, ...] | None = None,
) -> Tensor:
    """Identity Edit conditioning: ``prompt`` grounded on one or two
    references (``weighted`` reads ``(concept:weight)`` negatives), or plain
    text conditioning without any."""
    if not references:
        return krea2_conditioning.encode(encoder, prompt, weighted=weighted)
    if len(references) > 2:
        raise ValueError("identity edit supports at most two reference images")
    return krea2_conditioning.encode(
        encoder,
        prompt,
        edit_template(len(references), system_prompt),
        images=references,
        grounding_px=grounding_px,
        reference_keys=reference_keys,
        weighted=weighted,
    )


def encode_style_references(
    encoder: Qwen3VLTextEncoder,
    prompt: str,
    references: list[Tensor],
    *,
    reference_keys: tuple[str, ...] | None = None,
) -> Tensor:
    """``prompt`` and its style references, as Ostris style LoRAs read them."""
    if not 1 <= len(references) <= 2:
        raise ValueError("style reference requires one or two images")
    fitted = [
        image_ops.fit_area_pixels(image, STYLE_REFERENCE_VLM_PIXELS)
        for image in references
    ]
    return krea2_conditioning.encode(
        encoder,
        prompt,
        style_reference_template(len(fitted)),
        images=fitted,
        reference_keys=reference_keys,
    )


@dataclass(frozen=True)
class Krea2Models:
    model_root: str = loaders.DEFAULT_MODEL_ROOT
    # Krea 2's declared bundle supplies the defaults.
    dit_model_name: str = field(default_factory=lambda: bundled_asset("dit"))
    text_encoder_model_name: str = field(default_factory=lambda: bundled_asset("text_encoder"))
    vae_name: str = field(default_factory=lambda: bundled_asset("vae"))
    decode_vae_name: str = field(default_factory=lambda: bundled_asset("vae"))
    loras: tuple[tuple[str, float], ...] = field(default_factory=tuple)
    runtime_loras: tuple[tuple[str, str, float], ...] = field(
        default_factory=tuple
    )
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    fp8_backend: str = "auto"
    int8_backend: str = "auto"
    compile_blocks: bool = True
    optimize_dit: bool = True
    acceleration_mode: str = "standard"
    #: The depth ControlNet-LoRA file and strength the DiT carries, gated
    #: like a runtime LoRA, for the depth-controlled strategies; part of its
    #: identity, like ``loras``.
    depth_control: tuple[str, float] | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_root", loaders.normalize_model_root(self.model_root))
        object.__setattr__(self, "loras", tuple(
            (name, strength) for name, strength in self.loras
        ))
        object.__setattr__(self, "runtime_loras", tuple(
            (adapter, name, strength)
            for adapter, name, strength in self.runtime_loras
        ))

    @property
    def text_encoder_key(self) -> tuple:
        return (
            self.model_root, self.text_encoder_model_name, self.device,
            self.dtype, self.fp8_backend, self.int8_backend,
        )


@dataclass(frozen=True)
class RuntimeAdapterWindow:
    """Half-open active step range for one runtime-gated adapter."""

    adapter_id: str
    start_step: int
    end_step: int


def runtime_adapter_windows(
    plan: ExecutionPlan,
) -> tuple[RuntimeAdapterWindow, ...]:
    return tuple(
        RuntimeAdapterWindow(adapter_id, phase.start_step, phase.end_step)
        for phase in plan.render.denoise.phases
        for adapter_id in phase.active_runtime_adapters
    )


OWNER = "krea2"


def _components(config: Krea2Models) -> dict[str, Component]:
    def path(kind: str, name: str) -> Path:
        return Path(loaders.resolve_model(kind, name, config.model_root))

    dtype = str(config.dtype)
    adapters = tuple(path("loras", name) for name, _strength in config.loras) + tuple(
        path("loras", name) for _adapter, name, _strength in config.runtime_loras
    )
    return {
        # Runtime adapter gates are buffers, which a kept copy always refreshes.
        "dit": Component(
            OWNER, "dit",
            (
                path("diffusion_models", config.dit_model_name), *adapters,
                *((Path(config.depth_control[0]),) if config.depth_control else ()),
            ),
            (*settings_options(config), config.loras, config.runtime_loras, config.compile_blocks,
             config.optimize_dit, config.depth_control),
            config.device, immutable=True,
        ),
        "text_encoder": Component(
            OWNER, "text_encoder", (path("text_encoders", config.text_encoder_model_name),),
            (dtype, config.fp8_backend, config.int8_backend), config.device, immutable=True,
        ),
        "vae": Component(OWNER, "vae", (path("vae", config.vae_name),), (dtype,), config.device, immutable=True),
        "decode_vae": Component(
            OWNER, "decode_vae", (path("vae", config.decode_vae_name),), (dtype,), config.device,
            immutable=True,
        ),
    }


#: Caches derived from model parts: the parts they depend on, how many
#: entries and how many tensor bytes they keep.
_DERIVED_CACHES: dict[str, tuple[tuple[str, ...], int, int | None]] = {
    "prompts": (("text_encoder",), 8, 256 * 1024**2),
    "weighted_prompts": (("text_encoder",), 8, 256 * 1024**2),
    "grounded": (("text_encoder",), 8, 256 * 1024**2),
    "prepared_contexts": (("dit", "text_encoder"), 8, 256 * 1024**2),
    "frequencies": (("dit",), 4, None),
    "schedules": ((), 4, None),
    "edit_sources": (("vae",), 4, None),
    "projected_sources": (("dit", "vae"), 4, None),
}


class Krea2Pipeline(ComponentRuntime):
    """Own the lazily loaded models and expose generation operations."""

    def __init__(
        self,
        config: Krea2Models,
        components: ComponentCache = COMPONENTS,
    ):
        super().__init__(components)
        self.models = config
        self.dtype = self.models.dtype
        self.model_sampling = sampling.FlowModelSampling(shift=SHIFT)
        self.components = _components(self.models)
        self._sampler_cache_lock = threading.Lock()

    # --- components ------------------------------------------------------------
    @property
    def dit(self) -> SingleStreamDiT:
        return self.component("dit", self._load_dit)[0]

    @property
    def _runtime_adapter_gates(self) -> dict[str, Tensor]:
        """Runtime LoRA gates of the loaded DiT, written in place while sampling."""
        loaded = self.loaded("dit")
        return {} if loaded is None else loaded[1]

    def _load_dit(self) -> tuple[SingleStreamDiT, dict[str, Tensor]]:
        dit = krea2_loading.load_dit(
            self.models.dit_model_name,
            self.device,
            self.dtype,
            self.models.model_root,
            self.models.fp8_backend,
            self.models.int8_backend,
        )

        # Static adapters merge for good; runtime ones answer to a gate the
        # sampler opens for their step window.
        runtime_adapter_gates: dict[str, Tensor] = {}
        adapters = [(None, name, strength) for name, strength in self.models.loras]
        for adapter_id, lora_name, strength in (*adapters, *self.models.runtime_loras):
            gate = None
            if adapter_id is not None:
                if adapter_id in runtime_adapter_gates:
                    raise ValueError(f"runtime adapter ID {adapter_id!r} is duplicated")
                gate = runtime_adapter_gates[adapter_id] = torch.zeros((), device=self.device, dtype=self.dtype)
            label = f"{'LoRA' if gate is None else 'runtime LoRA'} {lora_name!r}"
            path = loaders.require_model("loras", lora_name, self.models.model_root, label)
            with performance.PERFORMANCE.measure("model_load", "krea2:adapter", model=lora_name):
                lora.apply_lora(
                    dit, lora.load_lora_file(path), strength, krea2_loading.lora_target,
                    lora_name=lora_name, runtime_gate=gate, adapter_id=adapter_id,
                )
        loaders.finalize_dit_quantization(dit, label="Krea2")
        if self.models.depth_control is not None:
            from .krea2_relay import DEPTH_CONTROL_ADAPTER, install_depth_control

            control_path, control_strength = self.models.depth_control
            gate = torch.zeros((), device=self.device, dtype=self.dtype)
            dit.register_buffer(
                "depth_control_projection",
                install_depth_control(dit, control_path, control_strength, gate),
                persistent=False,
            )
            runtime_adapter_gates[DEPTH_CONTROL_ADAPTER] = gate
        if self.models.optimize_dit:
            with performance.PERFORMANCE.measure(
                "model_load", "krea2:optimize", model=self.models.dit_model_name
            ):
                dit.optimize_for_inference(int8_turbo=self.models.acceleration_mode == "turbo")
        # Compute-dtype and ConvRot INT8 (torch.ops.comfy_kitchen) weights
        # benefit from one reusable compiled graph across repeated blocks.
        # Marlin and Native FP8 currently graph-break inside their GEMMs.
        if self.models.compile_blocks and not (
            getattr(dit, "_uses_marlin", False)
            or getattr(dit, "_uses_native_fp8", False)
        ):
            with performance.PERFORMANCE.measure("model_load", "krea2:compile", model=self.models.dit_model_name):
                accel.compile_repeated_blocks(dit.blocks)
        return dit, runtime_adapter_gates

    @property
    def vae(self) -> WanVAE:
        return self.component("vae", self._load_vae)

    def _load_vae(self) -> WanVAE:
        return krea2_loading.load_vae(
            self.models.vae_name, self.device, self.dtype, self.models.model_root
        )

    @property
    def decode_vae_model(self) -> WanVAE:
        if self.models.decode_vae_name == self.models.vae_name:
            return self.vae
        return self.component("decode_vae", self._load_decode_vae)

    def _load_decode_vae(self) -> WanVAE:
        return krea2_loading.load_vae(
            self.models.decode_vae_name, self.device, self.dtype, self.models.model_root,
        )

    @property
    def text_encoder(self):
        return self.component("text_encoder", self._load_text_encoder)

    def _load_text_encoder(self):
        return krea2_loading.load_text_encoder(
            self.models.text_encoder_model_name,
            self.device,
            self.dtype,
            self.models.model_root,
            self.models.fp8_backend,
            self.models.int8_backend,
        )

    def _cache(self, name: str) -> LruCache:
        roles, entries, max_bytes = _DERIVED_CACHES[name]
        return self.role_cache(roles, name, max_entries=entries, max_bytes=max_bytes)

    def release_dit(self) -> None:
        """Move the DiT off the GPU (to host memory when it fits)."""
        self.evict("dit")

    # --- conditioning and latent operations -----------------------------------
    def encode_prompt(self, prompt: str) -> Tensor:
        """Encode text; cached conditioning should be treated as read-only."""
        with self._sampler_cache_lock:
            entry = self._cache("prompts").get(prompt)
            if entry is not None:
                version, conditioning = entry
                if version is not None and tensor_version(conditioning) == version:
                    return conditioning
                self._cache("prompts").pop(prompt)
        conditioning = krea2_conditioning.encode(self.text_encoder, prompt)
        with self._sampler_cache_lock:
            self._cache("prompts").put(prompt, (tensor_version(conditioning), conditioning))
        return conditioning

    def encode_negative(self, prompt: str) -> Tensor:
        """Encode CFG negative text with ``(concept:weight)`` syntax."""
        return self._cache("weighted_prompts").get_or_compute(
            prompt, lambda: krea2_conditioning.encode(self.text_encoder, prompt, weighted=True),
        )

    def _remembered(self, cache: str, key: Hashable, stable: bool, compute: Callable[[], Any]) -> Any:
        """``compute()``, remembered in ``cache`` when its inputs have stable
        keys (uploaded references do; ad-hoc tensors do not)."""
        return self._cache(cache).get_or_compute(key, compute) if stable else compute()

    def _encode_sources(self, fitted: Iterable[Tensor]) -> tuple[Tensor, ...]:
        """VAE-encode fitted reference images into model-space latents."""
        return tuple(
            krea2_vae.process_latent_in(self.vae_encode(image).to(self.device)).to(self.dtype)
            for image in fitted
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
        return self._remembered("grounded", cache_key, reference_keys is not None, lambda: encode_grounded(
            self.text_encoder,
            prompt,
            references,
            grounding_px,
            system_prompt,
            reference_keys=reference_keys,
        ))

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
        return self._remembered("grounded", cache_key, reference_keys is not None, lambda: encode_grounded(
            self.text_encoder,
            prompt,
            references,
            grounding_px,
            system_prompt,
            weighted=True,
            reference_keys=reference_keys,
        ))

    def encode_style_references(
        self,
        prompt: str,
        references: list[Tensor],
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> Tensor:
        """Encode the prompt and references for an Ostris style LoRA."""
        cache_key = (
            "style-reference",
            prompt,
            reference_keys,
        )
        return self._remembered("grounded", cache_key, reference_keys is not None, lambda: encode_style_references(
            self.text_encoder,
            prompt,
            references,
            reference_keys=reference_keys,
        ))

    def expand_theme(
        self,
        theme: str,
        seed: int,
        system_prompt: str,
    ) -> str:
        """Generate one image prompt with the same resident Qwen model used for encoding."""
        return self.text_encoder.generate_prompt(theme, seed, system_prompt=system_prompt)

    def analyze_images(
        self,
        images: list[Tensor],
        prompt: str,
        **kwargs,
    ) -> str:
        """Answer ``prompt`` about ``images`` with the vision-language encoder."""
        return self.text_encoder.analyze_images(images, prompt, **kwargs)

    def sample_latent(
        self,
        conditioning: Any,
        *,
        seed: int,
        request: RenderRequest,
        negative: Any = None,
        source_latents: list[Tensor] | None = None,
        subject_boost_mask: Tensor | None = None,
    ) -> Tensor:
        """Sample ``request``'s latent with the plan's denoise program: its
        sampling replaces whatever the request asked for, and the request's
        conditioning protocol chooses plain, identity-edit or style-reference
        sampling."""
        cfg = request.inputs
        denoise = request.plan.render.denoise
        width, height = request.width, request.height
        latent = self.empty_latent(width, height, cfg.batch_size)
        if cfg.conditioning == "style-reference":
            return self.sample_style_reference(
                conditioning,
                source_latents,
                latent,
                seed,
                denoise.steps,
                denoise.sampler,
                denoise.scheduler,
                source_cache_key=request.reference_keys,
            )
        if cfg.conditioning == "identity":
            return self.sample_edit(
                conditioning,
                source_latents,
                latent,
                seed,
                denoise.steps,
                denoise.cfg,
                denoise.sampler,
                denoise.scheduler,
                negative_cond=negative,
                subject_boost=cfg.edit_subject_boost,
                scene_boost=cfg.edit_scene_boost,
                subject_boost_mask=subject_boost_mask,
                prompt_adherence_strength=cfg.prompt_adherence_strength,
                prompt_adherence_text_scale=cfg.prompt_adherence_text_scale,
                source_cache_key=(request.reference_keys, width, height),
                negative_guidance_strength=cfg.negative_guidance_strength,
                negative_guidance_steps=cfg.negative_guidance_steps,
            )
        return self.sample(
            conditioning, latent, seed, denoise.steps, denoise.cfg,
            denoise.sampler, denoise.scheduler,
            latent_is_empty=True,
            prompt_adherence_strength=cfg.prompt_adherence_strength,
            prompt_adherence_text_scale=cfg.prompt_adherence_text_scale,
            negative_cond=negative,
            negative_guidance_strength=cfg.negative_guidance_strength,
            negative_guidance_steps=cfg.negative_guidance_steps,
            runtime_adapter_windows=runtime_adapter_windows(request.plan),
        )

    @staticmethod
    def empty_latent(width: int, height: int, batch_size: int = 1) -> Tensor:
        """Create an empty latent batch."""
        scale = DESCRIPTOR.latent_downsample
        return torch.zeros(
            [batch_size, DESCRIPTOR.latent_channels, height // scale, width // scale], dtype=torch.float32,
        )

    @torch.no_grad()
    def vae_encode(self, image: Tensor) -> Tensor:
        """Encode BHWC pixels in ``[0, 1]`` to ``(B, 16, h, w)`` latents."""
        pixels = image[:, :, :, :3]
        scale = DESCRIPTOR.latent_downsample
        h = (pixels.shape[1] // scale) * scale
        w = (pixels.shape[2] // scale) * scale
        if h != pixels.shape[1] or w != pixels.shape[2]:
            y_off = (pixels.shape[1] % scale) // 2
            x_off = (pixels.shape[2] % scale) // 2
            pixels = pixels[:, y_off:y_off + h, x_off:x_off + w]
        x = pixels.movedim(-1, 1).unsqueeze(2).to(self.device, self.dtype)  # B,C,1,H,W
        x = x * 2.0 - 1.0
        latent = self.vae.encode(x)
        return latent.squeeze(2).float()

    @torch.no_grad()
    def decode_vae(self, latent: Tensor, *, degrid: bool = True) -> Tensor:
        """Decode ``(B, 16, h, w)`` latents to BHWC pixels in ``[0, 1]``.

        Items decode one at a time: VAE activation memory grows with the
        batch, its throughput does not (a 2048x2048 batch of four ran out of
        memory decoding together).
        """
        z = latent.to(self.device, self.dtype)
        if z.ndim == 4:
            z = z.unsqueeze(2)
        vae = self.decode_vae_model

        def finish(pixels: Tensor) -> Tensor:
            pixels = pixels.squeeze(2)
            return (suppress_vae_nyquist_grid(pixels) if degrid else pixels).movedim(1, -1)

        return vae_decode.decode_items(
            z, vae.decode, scale=DESCRIPTOR.latent_downsample, bytes_per_pixel=DESCRIPTOR.memory.decode_per_pixel,
            device=self.device, label="Krea 2", finish=finish,
        )

    def refine_frame(
        self, frame: Tensor, conditioning: Tensor, negative: Tensor | None, seed: int, settings: RefineSettings,
    ) -> Tensor:
        """Partially denoise one BHWC ``[0, 1]`` frame (RefineRuntime)."""
        samples = self.sample(
            conditioning,
            self.vae_encode(frame),
            seed=seed,
            steps=settings.steps,
            cfg=settings.cfg,
            sampler_name=settings.sampler,
            scheduler=settings.scheduler,
            denoise=settings.denoise,
            disable_pbar=True,
            latent_is_empty=False,
            negative_cond=negative,
            negative_guidance_strength=settings.negative_guidance_strength,
            negative_guidance_steps=settings.negative_guidance_steps,
        )
        return self.decode_vae(samples, degrid=settings.degrid)

    def _prepare_context(
        self,
        cond: Tensor,
        batch_size: int,
        prompt_adherence_strength: float,
        prompt_adherence_text_scale: float,
    ) -> Tensor:
        dit = self.dit
        version = tensor_version(cond)
        key = (
            id(cond),
            version,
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
            entry = self._cache("prepared_contexts").get(key)
            if entry is not None:
                return entry[1]
            stale = [
                old_key for old_key in self._cache("prepared_contexts")
                if old_key[0] == id(cond) and old_key[1] != version
            ]
            for old_key in stale:
                self._cache("prepared_contexts").pop(old_key)
            context = dit.prepare_context(
                cond.to(self.device, self.dtype),
                batch_size,
                prompt_adherence_strength,
                prompt_adherence_text_scale,
            )
            self._cache("prepared_contexts").put(key, (cond, context))
            return context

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
            freqs = self._cache("frequencies").get(key)
            if freqs is not None:
                return freqs
            return self._cache("frequencies").put(key, dit.prepare_frequencies(
                    latent.shape[0],
                    latent.shape[-2],
                    latent.shape[-1],
                    text_length,
                    latent.device,
                ))

    def _prepare_sigmas(
        self,
        scheduler: str,
        steps: int,
        denoise: float,
    ) -> Tensor:
        return self._cache("schedules").get_or_compute(
            (scheduler, steps, denoise),
            lambda: sampling.calculate_sigmas(self.model_sampling, scheduler, steps, denoise),
        )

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

    def _make_style_reference_denoiser(
        self,
        cond: Tensor,
        latent: Tensor,
        source_latents: list[Tensor],
        *,
        prepared_sources: edit.PreparedSources | None = None,
    ):
        context = self._prepare_context(cond, latent.shape[0], 0.0, 1.0)
        prepared = style_reference.prepare_style_reference(
            self.dit,
            source_latents,
            latent,
            context.shape[1],
            prepared_sources=prepared_sources,
        )

        def denoise(x: Tensor, sigma: Tensor) -> Tensor:
            return style_reference.style_reference_forward(
                self.dit,
                x.to(self.dtype),
                sigma.to(self.device).float(),
                context,
                prepared,
            ).float()

        return denoise

    @staticmethod
    def _guided_denoiser(positive, negative, cfg: float):
        def denoise(x: Tensor, sigma: Tensor) -> Tensor:
            negative_output = negative(x, sigma)
            positive_output = positive(x, sigma)
            return sampling.cfg_combine(positive_output, negative_output, cfg)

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
        if strength and (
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
        *,
        seed: int,
        steps: int,
        sampler_name: str,
        scheduler: str,
        denoise: float,
        disable_pbar: bool,
        latent_is_empty: bool,
        runtime_adapter_windows: tuple[RuntimeAdapterWindow, ...] = (),
    ) -> Tensor:
        full_sigmas = self._prepare_sigmas(scheduler, steps, denoise)
        # The sampler gets its own copy of the cached schedule.
        sigmas = full_sigmas.clone()
        if len(sigmas) <= 1:
            return latent

        windows_by_adapter: dict[
            str,
            list[tuple[float | None, float | None]],
        ] = {}
        for window in runtime_adapter_windows:
            if window.adapter_id not in self._runtime_adapter_gates:
                raise ValueError(
                    f"runtime adapter {window.adapter_id!r} is not loaded"
                )
            if not 0 <= window.start_step < window.end_step <= steps:
                raise ValueError(
                    f"runtime adapter {window.adapter_id!r} has invalid "
                    f"step window {window.start_step}:{window.end_step}"
                )
            high = (
                float(
                    (
                        full_sigmas[window.start_step - 1]
                        + full_sigmas[window.start_step]
                    )
                    / 2
                )
                if window.start_step
                else None
            )
            low = (
                float(
                    (
                        full_sigmas[window.end_step - 1]
                        + full_sigmas[window.end_step]
                    )
                    / 2
                )
                if window.end_step < steps
                else None
            )
            windows_by_adapter.setdefault(window.adapter_id, []).append(
                (high, low)
            )

        noise = sampling.prepare_noise(latent, seed).to(self.device)
        latent_image = latent.to(self.device)
        if not latent_is_empty:
            latent_image = krea2_vae.process_latent_in(latent_image)

        denoise = make_denoiser(latent_image)

        def gated_denoise(x: Tensor, sigma: Tensor) -> Tensor:
            sigma_value = sigma.flatten()[0]
            for adapter_id, gate in self._runtime_adapter_gates.items():
                active = torch.zeros(
                    (),
                    dtype=torch.bool,
                    device=sigma_value.device,
                )
                for high, low in windows_by_adapter.get(adapter_id, ()):
                    in_window = torch.ones_like(active)
                    if high is not None:
                        in_window.logical_and_(sigma_value <= high)
                    if low is not None:
                        in_window.logical_and_(sigma_value > low)
                    active.logical_or_(in_window)
                gate.copy_(active.to(dtype=gate.dtype, device=gate.device))
            return denoise(x, sigma)

        for gate in self._runtime_adapter_gates.values():
            gate.zero_()
        try:
            samples = sampling.sample(
                gated_denoise,
                noise,
                latent_image,
                sigmas,
                sampler_name,
                self.model_sampling,
                seed=seed,
                disable_pbar=disable_pbar,
            )
            return krea2_vae.process_latent_out(samples.float())
        finally:
            for gate in self._runtime_adapter_gates.values():
                gate.zero_()

    @torch.no_grad()
    def sample(
        self,
        cond: Tensor,
        latent: Tensor,
        seed: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
        *,
        latent_is_empty: bool,
        denoise: float = 1.0,
        disable_pbar: bool = False,
        prompt_adherence_strength: float = 0.0,
        prompt_adherence_text_scale: float = 1.0,
        negative_cond: Tensor | None = None,
        negative_guidance_strength: float = 0.0,
        negative_guidance_steps: int = 0,
        runtime_adapter_windows: tuple[RuntimeAdapterWindow, ...] = (),
    ) -> Tensor:
        """Sample a latent batch from ``latent`` (an empty latent for a
        render, an encoded image for a redraw). ``negative_guidance_steps``
        matters only with a ``negative_guidance_strength``."""
        self._validate_guidance_settings(
            cfg,
            negative_cond,
            negative_guidance_strength,
            negative_guidance_steps,
        )
        batch = latent.shape[0]

        def make_denoiser_for(item_cond: Tensor, item_negative: Tensor | None):
            def make_denoiser(latent_image: Tensor):
                positive = self._make_denoiser(
                    item_cond,
                    latent_image,
                    prompt_adherence_strength,
                    prompt_adherence_text_scale,
                )
                if cfg == 1.0 and not negative_guidance_strength:
                    return positive
                negative = self._make_denoiser(
                    item_negative,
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

            return make_denoiser

        # One image per sampling run: each runs the same compiled batch-1
        # graph as a single render, so it is bit-identical to one. Batched
        # sampling gained at most ~4% on an H100, where one image already
        # saturates the GPU.
        return sampling.per_item(batch, seed, lambda index, item_seed: self._run_sample(
            make_denoiser_for(
                sampling.batch_item(cond, index, batch), sampling.batch_item(negative_cond, index, batch),
            ),
            latent[index : index + 1], seed=item_seed, steps=steps, sampler_name=sampler_name,
            scheduler=scheduler, denoise=denoise, disable_pbar=disable_pbar,
            latent_is_empty=latent_is_empty, runtime_adapter_windows=runtime_adapter_windows,
        ))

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
        target = self.empty_latent(width, height)
        return list(self._remembered(
            "edit_sources", (reference_keys, width, height), reference_keys is not None,
            lambda: self._encode_sources(
                edit.fit_reference_pixels(reference, target.shape[-2], target.shape[-1])
                for reference in references
            ),
        ))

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
    def prepare_style_reference_sources(
        self,
        references: list[Tensor],
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> list[Tensor]:
        """Area-fit and VAE-encode references for an Ostris style LoRA."""
        if not 1 <= len(references) <= 2:
            raise ValueError("style reference requires one or two images")
        return list(self._remembered(
            "edit_sources", ("style-reference", reference_keys), reference_keys is not None,
            lambda: self._encode_sources(
                image_ops.fit_area_pixels(
                    reference, style_reference.REFERENCE_MAX_PIXELS, style_reference.REFERENCE_SNAP,
                )
                for reference in references
            ),
        ))

    @torch.no_grad()
    def sample_edit(
        self,
        cond: Tensor,
        source_latents: list[Tensor],
        latent: Tensor,
        seed: int,
        steps: int,
        cfg: float,
        sampler_name: str,
        scheduler: str,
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
        negative_guidance_steps: int = 0,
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
            prepared_sources = self._remembered(
                "projected_sources", projected_key, source_cache_key is not None,
                lambda: edit.project_edit_sources(self.dit, source_latents, latent_image),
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
            make_denoiser, latent, seed=seed, steps=steps, sampler_name=sampler_name,
            scheduler=scheduler, denoise=1.0, disable_pbar=disable_pbar, latent_is_empty=True,
        )

    @torch.no_grad()
    def sample_style_reference(
        self,
        cond: Tensor,
        source_latents: list[Tensor],
        latent: Tensor,
        seed: int,
        steps: int,
        sampler_name: str,
        scheduler: str,
        *,
        disable_pbar: bool = False,
        source_cache_key: tuple | None = None,
    ) -> Tensor:
        """Sample with the protocol expected by the Ostris style-reference LoRA."""

        def make_denoiser(latent_image: Tensor):
            projected_key = (
                "style-reference",
                source_cache_key,
                tuple(latent_image.shape),
                str(latent_image.device),
            )
            prepared_sources = self._remembered(
                "projected_sources", projected_key, source_cache_key is not None,
                lambda: edit.project_edit_sources(self.dit, source_latents, latent_image),
            )
            return self._make_style_reference_denoiser(
                cond,
                latent_image,
                source_latents,
                prepared_sources=prepared_sources,
            )

        return self._run_sample(
            make_denoiser, latent, seed=seed, steps=steps, sampler_name=sampler_name,
            scheduler=scheduler, denoise=1.0, disable_pbar=disable_pbar, latent_is_empty=True,
        )
