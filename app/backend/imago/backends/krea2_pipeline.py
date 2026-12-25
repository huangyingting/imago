"""Krea 2 diffusion pipeline: LoRAs, text conditioning, sampling, and VAE."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any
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
from ..components import COMPONENTS, Component, ComponentCache, model_part
from ..models.text_encoder import qwen3vl_component
from .base import BackendDescriptor, model_grad_mode
from .component_backend import BackendRuntime
from .configuration import dit_component, vae_component
from .render_planning import GuidancePlan, RuntimeAdapterWindow, adapter_windows
from .krea2_contract import DESCRIPTOR, IDENTITY_EDIT_SYSTEM_PROMPT, PROMPT_SYSTEM, SHIFT
from ..lru import LruCache

if TYPE_CHECKING:
    # Imported where used: the encoder module loads transformers.
    from ..models.text_encoder import Qwen3VLTextEncoder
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
    dit: Path
    text_encoder: Path
    vae: Path
    #: The VAE that decodes renders: ``vae`` unless the plan names another.
    decode_vae: Path
    #: Static LoRAs, merged for good: file and strength.
    loras: tuple[tuple[Path, float], ...]
    #: Runtime LoRAs behind gates: adapter ID, file and strength.
    runtime_loras: tuple[tuple[str, Path, float], ...]
    device: str
    dtype: torch.dtype
    acceleration_mode: str = "standard"
    fp8_backend: str = "auto"
    int8_backend: str = "auto"
    compile_blocks: bool = True
    optimize_dit: bool = True
    #: The depth ControlNet-LoRA file and strength the DiT carries, gated
    #: like a runtime LoRA, for the depth-controlled strategies; part of its
    #: identity, like ``loras``.
    depth_control: tuple[Path, float] | None = None


def _components(owner: str, config: Krea2Models) -> dict[str, Component]:
    adapters = tuple(path for path, _strength in config.loras) + tuple(
        path for _adapter, path, _strength in config.runtime_loras
    )
    return {
        # Runtime adapter gates are buffers, which a kept copy always refreshes.
        "dit": dit_component(
            owner, config, *adapters, *((config.depth_control[0],) if config.depth_control else ()),
            options=(config.loras, config.runtime_loras, config.compile_blocks, config.optimize_dit,
                     config.depth_control),
        ),
        "text_encoder": qwen3vl_component(owner, config),
        "vae": vae_component(owner, config),
    }


#: The runtime adapters open while no gated window is: none.
CLOSED_GATES: frozenset[str] = frozenset()


def gate_sets(windows: tuple[RuntimeAdapterWindow, ...], steps: int) -> tuple[frozenset[str], ...]:
    """The distinct sets of runtime adapters ``windows`` open over ``steps``
    sampling steps, in step order: every gate state sampling passes through
    (:func:`imago.sampling.gated_adapters`)."""
    states = dict.fromkeys(
        frozenset(window.adapter_id for window in windows if window.start_step <= step < window.end_step)
        for step in range(steps)
    )
    return tuple(states) or (CLOSED_GATES,)


#: Caches derived from model parts: the parts they depend on, how many
#: entries and how many tensor bytes they keep. Encoded reference latents
#: live in the shared reference cache (``reference_cache``).
_DERIVED_CACHES: dict[str, tuple[tuple[str, ...], int, int]] = {
    "grounded": (("text_encoder",), 8, 256 * 1024**2),
    "prepared_contexts": (("dit", "text_encoder"), 8, 256 * 1024**2),
    "frequencies": (("dit",), 4, 64 * 1024**2),
    # DiT-projected source tokens: about 96 MiB per 2 MP source.
    "projected_sources": (("dit", "vae"), 4, 1024**3),
}


def _plain_forward(
    dit: SingleStreamDiT, x: Tensor, timesteps: Tensor, context: Tensor, frequencies: Tensor,
) -> Tensor:
    """The DiT over a prepared text context and its RoPE ``frequencies``."""
    if context.shape[0] not in (1, x.shape[0]):
        raise ValueError(f"conditioning batch {context.shape[0]} cannot drive latent batch {x.shape[0]}")
    return dit(x, timesteps, context, context_is_prepared=True, freqs=frequencies)


class Krea2Pipeline(BackendRuntime):
    """Own the lazily loaded models and expose generation operations."""

    def __init__(
        self,
        config: Krea2Models,
        components: ComponentCache = COMPONENTS,
        descriptor: BackendDescriptor = DESCRIPTOR,
    ):
        super().__init__(config, components, descriptor)
        self.dtype = self.models.dtype
        self.model_sampling = sampling.FlowModelSampling(shift=SHIFT)
        self.components = _components(self.owner, self.models)
        self.declare_decode_vae(self.models.decode_vae)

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
            self.models.dit,
            self.device,
            self.dtype,
            self.models.fp8_backend,
            self.models.int8_backend,
        )

        # Static adapters merge for good; runtime ones answer to a gate the
        # sampler opens for their step window.
        runtime_adapter_gates: dict[str, Tensor] = {}
        adapters = [(None, path, strength) for path, strength in self.models.loras]
        for adapter_id, path, strength in (*adapters, *self.models.runtime_loras):
            gate = None
            if adapter_id is not None:
                if adapter_id in runtime_adapter_gates:
                    raise ValueError(f"runtime adapter ID {adapter_id!r} is duplicated")
                gate = runtime_adapter_gates[adapter_id] = torch.zeros((), device=self.device, dtype=self.dtype)
            lora_name = path.name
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
                install_depth_control(dit, str(control_path), control_strength, gate),
                persistent=False,
            )
            runtime_adapter_gates[DEPTH_CONTROL_ADAPTER] = gate
        if self.models.optimize_dit:
            with performance.PERFORMANCE.measure(
                "model_load", "krea2:optimize", model=self.models.dit.name
            ):
                dit.optimize_for_inference(int8_turbo=self.models.acceleration_mode == "turbo")
        if self.models.compile_blocks:
            with performance.PERFORMANCE.measure("model_load", "krea2:compile", model=self.models.dit.name):
                accel.compile_repeated_blocks(dit.blocks)
        return dit, runtime_adapter_gates

    @model_part
    def vae(self) -> WanVAE:
        return self.load_vae(self.models.vae)

    def load_vae(self, path: Path) -> WanVAE:
        return krea2_loading.load_vae(path, self.device, self.dtype)

    @model_part
    def text_encoder(self):
        return krea2_loading.load_text_encoder(
            self.models.text_encoder,
            self.device,
            self.dtype,
            self.models.fp8_backend,
            self.models.int8_backend,
        )

    def _cache(self, name: str) -> LruCache:
        roles, entries, max_bytes = _DERIVED_CACHES[name]
        return self.role_cache(roles, name, max_entries=entries, max_bytes=max_bytes)

    # --- conditioning and latent operations -----------------------------------
    def encode_prompt(self, prompt: str) -> Tensor:
        """Encode text; cached conditioning is read-only."""
        return self.prompt_cache().get_or_compute(
            prompt, lambda: krea2_conditioning.encode(self.text_encoder, prompt),
        )

    def encode_negative(self, prompt: str) -> Tensor:
        """Encode CFG negative text with ``(concept:weight)`` syntax."""
        return self.prompt_cache("weighted_prompts").get_or_compute(
            prompt, lambda: krea2_conditioning.encode(self.text_encoder, prompt, weighted=True),
        )

    def _encode_source(self, image: Tensor) -> Tensor:
        """VAE-encode a fitted reference image into a model-space latent."""
        return self.encode_vae(image).to(self.dtype)

    def encode_grounded(
        self,
        prompt: str,
        references: list[Tensor],
        grounding_px: int = 768,
        system_prompt: str = "",
        *,
        weighted: bool = False,
        reference_keys: tuple[str, ...] | None = None,
    ) -> Tensor:
        """Encode an edit instruction with its Qwen3-VL image references
        (``weighted`` reads a negative's ``(concept:weight)`` syntax),
        remembered when the references have content keys."""
        return self.remembered(
            self._cache("grounded"),
            (weighted, prompt, grounding_px, system_prompt, reference_keys) if reference_keys is not None else None,
            lambda: encode_grounded(
                self.text_encoder,
                prompt,
                references,
                grounding_px,
                system_prompt,
                weighted=weighted,
                reference_keys=reference_keys,
            ),
        )

    def encode_style_references(
        self,
        prompt: str,
        references: list[Tensor],
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> Tensor:
        """Encode the prompt and references for an Ostris style LoRA."""
        return self.remembered(
            self._cache("grounded"),
            ("style-reference", prompt, reference_keys) if reference_keys is not None else None,
            lambda: encode_style_references(
                self.text_encoder,
                prompt,
                references,
                reference_keys=reference_keys,
            ),
        )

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
        latent = self.empty_latent(width, height, request.plan.intent.batch_size)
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
                denoise.guidance,
                denoise.sampler,
                denoise.scheduler,
                negative_cond=negative,
                subject_boost=cfg.setting("edit_subject_boost"),
                scene_boost=cfg.setting("edit_scene_boost"),
                subject_boost_mask=subject_boost_mask,
                prompt_adherence_strength=cfg.prompt_adherence_strength,
                prompt_adherence_text_scale=cfg.prompt_adherence_text_scale,
                source_cache_key=(request.reference_keys, width, height),
            )
        return self.sample(
            conditioning, latent, seed, denoise.steps, denoise.guidance,
            denoise.sampler, denoise.scheduler,
            prompt_adherence_strength=cfg.prompt_adherence_strength,
            prompt_adherence_text_scale=cfg.prompt_adherence_text_scale,
            negative_cond=negative,
            runtime_adapter_windows=adapter_windows(request.plan.render.denoise),
        )

    @staticmethod
    def empty_latent(width: int, height: int, batch_size: int = 1) -> Tensor:
        """Create an empty latent batch."""
        scale = DESCRIPTOR.latent_downsample
        return torch.zeros(
            [batch_size, DESCRIPTOR.latent_channels, height // scale, width // scale], dtype=torch.float32,
        )

    @model_grad_mode()
    def encode_vae(self, image: Tensor) -> Tensor:
        """Encode BHWC pixels in ``[0, 1]`` to ``(B, 16, h, w)`` latents in
        the normalized space sampling runs in."""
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
        return krea2_vae.process_latent_in(latent.squeeze(2).float())

    @model_grad_mode()
    def decode_vae(self, latent: Tensor, *, degrid: bool = True) -> Tensor:
        """Decode ``(B, 16, h, w)`` sampling-space latents to BHWC pixels in ``[0, 1]``.

        Items decode one at a time: VAE activation memory grows with the
        batch, its throughput does not (a 2048x2048 batch of four ran out of
        memory decoding together).
        """
        z = krea2_vae.process_latent_out(latent.float()).to(self.device, self.dtype)
        if z.ndim == 4:
            z = z.unsqueeze(2)
        vae = self.decode_vae_model

        def finish(pixels: Tensor) -> Tensor:
            pixels = pixels.squeeze(2)
            return (suppress_vae_nyquist_grid(pixels) if degrid else pixels).movedim(1, -1)

        return vae_decode.decode_items(
            z, vae.decode, scale=self.descriptor.latent_downsample, finish=finish, **self.decode_budget,
        )

    @property
    def refine_sampler(self) -> Callable[..., Tensor]:
        """A refined frame samples with :meth:`sample` from its latent."""
        return self._sample_frame

    def _sample_frame(
        self, conditioning: Tensor, *, seed: int, negative: Tensor | None, width: int, height: int, steps: int,
        guidance: GuidancePlan, sampler_name: str, scheduler: str, batch_size: int, init_latent: Tensor,
        denoise: float,
    ) -> Tensor:
        """:meth:`sample` from a refined frame's latent, called the way
        every runtime's ``sample_latent`` is (its size is the latent's)."""
        del width, height, batch_size
        return self.sample(
            conditioning, init_latent, seed=seed, steps=steps, guidance=guidance, sampler_name=sampler_name,
            scheduler=scheduler, denoise=denoise, negative_cond=negative,
        )

    def _prepare_context(
        self,
        cond: Tensor,
        batch_size: int,
        prompt_adherence_strength: float,
        prompt_adherence_text_scale: float,
        open_gates: frozenset[str] = CLOSED_GATES,
    ) -> Tensor:
        """The DiT's prepared text context of ``cond`` with the runtime
        adapters ``open_gates`` names open and every other one closed: a
        gated adapter's text-fusion weights act on the context it prepares
        for the steps it is open in."""
        dit = self.dit
        # Keyed by the (read-only) conditioning: the tensor it views and where
        # (a batch item's slice is a new view of its batch every time), which
        # the entry keeps alive so its id is not reused while remembered.
        base = cond if cond._base is None else cond._base
        key = (
            id(base), cond.storage_offset(), tuple(cond.shape), cond.stride(),
            batch_size, prompt_adherence_strength, prompt_adherence_text_scale, open_gates,
        )

        def prepare() -> tuple[Tensor, Tensor]:
            with self._gates_open(open_gates):
                return base, dit.prepare_context(
                    cond.to(self.device, self.dtype),
                    batch_size,
                    prompt_adherence_strength,
                    prompt_adherence_text_scale,
                )

        _, context = self._cache("prepared_contexts").get_or_compute(key, prepare)
        return context

    @contextmanager
    def _gates_open(self, open_gates: frozenset[str]) -> Iterator[None]:
        """Every runtime adapter gate open exactly when ``open_gates`` names
        it, and back as it was afterwards."""
        gates = self._runtime_adapter_gates
        unknown = sorted(open_gates - gates.keys())
        if unknown:
            raise ValueError(f"runtime adapter {unknown[0]!r} is not loaded")
        saved = {adapter_id: gate.clone() for adapter_id, gate in gates.items()}
        try:
            for adapter_id, gate in gates.items():
                gate.fill_(1.0 if adapter_id in open_gates else 0.0)
            yield
        finally:
            for adapter_id, gate in gates.items():
                gate.copy_(saved[adapter_id])

    def _gated_context(
        self, contexts: list[Tensor], states: tuple[frozenset[str], ...],
    ) -> Callable[[], Tensor]:
        """The context of the gate state a denoiser call runs in: one of
        ``contexts``, prepared for each of the ``states`` sampling passes
        through, chosen on the device from the gates sampling wrote for the
        call, so no step waits on the host."""
        if len(contexts) == 1:
            context = contexts[0]
            return lambda: context
        gates = self._runtime_adapter_gates
        adapters = sorted(set().union(*states))

        def select() -> Tensor:
            opened = {adapter_id: gates[adapter_id] > 0 for adapter_id in adapters}
            context = contexts[0]
            for candidate, state in zip(contexts[1:], states[1:]):
                matches = [opened[adapter_id] if adapter_id in state else ~opened[adapter_id] for adapter_id in adapters]
                context = torch.where(torch.stack(matches).all(), candidate, context)
            return context

        return select

    def _prepare_frequencies(self, latent: Tensor, text_length: int) -> Tensor:
        dit = self.dit
        key = (
            latent.shape[0],
            latent.shape[-2],
            latent.shape[-1],
            text_length,
            str(latent.device),
        )
        return self._cache("frequencies").get_or_compute(key, lambda: dit.prepare_frequencies(
            latent.shape[0],
            latent.shape[-2],
            latent.shape[-1],
            text_length,
            latent.device,
        ))

    def _make_denoiser(
        self,
        cond: Tensor,
        latent: Tensor,
        layout: Callable[[int], Any],
        forward: Callable[..., Tensor],
        adherence: tuple[float, float] = (0.0, 1.0),
        states: tuple[frozenset[str], ...] = (CLOSED_GATES,),
    ) -> sampling.Denoiser:
        """The denoiser of one conditioning: ``forward(dit, x, timesteps,
        context, layout)`` over its prepared text context (``adherence``:
        prompt adherence strength and text scale) for the gate state of the
        call (one of ``states``), and the ``layout`` of that context's length."""
        dit = self.dit
        contexts = [self._prepare_context(cond, latent.shape[0], *adherence, open_gates=state) for state in states]
        prepared = layout(contexts[0].shape[1])
        context = self._gated_context(contexts, states)

        def denoise(x: Tensor, sigma: Tensor) -> Tensor:
            return forward(dit, x.to(self.dtype), sigma.to(self.device).float(), context(), prepared).float()

        return denoise

    def _guided(
        self,
        cond: Tensor,
        negative: Tensor | None,
        guidance: GuidancePlan,
        sigmas: Tensor,
        index: int,
        latent: Tensor,
        *,
        batch: int,
        layout: Callable[[int], Any],
        forward: Callable[..., Tensor],
        adherence: tuple[float, float] = (0.0, 1.0),
        states: tuple[frozenset[str], ...] = (CLOSED_GATES,),
    ) -> sampling.Denoiser:
        """Batch item ``index``'s denoiser (:meth:`_make_denoiser`): its
        positive conditioning and, when ``guidance`` reads it, its negative.
        The layout depends only on the text length, so the two share it when
        their contexts are equally long."""
        layouts: dict[int, Any] = {}

        def shared_layout(text_length: int) -> Any:
            if text_length not in layouts:
                layouts[text_length] = layout(text_length)
            return layouts[text_length]

        item_negative = sampling.batch_item(negative, index, batch)
        return sampling.guided(
            self._make_denoiser(sampling.batch_item(cond, index, batch), latent, shared_layout, forward, adherence, states),
            self._make_denoiser(item_negative, latent, shared_layout, forward, adherence, states)
            if guidance.uses_negative and item_negative is not None
            else None,
            guidance,
            sigmas,
        )

    def _projected_sources(
        self, tag: tuple, source_cache_key: tuple | None, source_latents: list[Tensor], latent: Tensor,
    ) -> edit.PreparedSources:
        """``source_latents`` projected by the DiT for ``latent``, remembered
        under ``tag`` when the sources have a content key."""
        return self.remembered(
            self._cache("projected_sources"),
            (*tag, source_cache_key, tuple(latent.shape), str(latent.device)) if source_cache_key is not None else None,
            lambda: edit.project_edit_sources(self.dit, source_latents, latent),
        )

    def _run_sample(
        self,
        make_denoiser: Callable[[int, Tensor, Tensor, tuple[frozenset[str], ...]], sampling.Denoiser],
        latent: Tensor,
        *,
        seed: int,
        steps: int,
        sampler_name: str,
        scheduler: str,
        denoise: float,
        runtime_adapter_windows: tuple[RuntimeAdapterWindow, ...] = (),
    ) -> Tensor:
        """Sample each item of ``latent`` in its own run from its own seed
        (:func:`sampling.sample_items`) with the denoiser
        ``make_denoiser(index, latent_image, sigmas, states)`` builds for the
        gate ``states`` (:func:`gate_sets`) its runtime adapters' step windows
        pass through, each adapter open only in its windows."""
        sigmas = sampling.calculate_sigmas(self.model_sampling, scheduler, steps, denoise)
        states = gate_sets(runtime_adapter_windows, len(sigmas) - 1)

        @contextmanager
        def denoiser(index: int, latent_image: Tensor) -> Iterator[sampling.Denoiser]:
            with sampling.gated_adapters(
                make_denoiser(index, latent_image, sigmas, states), self._runtime_adapter_gates,
                runtime_adapter_windows, sigmas,
            ) as gated:
                yield gated

        # One image per sampling run: each runs the same compiled batch-1
        # graph as a single render, so it is bit-identical to one. Batched
        # sampling gained at most ~4% on an H100, where one image already
        # saturates the GPU.
        return sampling.sample_items(
            latent.shape[0], seed, (1, *latent.shape[1:]), device=self.device, sigmas=sigmas,
            sampler_name=sampler_name, model_sampling=self.model_sampling, denoiser=denoiser, init_latent=latent,
        )

    @model_grad_mode()
    def sample(
        self,
        cond: Tensor,
        latent: Tensor,
        seed: int,
        steps: int,
        guidance: GuidancePlan,
        sampler_name: str,
        scheduler: str,
        *,
        denoise: float = 1.0,
        prompt_adherence_strength: float = 0.0,
        prompt_adherence_text_scale: float = 1.0,
        negative_cond: Tensor | None = None,
        runtime_adapter_windows: tuple[RuntimeAdapterWindow, ...] = (),
    ) -> Tensor:
        """Sample a latent batch from ``latent`` (an empty latent for a
        render, an encoded image for a redraw) with ``guidance``."""
        batch = latent.shape[0]

        def make_denoiser(
            index: int, latent_image: Tensor, sigmas: Tensor, states: tuple[frozenset[str], ...] = (CLOSED_GATES,),
        ) -> sampling.Denoiser:
            return self._guided(
                cond, negative_cond, guidance, sigmas, index, latent_image, batch=batch,
                layout=lambda text_length: self._prepare_frequencies(latent_image, text_length),
                forward=_plain_forward,
                adherence=(prompt_adherence_strength, prompt_adherence_text_scale),
                states=states,
            )

        return self._run_sample(
            make_denoiser, latent, seed=seed, steps=steps, sampler_name=sampler_name,
            scheduler=scheduler, denoise=denoise, runtime_adapter_windows=runtime_adapter_windows,
        )

    @model_grad_mode()
    def prepare_edit_sources(
        self,
        references: list[Tensor],
        width: int,
        height: int,
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> list[Tensor]:
        """Pixel-fit and VAE-encode clean reference latents before sampling."""
        scale = DESCRIPTOR.latent_downsample
        return self.encode_references(
            references, reference_keys,
            lambda reference: self._encode_source(
                edit.fit_reference_pixels(reference, height // scale, width // scale),
            ),
            tag=(width, height),
        )

    def prepare_edit_mask(
        self,
        mask: Tensor,
        reference: Tensor,
        width: int,
        height: int,
    ) -> Tensor:
        """Apply the subject reference's pixel geometry to its fidelity mask."""
        scale = DESCRIPTOR.latent_downsample
        return edit.fit_reference_mask(mask, reference, height // scale, width // scale)

    @model_grad_mode()
    def prepare_style_reference_sources(
        self,
        references: list[Tensor],
        *,
        reference_keys: tuple[str, ...] | None = None,
    ) -> list[Tensor]:
        """Area-fit and VAE-encode references for an Ostris style LoRA."""
        if not 1 <= len(references) <= 2:
            raise ValueError("style reference requires one or two images")
        return self.encode_references(
            references, reference_keys,
            lambda reference: self._encode_source(image_ops.fit_area_pixels(
                reference, style_reference.REFERENCE_MAX_PIXELS, style_reference.REFERENCE_SNAP,
            )),
            tag="style-reference",
        )

    @model_grad_mode()
    def sample_edit(
        self,
        cond: Tensor,
        source_latents: list[Tensor],
        latent: Tensor,
        seed: int,
        steps: int,
        guidance: GuidancePlan,
        sampler_name: str,
        scheduler: str,
        *,
        negative_cond: Tensor | None = None,
        subject_boost: float = 1.0,
        scene_boost: float = 1.0,
        subject_boost_mask: Tensor | None = None,
        prompt_adherence_strength: float = 0.0,
        prompt_adherence_text_scale: float = 1.0,
        source_cache_key: tuple | None = None,
    ) -> Tensor:
        """Sample a Krea2 in-context edit from clean source references, one
        image per run like every render (``sampling.sample_items``)."""

        batch = latent.shape[0]

        def make_denoiser(
            index: int, latent_image: Tensor, sigmas: Tensor, states: tuple[frozenset[str], ...] = (CLOSED_GATES,),
        ) -> sampling.Denoiser:
            sources = self._projected_sources((), source_cache_key, source_latents, latent_image)
            return self._guided(
                cond, negative_cond, guidance, sigmas, index, latent_image, batch=batch,
                layout=lambda text_length: edit.prepare_edit(
                    self.dit, source_latents, latent_image, text_length,
                    subject_boost=subject_boost, scene_boost=scene_boost,
                    subject_boost_mask=subject_boost_mask, prepared_sources=sources,
                ),
                forward=edit.edit_forward,
                adherence=(prompt_adherence_strength, prompt_adherence_text_scale),
                states=states,
            )

        return self._run_sample(
            make_denoiser, latent, seed=seed, steps=steps, sampler_name=sampler_name,
            scheduler=scheduler, denoise=1.0,
        )

    @model_grad_mode()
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
        source_cache_key: tuple | None = None,
    ) -> Tensor:
        """Sample with the protocol expected by the Ostris style-reference LoRA."""

        batch = latent.shape[0]

        def make_denoiser(
            index: int, latent_image: Tensor, sigmas: Tensor, states: tuple[frozenset[str], ...] = (CLOSED_GATES,),
        ) -> sampling.Denoiser:
            sources = self._projected_sources(("style-reference",), source_cache_key, source_latents, latent_image)
            return self._guided(
                cond, None, GuidancePlan(), sigmas, index, latent_image, batch=batch,
                layout=lambda text_length: style_reference.prepare_style_reference(
                    self.dit, source_latents, latent_image, text_length, prepared_sources=sources,
                ),
                forward=style_reference.style_reference_forward,
                states=states,
            )

        return self._run_sample(
            make_denoiser, latent, seed=seed, steps=steps, sampler_name=sampler_name,
            scheduler=scheduler, denoise=1.0,
        )
