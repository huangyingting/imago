"""Krea 2 backend: Qwen3-VL conditioning, single-stream DiT, Wan/Qwen VAE."""

from __future__ import annotations

import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from torch import Tensor

from .. import depth_estimation, enhancers, loaders, memory_admission, performance
from . import krea2_relay
from . import krea2_loading
from ..components import COMPONENTS, ComponentCache, RuntimeCache
from .krea2_pipeline import Krea2Models, Krea2Pipeline, RuntimeAdapterWindow
from ..planning import resolve_execution_plan
from ..residency import MemoryReservation
from .base import MultipassRender, RedrawRequest, RenderRequest, StageTimer, prefetch
from .configuration import RuntimeEnvironment
from .krea2_contract import DESCRIPTOR, IDENTITY, STRUCTURE, STYLE, bundled_asset

if TYPE_CHECKING:
    from ..planning import ExecutionPlan

BACKEND_ID = "krea2"

# The Krea 2 pipeline is this backend's ModelRuntime.
Krea2Runtime = Krea2Pipeline


def model_config(cfg: Any, plan: ExecutionPlan | None = None) -> Krea2Models:
    """Project a plan's foundation onto the Krea 2 model bundle key."""
    resolved = plan or resolve_execution_plan(cfg)
    foundation = resolved.render.foundation
    return Krea2Models(
        model_root=cfg.model_root,
        dit_model_name=foundation.model,
        text_encoder_model_name=foundation.text_encoder,
        vae_name=foundation.vae,
        decode_vae_name=foundation.decode_vae,
        loras=tuple(
            (adapter.model, adapter.strength)
            for adapter in foundation.static_adapters
        ),
        runtime_loras=tuple(
            (adapter.adapter_id, adapter.model, adapter.strength)
            for adapter in foundation.runtime_adapters
        ),
        device=cfg.device,
        dtype=cfg.dtype,
        fp8_backend=cfg.fp8_backend,
        int8_backend=cfg.int8_backend,
        acceleration_mode=foundation.acceleration_mode,
    )


def runtime_adapter_windows(
    plan: ExecutionPlan,
) -> tuple[RuntimeAdapterWindow, ...]:
    return tuple(
        RuntimeAdapterWindow(adapter_id, phase.start_step, phase.end_step)
        for phase in plan.render.denoise.phases
        for adapter_id in phase.active_runtime_adapters
    )


@dataclass
class Krea2RenderSession:
    """Encoded Krea 2 conditioning plus prepared reference latents."""

    runtime: Any
    request: RenderRequest
    conditioning: Any
    negative_conditioning: Any
    rendered_prompt: str
    source_latents: list[Tensor] | None = None
    subject_boost_mask: Tensor | None = None

    def decode(self, latent: Tensor) -> Tensor:
        if not self.request.inputs.vae_degrid:
            return self.runtime.vae_decode(latent, degrid=False)
        return self.runtime.vae_decode(latent)

    def sample(self, seed: int) -> Tensor:
        return self.decode(self.sample_latent(seed))

    def sample_latent(self, seed: int) -> Tensor:
        pipe = self.runtime
        request = self.request
        cfg = request.inputs
        width, height = request.width, request.height
        latent = pipe.empty_latent(width, height, cfg.batch_size)
        if cfg.conditioning == "style-reference":
            samples = pipe.sample_style_reference(
                self.conditioning,
                self.source_latents,
                latent,
                seed,
                cfg.steps,
                cfg.sampler,
                cfg.scheduler,
                source_cache_key=request.reference_keys,
            )
        elif cfg.conditioning == "identity":
            samples = pipe.sample_edit(
                self.conditioning,
                self.source_latents,
                latent,
                seed,
                cfg.steps,
                cfg.guidance_scale,
                cfg.sampler,
                cfg.scheduler,
                negative_cond=self.negative_conditioning,
                subject_boost=cfg.edit_subject_boost,
                scene_boost=cfg.edit_scene_boost,
                subject_boost_mask=self.subject_boost_mask,
                prompt_adherence_strength=cfg.prompt_adherence_strength,
                prompt_adherence_text_scale=cfg.prompt_adherence_text_scale,
                source_cache_key=(request.reference_keys, width, height),
                negative_guidance_strength=cfg.negative_guidance_strength,
                negative_guidance_steps=cfg.negative_guidance_steps,
            )
        else:
            samples = pipe.sample(
                self.conditioning, latent, seed, cfg.steps, cfg.guidance_scale,
                cfg.sampler, cfg.scheduler,
                latent_is_empty=True,
                prompt_adherence_strength=cfg.prompt_adherence_strength,
                prompt_adherence_text_scale=cfg.prompt_adherence_text_scale,
                negative_cond=self.negative_conditioning,
                negative_guidance_strength=cfg.negative_guidance_strength,
                negative_guidance_steps=cfg.negative_guidance_steps,
                runtime_adapter_windows=runtime_adapter_windows(request.plan),
            )
        return samples


class Krea2Backend:
    """The Krea 2 runtime keeps one primary pipeline bundle resident."""

    descriptor = DESCRIPTOR

    def __init__(self, components: ComponentCache = COMPONENTS) -> None:
        self.components = components
        self.runtimes = RuntimeCache(lambda models: Krea2Pipeline(models, components=components))

    @staticmethod
    def validate_assets(model_root: str, bundle: Any) -> None:
        krea2_loading.require_krea2_model(bundle.component("dit").name, model_root)

    @staticmethod
    def validate_lora(
        name: str,
        model_root: str,
        *,
        model_path: str | Path | None = None,
    ) -> Path:
        return Path(krea2_loading.require_krea2_lora(name, model_root, model_path=model_path))

    @staticmethod
    def installed_models(model_root: str) -> list[str]:
        return krea2_loading.available_krea2_models(model_root)

    @staticmethod
    def generation_metadata(cfg: Any, plan: ExecutionPlan | None = None) -> dict[str, Any]:
        """Krea 2's details of the selected reference mode: grounding,
        boosts, depth control and the adapters it adds."""
        from ..metadata import _model_id
        from ..models.text_encoder import IDENTITY_EDIT_SYSTEM_PROMPT

        details: dict[str, Any] = {}
        if cfg.visual_relay_mode != "off":
            details["visual_relay"] = {
                "control_model": _model_id(bundled_asset("depth_control")),
                "depth_model": _model_id(bundled_asset("depth_estimator")),
                "identity_adapter": (
                    {"name": _model_id(bundled_asset("identity")), "strength": 1.0}
                    if cfg.visual_relay_mode == "fidelity" else None
                ),
            }
        if cfg.reference_mode == IDENTITY.id:
            details["identity"] = {
                "adapter": {"name": _model_id(bundled_asset("identity")), "strength": 1.0},
                "grounding_px": cfg.edit_grounding_px,
                "prompt_prefix": cfg.edit_prompt_prefix,
                "system_prompt": cfg.edit_system_prompt.strip() or IDENTITY_EDIT_SYSTEM_PROMPT,
                "system_prompt_source": None if cfg.edit_system_prompt.strip() else "imago",
                "subject_boost": cfg.edit_subject_boost,
                "scene_boost": cfg.edit_scene_boost,
            }
        elif cfg.reference_mode == STYLE.id:
            details["style_reference"] = {
                "protocol": "ostris-krea2-style-reference",
                "adapter": {"name": _model_id(bundled_asset("style_reference")), "strength": 1.0},
            }
        elif cfg.reference_mode == STRUCTURE.id:
            fidelity = cfg.reference_variant == "fidelity"
            details["structure_control"] = {
                "type": "depth",
                "control_model": _model_id(bundled_asset("depth_control")),
                "depth_model": _model_id(bundled_asset("depth_estimator")),
                "grounding_px": cfg.visual_relay_grounding_px,
                "grounding_system_prompt": cfg.visual_relay_grounding_system_prompt,
                "identity_adapter": (
                    {"name": _model_id(bundled_asset("identity")), "strength": 1.0}
                    if fidelity else None
                ),
                "clean_latent": fidelity,
                "clean_reference_boost": cfg.visual_relay_clean_reference_boost if fidelity else 0.0,
                "clean_reference_longest_side": cfg.visual_relay_source_longest_side,
            }
        return {"models": {}, "base": {DESCRIPTOR.family: details} if details else {}}

    @staticmethod
    def render_multipass(
        runtime: Krea2Pipeline,
        request: RenderRequest,
        *,
        cfg: Any,
        say: Callable[[str], None],
    ) -> MultipassRender:
        """Krea 2's depth-controlled strategies: visual relay translates a
        generated source; structure control follows an uploaded image."""
        relay = request.plan.render.strategy == "visual-relay"
        label = "visual relay" if relay else "structure"
        control_path = loaders.require_model(
            "controlnet", bundled_asset("depth_control"), cfg.model_root,
            f"{label} depth ControlNet-LoRA",
        )
        depth_path = depth_estimation.validate_depth_model(cfg.model_root, bundled_asset("depth_estimator"))
        fidelity = (cfg.visual_relay_mode if relay else cfg.reference_variant) == "fidelity"
        identity_path = (
            loaders.require_model(
                "loras", bundled_asset("identity"), cfg.model_root,
                f"{label} Identity Edit adapter",
            )
            if fidelity
            else None
        )
        shared = dict(
            prompt=request.prompt,
            width=request.width,
            height=request.height,
            seed=cfg.seed,
            steps=cfg.steps,
            sampler=cfg.sampler_name,
            scheduler=cfg.scheduler,
            grounding_px=cfg.visual_relay_grounding_px,
            grounding_system_prompt=cfg.visual_relay_grounding_system_prompt,
            depth_model=depth_path,
            control_model=control_path,
            identity_lora=identity_path,
            clean_reference_boost=cfg.visual_relay_clean_reference_boost,
            progress=say,
            degrid=cfg.vae_degrid,
        )
        try:
            if relay:
                result = krea2_relay.run(
                    runtime,
                    mode=cfg.visual_relay_mode,
                    source_prefix=cfg.visual_relay_source_prefix,
                    target_prefix=cfg.visual_relay_target_prefix,
                    source_longest_side=cfg.visual_relay_source_longest_side,
                    depth_strength=cfg.visual_relay_depth_strength,
                    **shared,
                )
                return MultipassRender(
                    result.image,
                    {"relay_source": result.source, "relay_depth": result.depth},
                    result.target_prompt,
                )
            result = krea2_relay.run_from_image(
                runtime,
                source=request.references[0],
                mode=cfg.reference_variant,
                depth_strength=cfg.reference_strength,
                clean_reference_longest_side=cfg.visual_relay_source_longest_side,
                **shared,
            )
            return MultipassRender(
                result.image,
                {"control_source": result.source, "control_depth": result.control},
                request.prompt,
            )
        finally:
            runtime.release_dit()

    @staticmethod
    def validate_plan_assets(cfg: Any, plan: ExecutionPlan) -> None:
        """The depth, grounding and adapter assets Krea 2's reference modes
        and visual relay need beyond the bundle."""
        from . import krea2_assets

        render = plan.render
        if render.strategy == "visual-relay":
            krea2_assets.validate_visual_relay_models(cfg)
        elif render.conditioning.protocol == "structure":
            krea2_assets.validate_structure_control_models(cfg)
        elif render.conditioning.protocol == "style-reference":
            krea2_assets.validate_style_reference_models(cfg)
        elif render.conditioning.protocol == "identity":
            krea2_assets.validate_identity_edit_models(cfg)

    @staticmethod
    def edit_canvas_dimensions(width: int, height: int, resolution: int | None) -> None:
        del width, height, resolution
        return None

    def memory_reservation(
        self,
        environment: RuntimeEnvironment,
        cfg: Any,
        plan: ExecutionPlan,
    ) -> MemoryReservation | None:
        return memory_admission.render_reservation(environment, cfg, plan)

    # --- runtimes -----------------------------------------------------------
    def runtime(self, cfg: Any, plan: ExecutionPlan | None = None) -> Krea2Pipeline:
        models = model_config(cfg, plan)
        previous = self.runtimes.current()
        started = time.perf_counter()
        pipe = self.runtimes.get(models)
        if previous is not None and previous is not pipe:
            performance.PERFORMANCE.record(
                "model_switch", BACKEND_ID, time.perf_counter() - started,
                previous=previous.config.dit_model_name, model=models.dit_model_name,
                reused_dit=previous.components["dit"] == pipe.components["dit"],
                adapters_changed=(
                    previous.config.loras != models.loras
                    or previous.config.runtime_loras != models.runtime_loras
                ),
            )
        return pipe

    def conditioning_runtime(self, cfg: Any) -> Krea2Pipeline:
        """Descriptions and expansion share the text encoder without replacing
        the active diffusion runtime."""
        models = Krea2Models(
            model_root=cfg.model_root,
            text_encoder_model_name=cfg.text_encoder_model_name,
            device=cfg.device,
            dtype=cfg.dtype,
            fp8_backend=cfg.fp8_backend,
            int8_backend=cfg.int8_backend,
        )
        current = self.runtimes.current()
        if current is not None and current.config.text_encoder_key == models.text_encoder_key:
            return current
        if current is None:
            plan = resolve_execution_plan(cfg)
            if plan.render.foundation.backend_id == BACKEND_ID:
                return self.runtime(cfg, plan)
        return Krea2Pipeline(models, components=self.components)

    def isolated_runtime(self, cfg: Any, plan: ExecutionPlan) -> Krea2Pipeline:
        """An uncompiled multi-pass pipeline; it shares everything but the DiT."""
        models = replace(model_config(cfg, plan), compile_blocks=False, optimize_dit=False)
        return Krea2Pipeline(models, components=self.components)

    def release(self) -> None:
        self.runtimes.clear()
        self.components.drop(BACKEND_ID)

    # --- rendering ----------------------------------------------------------
    def redraw(self, runtime, request: RedrawRequest) -> Tensor:
        from .refine_tiling import scale_for_redraw

        params = request.params
        prepared = scale_for_redraw(request, DESCRIPTOR.refine_tiling.multiple, runtime.device)
        return runtime.refine_image(
            prepared,
            request.conditioning,
            steps=params.steps,
            cfg=params.cfg,
            denoise=params.denoise,
            seed=params.seed,
            sampler_name=params.sampler_name,
            scheduler=params.scheduler,
            traversal=params.order,
            negative_cond=request.negative,
            negative_guidance_strength=request.negative_guidance_strength,
            negative_guidance_steps=request.negative_guidance_steps,
            degrid=request.vae_degrid,
        )

    def prepare_render(
        self,
        runtime: Any,
        request: RenderRequest,
        *,
        stage: StageTimer,
        say: Callable[[str], None],
    ) -> Krea2RenderSession:
        pipe = runtime
        cfg = request.inputs
        prompt = request.prompt
        references = list(request.references)
        keys = request.reference_keys
        finish_ids = {item.stage_id for item in request.plan.finish}

        # Loading the DiT is dominated by file IO and host->device copies, which
        # release the GIL, so it overlaps with the CPU-bound text-encoder import.
        wait_for_dit = (
            (lambda: None)
            if cfg.conditioning == "identity" or cfg.conditioning == "style-reference"
            else prefetch(lambda: pipe.dit)
        )
        dit_awaited = False

        try:
            say("[1/8] encoding prompt")
            with stage("text_encode"):
                negative_required = bool(
                    cfg.guidance_scale != 1.0
                    or cfg.negative_guidance_strength
                    or ("tiled-redraw" in finish_ids and cfg.tiled_redraw_cfg != 1.0)
                )
                if cfg.conditioning == "style-reference":
                    cond = pipe.encode_style_references(
                        prompt, references, reference_keys=keys,
                    )
                    negative_cond = None
                elif cfg.conditioning == "identity":
                    cond = pipe.encode_grounded(
                        prompt,
                        references,
                        cfg.edit_grounding_px,
                        cfg.edit_system_prompt,
                        reference_keys=keys,
                    )
                    negative_cond = (
                        pipe.encode_grounded_weighted(
                            cfg.negative_prompt,
                            references,
                            cfg.edit_grounding_px,
                            cfg.edit_system_prompt,
                            reference_keys=keys,
                        )
                        if negative_required
                        else None
                    )
                else:
                    cond = pipe.encode_prompt(prompt)
                    negative_cond = (
                        pipe.encode_prompt_weighted(cfg.negative_prompt)
                        if negative_required
                        else None
                    )
                if cfg.seed_variance_strength:
                    cond = enhancers.apply_seed_variance(
                        cond,
                        batch_size=cfg.batch_size,
                        seed=cfg.seed,
                        strength=cfg.seed_variance_strength,
                        randomize_percent=cfg.seed_variance_percent,
                        distribution=cfg.seed_variance_distribution,
                        granularity=cfg.seed_variance_granularity,
                        mask_percent=cfg.seed_variance_mask_percent,
                        mask_starts_at=cfg.seed_variance_mask_starts_at,
                    )
            if cfg.negative_guidance_strength:
                say(
                    "negative-conditioning guidance: "
                    f"{cfg.negative_guidance_strength:g} for the first "
                    f"{min(cfg.negative_guidance_steps, cfg.steps)} steps"
                )

            session = Krea2RenderSession(
                runtime=pipe,
                request=request,
                conditioning=cond,
                negative_conditioning=negative_cond,
                rendered_prompt=prompt,
            )
            plural = "s" if len(references) != 1 else ""
            if cfg.conditioning == "style-reference":
                say(f"preparing {len(references)} style reference{plural}")
                with stage("style_reference_source_encode"):
                    session.source_latents = pipe.prepare_style_reference_sources(
                        references, reference_keys=keys,
                    )
            elif cfg.conditioning == "identity":
                say(f"preparing {len(references)} edit reference{plural}")
                with stage("edit_source_encode"):
                    session.source_latents = pipe.prepare_edit_sources(
                        references,
                        request.width,
                        request.height,
                        reference_keys=keys,
                    )
                    if "subject_mask" in request.masks:
                        session.subject_boost_mask = pipe.prepare_edit_mask(
                            request.masks["subject_mask"],
                            references[-1],
                            request.width,
                            request.height,
                        )
            wait_for_dit()
            dit_awaited = True
            return session
        finally:
            if not dit_awaited:
                try:
                    wait_for_dit()
                except BaseException:
                    pass
