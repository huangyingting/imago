"""Krea 2 backend: Qwen3-VL conditioning, single-stream DiT, Wan/Qwen VAE."""

from __future__ import annotations

import gc
import threading
import time
import weakref
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from torch import Tensor

from .. import enhancers, loaders, memory_admission, performance
from ..pipeline import (
    Krea2Models,
    Krea2Pipeline,
    RuntimeAdapterWindow,
    SharedModels,
)
from ..planning import resolve_execution_plan
from ..residency import RESIDENCY, ComponentKey, MemoryReservation, tensor_bytes
from .base import RedrawRequest, RenderRequest, StageTimer, prefetch
from .configuration import RuntimeEnvironment
from .descriptors import KREA2_DESCRIPTOR

if TYPE_CHECKING:
    from ..planning import ExecutionPlan

BACKEND_ID = "krea2"

# The Krea 2 pipeline is this backend's ModelRuntime.
Krea2Runtime = Krea2Pipeline

DESCRIPTOR = KREA2_DESCRIPTOR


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

    def __init__(self, residency=RESIDENCY) -> None:
        self.pipelines: dict[Krea2Models, Krea2Pipeline] = {}
        self.shared_models = SharedModels()
        self.residency = residency
        self._runtimes: weakref.WeakSet[Krea2Pipeline] = weakref.WeakSet()
        self._lock = threading.RLock()

    @staticmethod
    def capabilities() -> dict[str, Any]:
        from ..planning import KREA2_CAPABILITIES

        return dict(KREA2_CAPABILITIES)

    @staticmethod
    def compile_render(cfg: Any) -> Any:
        from .render_planning import compile_krea2_render

        return compile_krea2_render(cfg)

    @staticmethod
    def validate_assets(model_root: str, bundle: Any) -> None:
        loaders.require_krea2_model(bundle.component("dit").name, model_root)

    @staticmethod
    def validate_lora(
        name: str,
        model_root: str,
        *,
        model_path: str | Path | None = None,
    ) -> Path:
        return Path(loaders.require_krea2_lora(name, model_root, model_path=model_path))

    @staticmethod
    def installed_models(model_root: str) -> list[str]:
        return loaders.available_krea2_models(model_root)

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

    def _register_runtime(self, pipe: Krea2Pipeline) -> Krea2Pipeline:
        self._runtimes.add(pipe)
        models = pipe.config
        reference = weakref.ref(pipe)
        for role, asset, shared_key in (
            ("dit", models.dit_model_name, models.dit_key),
            ("text_encoder", models.text_encoder_model_name, models.text_encoder_key),
            ("vae", models.vae_name, models.vae_key),
            ("decode_vae", models.decode_vae_name, models.decode_vae_key),
        ):
            if role == "decode_vae" and models.decode_vae_name == models.vae_name:
                continue

            def measure(role=role, shared_key=shared_key) -> int:
                current = reference()
                direct = getattr(current, f"_{role}", None)
                with self.shared_models._lock:
                    entry = self.shared_models._models.get(role)
                    shared = entry[1] if entry is not None and entry[0] == shared_key else None
                return tensor_bytes(direct if direct is not None else shared)

            def release(role=role, shared_key=shared_key) -> None:
                if role == "dit":
                    self.release_dits()
                    return
                with self._lock:
                    self.shared_models.discard(role, shared_key)
                    for runtime in self._runtimes:
                        if getattr(runtime.config, f"{role}_key") == shared_key:
                            setattr(runtime, f"_{role}", None)

            precision = repr(shared_key)
            self.residency.register(
                ComponentKey(BACKEND_ID, role, asset, precision), release, measure,
            )
        return pipe

    # --- residency ----------------------------------------------------------
    def runtime(self, cfg: Any, plan: ExecutionPlan | None = None) -> Krea2Pipeline:
        models = model_config(cfg, plan)
        with self._lock:
            pipe = self.pipelines.get(models)
            if pipe is None:
                previous = next(iter(self.pipelines.values()), None)
                reuse_dit = (
                    previous is not None
                    and previous.config.dit_key == models.dit_key
                )
                started = time.perf_counter()
                if previous is not None and not reuse_dit:
                    previous.release_dit()
                self.pipelines.clear()
                self.residency.forget_owner(BACKEND_ID, ("dit",))
                gc.collect()
                pipe = Krea2Pipeline(models, shared_models=self.shared_models)
                if previous is not None:
                    pipe.inherit_conditioning(previous)
                    if reuse_dit:
                        pipe.inherit_dit(previous)
                self.pipelines[models] = pipe
                if previous is not None:
                    performance.PERFORMANCE.record(
                        "model_switch", BACKEND_ID, time.perf_counter() - started,
                        previous=previous.config.dit_model_name, model=models.dit_model_name,
                        reused_dit=reuse_dit, adapters_changed=(
                            previous.config.loras != models.loras
                            or previous.config.runtime_loras != models.runtime_loras
                        ),
                    )
            return self._register_runtime(pipe)

    def conditioning_runtime(self, cfg: Any) -> Krea2Pipeline:
        """Descriptions and expansion must not evict the active diffusion model."""
        with self._lock:
            models = Krea2Models(
                model_root=cfg.model_root,
                text_encoder_model_name=cfg.text_encoder_model_name,
                device=cfg.device,
                dtype=cfg.dtype,
                fp8_backend=cfg.fp8_backend,
                int8_backend=cfg.int8_backend,
            )
            current = next(iter(self.pipelines.values()), None)
            if current is not None and current.config.text_encoder_key == models.text_encoder_key:
                return self._register_runtime(current)
            if current is None:
                plan = resolve_execution_plan(cfg)
                if plan.render.foundation.backend_id == BACKEND_ID:
                    return self.runtime(cfg, plan)
            return self._register_runtime(Krea2Pipeline(models, shared_models=self.shared_models))

    def isolated_runtime(self, cfg: Any, plan: ExecutionPlan) -> Krea2Pipeline:
        """Release the cached DiT and build an uncompiled multi-pass pipeline."""
        self.release_dits()
        models = replace(
            model_config(cfg, plan),
            compile_blocks=False,
            optimize_dit=False,
        )
        return self._register_runtime(Krea2Pipeline(models, shared_models=self.shared_models))

    def release_dits(self) -> None:
        with self._lock:
            for cached in self._runtimes:
                cached.release_dit()
            self.pipelines.clear()
            self.residency.forget_owner(BACKEND_ID, ("dit",))
        gc.collect()

    def release(self) -> None:
        with self._lock:
            for runtime in self._runtimes:
                runtime.release_dit()
                runtime._text_encoder = runtime._vae = runtime._decode_vae = None
            self.pipelines.clear()
            self.shared_models.clear()
            self.residency.forget_owner(BACKEND_ID)

    # --- rendering ----------------------------------------------------------
    def redraw(self, runtime, request: RedrawRequest) -> Tensor:
        from .. import tiled_redraw

        return tiled_redraw.run_tiled_redraw(
            runtime,
            request.image,
            request.conditioning,
            request.upscale_model,
            request.params,
            negative_cond=request.negative,
            negative_guidance_strength=request.negative_guidance_strength,
            negative_guidance_steps=request.negative_guidance_steps,
            vae_degrid=request.vae_degrid,
            upscale_degrid=request.upscale_degrid,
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
                    if request.subject_mask is not None:
                        session.subject_boost_mask = pipe.prepare_edit_mask(
                            request.subject_mask,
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
