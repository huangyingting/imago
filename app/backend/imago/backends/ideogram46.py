"""Ideogram 4.6 dev backend (text-to-image, multi-reference editing, and refine).

Uses the ``ideogram-ai/Ideogram-4.6-dev-Comfy`` 34-layer DiT with Imago's shared
Qwen3-VL-8B text encoder (13 tapped decoder layers -> 53,248-dim conditioning)
and shared 32-channel Flux2 VAE (normalized with Ideogram 4.6's 128-dim
per-channel shift/scale constants).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any

import torch
from torch import Tensor

from .. import image_ops, loaders, sampling, snapback
from ..components import COMPONENTS, Component, ComponentCache, ComponentRuntime, model_part
from ..prompt_styles import apply_prompt_style, resolve_structured_style
from ..resolution import fit_dimensions, longest_side_dimensions
from ..models.ideogram46 import (
    DEFAULT_ALPHA,
    IDEOGRAM46_MAX_TEXT_TOKENS,
    MAX_REFERENCE_TOKENS,
    QWEN3_VL_ACTIVATION_LAYERS,
    build_sequence_positions,
    load_ideogram46_transformer,
    normalize_and_pack_reference_latent,
    patch_and_normalize_latent,
    schedule_params_for,
    schedule_sigmas,
    unpatch_and_denormalize_latent,
)
from ..models.ideogram46_magic_prompt import (
    expand_magic_prompt as _expand_magic_prompt,
    is_magic_prompt_caption,
)
from ..models.flux2_vae import decode_flux2, flux2_vae_component, load_flux2_vae
from ..models.qwen_chat import chat_conversation
from ..models.text_encoder import Qwen3VLTextEncoder, load_qwen3vl_8b_from, qwen3vl_8b_component
from ..planning import ExecutionPlan
from .component_backend import ComponentBackend, RuntimeSession
from .base import RefineSettings, RenderRequest, StageTimer, progress_label
from .configuration import RuntimeEnvironment, bundle_assets, runtime_settings, settings_options
from .ideogram46_contract import DENOISE_PROGRAM_ID, DESCRIPTOR
from .render_planning import AdapterPlan, CompiledRender, single_pass

from ..bundles import required_template_bundle


BACKEND_ID = "ideogram46"
#: References encode at sides of whole 2x2 patches of the 16-pixel latent grid.
_REFERENCE_MULTIPLE = 32
#: Fraction of executed steps that apply CFG when ``cfg_scale != 1.0``; the
#: final 25% tapers back to single-pass conditional polish to avoid halos.
DEFAULT_CFG_CUTOFF = 0.75


def format_prompt_style(
    prompt: str,
    style_id: str,
    custom_prefix: str = "",
) -> str:
    """Format a curated prompt style into Ideogram 4.6's native JSON caption schema.

    Leaves ``"off"`` untouched, delegates ``"custom"`` to standard prefixing,
    and merges ``style_description`` cleanly if ``prompt`` is already an
    Ideogram structured JSON caption.
    """
    structured = resolve_structured_style(style_id)
    if structured is None:
        return apply_prompt_style(prompt, style_id, custom_prefix)
    body = prompt.strip()
    if not body:
        return prompt
    if is_magic_prompt_caption(body):
        payload = json.loads(body)
        if isinstance(payload, dict):
            payload["style_description"] = structured.as_dict()
            return json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return json.dumps(
        {
            "high_level_description": body,
            "style_description": structured.as_dict(),
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )


def prompt_text(prompt: str, *, add_generation_prompt: bool = True) -> str:
    """Format a user prompt with Qwen3-VL chat markers for Ideogram 4.6.

    Text-to-image uses ``add_generation_prompt=True`` (trailing assistant turn
    opener); reference-image editing uses ``add_generation_prompt=False``.
    """
    return chat_conversation(prompt, generation_prompt=add_generation_prompt)


def encode_text(
    encoder: Qwen3VLTextEncoder, prompt: str, *, add_generation_prompt: bool = True,
) -> Tensor:
    """Encode a prompt by tapping 13 Qwen3-VL-8B decoder layers.

    Captures raw decoder-layer outputs (before the final RMSNorm) at
    ``QWEN3_VL_ACTIVATION_LAYERS`` and interleaves them as ``(1, L, 4096 * 13)``
    in ``(B, L, hidden, layer)`` order matching ``ideogram-oss/ideogram4.6``.
    """
    outputs, _ = encoder.decoder_layer_outputs(
        prompt_text(prompt, add_generation_prompt=add_generation_prompt),
        QWEN3_VL_ACTIVATION_LAYERS,
        max_tokens=IDEOGRAM46_MAX_TEXT_TOKENS,
    )
    stacked = torch.stack(outputs, dim=0)
    bsz, seq_len = stacked.shape[1], stacked.shape[2]
    return stacked.permute(1, 2, 3, 0).contiguous().view(bsz, seq_len, -1)


def _fit_dimensions(width: int, height: int, *, multiple: int) -> tuple[int, int]:
    """``(width, height)`` within the model's canvas limits, snapped to ``multiple``."""
    policy = DESCRIPTOR.resolution
    return fit_dimensions(
        width, height, multiple=multiple, min_side=policy.min_dimension,
        max_side=policy.max_dimension, max_pixels=policy.max_pixels,
    )


def edit_canvas_dimensions(
    width: int,
    height: int,
    resolution: int | None = None,
) -> tuple[int, int]:
    """Return an output canvas matching the source aspect (optional long-side size)."""
    if width <= 0 or height <= 0:
        raise ValueError("source dimensions must be positive")
    if resolution is not None and resolution > 0:
        width, height = longest_side_dimensions(width, height, resolution)
    return _fit_dimensions(width, height, multiple=DESCRIPTOR.resolution.multiple)


def prepare_reference_image(
    image_bhwc: Tensor,
    *,
    resolution: int | None = None,
) -> Tensor:
    """Prepare one BHWC ``[0, 1]`` RGB reference image at 32-aligned dimensions."""
    img = image_bhwc[:1, :, :, :3]
    _, src_h, src_w, _ = img.shape
    fit_w, fit_h = src_w, src_h
    if resolution is not None and resolution > 0 and max(src_w, src_h) > resolution:
        fit_w, fit_h = longest_side_dimensions(src_w, src_h, resolution)
    target_w, target_h = _fit_dimensions(fit_w, fit_h, multiple=_REFERENCE_MULTIPLE)
    if target_w != src_w or target_h != src_h:
        img = image_ops.resize_bhwc(img, "lanczos", target_w, target_h)
    return img


def compile_render(cfg: Any) -> CompiledRender:
    """Compile an Ideogram 4.6 render plan from a validated WorkflowConfig."""
    return single_pass(
        cfg, DENOISE_PROGRAM_ID,
        adapters=(_magic_prompt_adapter(),) if getattr(cfg, "magic_prompt", False) else (),
    )


def _magic_prompt_adapter() -> AdapterPlan:
    """Magic Prompt hooks the bundle's adapter onto the text encoder while it
    rewrites the prompt; the DiT is untouched."""

    return AdapterPlan(
        "prompt.magic", required_template_bundle(BACKEND_ID).component("magic_prompt_lora").name, 1.0, "prompt", "text-encoder-hook",
    )


@dataclass(frozen=True)
class Ideogram46Models:
    dit: Path
    text_encoder: Path
    vae: Path
    magic_prompt_lora: Path | None = None
    device: str = "cuda"
    dtype: torch.dtype = torch.bfloat16
    acceleration_mode: str = "standard"
    fp8_backend: str = "auto"
    int8_backend: str = "auto"


def model_config(
    environment: RuntimeEnvironment,
    plan: ExecutionPlan,
) -> Ideogram46Models:
    prompt_adapter = next((a for a in plan.render.foundation.static_adapters if a.role == "prompt"), None)
    lora_path = (
        Path(loaders.resolve_model("loras", prompt_adapter.model, environment.model_root))
        if prompt_adapter is not None else None
    )
    return Ideogram46Models(
        **bundle_assets(environment, plan, "dit", "text_encoder", "vae"),
        magic_prompt_lora=lora_path,
        **runtime_settings(environment, plan),
    )


class Ideogram46Runtime(ComponentRuntime):
    """Ideogram 4.6 DiT, Qwen3-VL-8B text encoder and Flux2 VAE, loaded on
    first use through the shared component cache."""

    def __init__(self, models: Ideogram46Models, components: ComponentCache = COMPONENTS) -> None:
        super().__init__(components)
        self.models = models
        # Magic Prompt attaches its adapter with temporary forward hooks, so the
        # encoder's weights never change either.
        self.components = {
            "dit": Component(
                BACKEND_ID, "dit", (models.dit,), settings_options(models),
                models.device, immutable=True,
            ),
            "text_encoder": qwen3vl_8b_component(BACKEND_ID, models),
            "vae": flux2_vae_component(BACKEND_ID, models.vae, models.device),
        }

    @model_part
    def dit(self) -> Any:
        return load_ideogram46_transformer(
            self.models.dit,
            device=self.models.device,
            dtype=self.models.dtype,
            int8_turbo=self.models.acceleration_mode == "turbo",
            int8_backend=self.models.int8_backend,
            fp8_backend=self.models.fp8_backend,
        )

    @model_part
    def text_encoder(self) -> Any:
        return load_qwen3vl_8b_from(self.models)

    @model_part
    def vae(self) -> Any:
        return load_flux2_vae(self.models.vae, self.models.device)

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
                f"Ideogram 4.6 Magic Prompt requires the Magic Prompt LoRA at {lora_path}"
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
        cache_key = (
            lora_path, prompt, None if references else width, None if references else height, ref_sig, int(seed),
        )
        return self.role_cache("text_encoder", "magic_prompts", max_entries=16).get_or_compute(
            cache_key,
            lambda: _expand_magic_prompt(
                self.text_encoder,
                lora_path,
                prompt,
                width=width,
                height=height,
                references=references,
                seed=seed,
            ),
        )

    @torch.inference_mode()
    def encode_prompt(self, prompt: str) -> Tensor:
        """Encode a literal text prompt for T2I (ModelRuntime protocol)."""
        return self.encode_conditioning(prompt, has_references=False)

    @torch.inference_mode()
    def encode_conditioning(self, prompt: str, *, has_references: bool = False) -> Tensor:
        add_gen = not has_references
        # Kept on the CPU: a hit costs one copy, not resident encoder memory.
        features = self.role_cache("text_encoder", "prompts", max_entries=16).get_or_compute(
            (prompt, add_gen),
            lambda: encode_text(
                self.text_encoder, prompt, add_generation_prompt=add_gen,
            ).detach().cpu(),
        )
        return features.to(device=self.models.device)

    @torch.inference_mode()
    def _encode_vae_raw(self, image_bhwc: Tensor) -> Tensor:
        vae = self.vae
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
    def encode_vae(self, image_bhwc: Tensor) -> Tensor:
        z_mean = self._encode_vae_raw(image_bhwc)
        return patch_and_normalize_latent(z_mean)

    @torch.inference_mode()
    def decode_vae(
        self,
        z_tokens: Tensor,
        *,
        grid_h: int,
        grid_w: int,
    ) -> Tensor:
        vae = self.vae
        vae_dtype = next(vae.parameters()).dtype
        z_lat = unpatch_and_denormalize_latent(z_tokens, grid_h, grid_w).to(
            device=self.models.device, dtype=vae_dtype,
        )

        return decode_flux2(
            vae, z_lat, device=self.models.device, label="Ideogram 4.6",
            bytes_per_pixel=DESCRIPTOR.memory.decode_per_pixel,
        )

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
        scheduler: str = "logit_normal",
        negative_features: Tensor | None = None,
        cfg_scale: float = 1.0,
        cfg_cutoff: float = DEFAULT_CFG_CUTOFF,
        ref_tokens: Tensor | None = None,
        ref_grids: tuple[tuple[int, int], ...] = (),
        init_latent: Tensor | None = None,
        denoise: float = 1.0,
        mu: float | None = None,
        std: float | None = None,
        alpha: float = DEFAULT_ALPHA,
    ) -> Tensor:
        dit = self.dit
        device = torch.device(self.models.device)
        grid_h, grid_w = height // DESCRIPTOR.latent_downsample, width // DESCRIPTOR.latent_downsample
        n_img = grid_h * grid_w
        num_text = int(llm_features.shape[1])

        sched_mu, sched_std = schedule_params_for(scheduler)
        effective_mu = sched_mu if mu is None else float(mu)
        effective_std = sched_std if std is None else float(std)

        ref_batch: Tensor | None = None
        if ref_tokens is not None and ref_tokens.shape[0] > 0:
            if ref_tokens.shape[0] > MAX_REFERENCE_TOKENS:
                raise ValueError(
                    f"Ideogram 4.6 reference tokens ({ref_tokens.shape[0]}) exceed "
                    f"maximum ({MAX_REFERENCE_TOKENS})"
                )
            ref_batch = ref_tokens.unsqueeze(0).to(device=device, dtype=self.models.dtype)

        batch_embeds, ref_embeds = dit.project_conditioning(
            llm_features.to(device=device, dtype=self.models.dtype),
            ref_batch,
        )
        pos_ids = build_sequence_positions(
            num_text, list(ref_grids), grid_h, grid_w, device=device,
        )
        cos, sin = dit.rotary_emb(pos_ids)
        sigmas = sampling.executed_sigmas(
            schedule_sigmas(
                height, width, mu=effective_mu, std=effective_std, alpha=alpha,
            ),
            steps,
            denoise,
        ).to(device)

        use_cfg = float(cfg_scale) != 1.0 and negative_features is not None and float(cfg_cutoff) > 0.0
        neg_embeds: Tensor | None = None
        neg_cos: Tensor | None = None
        neg_sin: Tensor | None = None
        cutoff_sigma = float("inf")
        if use_cfg:
            assert negative_features is not None
            neg_embeds, _ = dit.project_conditioning(
                negative_features.to(device=device, dtype=self.models.dtype),
                None,
            )
            neg_pos_ids = build_sequence_positions(
                int(negative_features.shape[1]), list(ref_grids), grid_h, grid_w, device=device,
            )
            neg_cos, neg_sin = dit.rotary_emb(neg_pos_ids)
            n_steps = max(1, len(sigmas) - 1)
            if float(cfg_cutoff) >= 1.0:
                cutoff_sigma = -1.0
            else:
                active = min(n_steps, max(1, math.ceil(n_steps * float(cfg_cutoff))))
                cutoff_sigma = float(sigmas[active].item())

        # ``t = 1 - sigma`` runs from noise to clean (an identity shift), and
        # the model's velocity points toward the clean image.
        model_sampling = sampling.FlowModelSampling(shift=0.0)
        cfg_val = float(cfg_scale)

        def velocity_for(llm_embeds: Tensor, neg_item: Tensor | None):
            def velocity(x: Tensor, sigma: Tensor) -> Tensor:
                t_tensor = (1.0 - sigma.float()).clamp(0.0, 1.0).to(device=device)
                v_pos = -dit.forward_step(
                    x, llm_embeds, ref_embeds, t_tensor, cos, sin, segment_ids=None,
                ).float()
                if neg_item is None or float(sigma.item()) <= cutoff_sigma:
                    return v_pos
                assert neg_cos is not None and neg_sin is not None
                v_neg = -dit.forward_step(
                    x, neg_item, ref_embeds, t_tensor, neg_cos, neg_sin, segment_ids=None,
                ).float()
                return v_neg + cfg_val * (v_pos - v_neg)

            return velocity

        def render(index: int, item_seed: int) -> Tensor:
            neg_item = (
                sampling.batch_item(neg_embeds, index, batch_size)
                if neg_embeds is not None
                else None
            )
            velocity = velocity_for(sampling.batch_item(batch_embeds, index, batch_size), neg_item)
            noise = sampling.seeded_noise((1, n_img, dit.config.in_channels), item_seed).to(device=device)
            if init_latent is not None and denoise < 1.0:
                clean = init_latent[index : index + 1].to(device=device, dtype=torch.float32)
            elif sampler_name == "euler":
                # The reference Euler starts from the noise itself at the
                # schedule's first (clamped, not quite 1) sigma.
                clean = noise
            else:
                clean = torch.zeros_like(noise)
            return sampling.sample(
                velocity, noise, clean, sigmas, sampler_name, model_sampling,
                seed=item_seed, disable_pbar=True,
            )

        return sampling.per_item(batch_size, seed, render)

    @torch.inference_mode()
    def refine_frame(
        self, frame: Tensor, conditioning: Tensor, negative: Tensor | None, seed: int,
        settings: RefineSettings,
    ) -> Tensor:
        """Partially denoise one BHWC ``[0, 1]`` frame (RefineRuntime)."""
        batch, h, w, _ = frame.shape
        sampled = self.sample_latent(
            conditioning,
            width=w,
            height=h,
            steps=settings.steps,
            seed=seed,
            batch_size=batch,
            sampler_name=settings.sampler,
            scheduler=settings.scheduler,
            negative_features=negative if float(settings.cfg) != 1.0 else None,
            cfg_scale=float(settings.cfg),
            init_latent=self.encode_vae(frame),
            denoise=settings.denoise,
        )
        scale = DESCRIPTOR.latent_downsample
        return self.decode_vae(sampled, grid_h=h // scale, grid_w=w // scale)


class Ideogram46Backend(ComponentBackend):
    descriptor = DESCRIPTOR
    model_config = staticmethod(model_config)
    runtime_class = Ideogram46Runtime

    edit_canvas_dimensions = staticmethod(edit_canvas_dimensions)

    def prepare_render(
        self,
        runtime: Ideogram46Runtime,
        request: RenderRequest,
        *,
        stage: StageTimer,
        say,
    ) -> RuntimeSession:
        inputs = request.inputs
        denoise = request.plan.render.denoise
        raw_refs = list(request.references)
        width, height = request.width, request.height

        ref_tokens_list: list[Tensor] = []
        ref_grids: list[tuple[int, int]] = []
        snapback_source: Tensor | None = None
        if raw_refs:
            say(progress_label(
                1,
                f"encoding {len(raw_refs)} reference image"
                f"{'s' if len(raw_refs) != 1 else ''} ({self.descriptor.display_name})",
            ))
            with stage("edit_source_encode"):
                resolution = inputs.reference_resolution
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
                        "Reduce the reference resolution or the number of reference images."
                    )
                use_source_size = inputs.reference_source_size
                if use_source_size:
                    width, height = edit_canvas_dimensions(
                        int(raw_refs[0].shape[2]),
                        int(raw_refs[0].shape[1]),
                        resolution,
                    )
                if inputs.snapback and len(raw_refs) == 1:
                    snapback_source = snapback.snapback_source(
                        raw_refs[0], prepared_refs[0], width, height, source_size=use_source_size,
                    )
                for prepared in prepared_refs:
                    tokens, grid = runtime.encode_reference_image(prepared, resolution=None)
                    ref_tokens_list.append(tokens)
                    ref_grids.append(grid)

        ref_tokens = torch.cat(ref_tokens_list, dim=0) if ref_tokens_list else None

        effective_prompt = request.prompt
        if inputs.magic_prompt:
            say(progress_label(1, f"expanding Magic Prompt ({self.descriptor.display_name})"))
            with stage("magic_prompt"):
                effective_prompt = runtime.expand_magic_prompt(
                    request.prompt,
                    width=width,
                    height=height,
                    references=tuple(raw_refs),
                    reference_keys=tuple(request.reference_keys),
                    seed=inputs.seed,
                )
            if not raw_refs and resolve_structured_style(inputs.prompt_style) is not None:
                effective_prompt = format_prompt_style(effective_prompt, inputs.prompt_style)

        say(progress_label(1, f"encoding prompt ({self.descriptor.display_name})"))
        with stage("text_encode"):
            conditioning = runtime.encode_conditioning(
                effective_prompt,
                has_references=bool(raw_refs),
            )
            negative = (
                runtime.encode_conditioning(
                    inputs.negative_prompt,
                    has_references=bool(raw_refs),
                )
                if request.uses_negative
                else None
            )

        return RuntimeSession(
            runtime,
            conditioning,
            effective_prompt,
            sample_args={
                "width": width,
                "height": height,
                "steps": denoise.steps,
                "batch_size": request.plan.intent.batch_size,
                "sampler_name": denoise.sampler,
                "scheduler": denoise.scheduler,
                "negative_features": negative,
                "cfg_scale": float(denoise.cfg),
                "ref_tokens": ref_tokens,
                "ref_grids": tuple(ref_grids),
            },
            decode_args={
                "grid_h": height // DESCRIPTOR.latent_downsample,
                "grid_w": width // DESCRIPTOR.latent_downsample,
            },
            snapback_source=snapback_source,
        )

