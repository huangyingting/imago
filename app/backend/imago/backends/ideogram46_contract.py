"""Ideogram 4.6 dev model contract: descriptor and capabilities.

Pure data only; the runtime lives in :mod:`imago.backends.ideogram46`.
"""

from __future__ import annotations

from ..models.flux2_vae import (
    FLUX2_DECODE_PER_PIXEL,
    FLUX2_LATENT_ARCH,
    FLUX2_LATENT_CHANNELS,
    FLUX2_LATENT_DOWNSAMPLE,
    FLUX2_VAE_PREFIXES,
)
from .base import (
    MemoryProfile,
    GUIDANCE_NONE,
    REFINE_CAPABILITIES,
    BackendDescriptor,
    CapabilityContract,
    CheckpointSignature,
    ComposerPolicy,
    ImageRole,
    LicensePolicy,
    ReferenceMode,
    RefineDefaults,
    RefineTiling,
    ResolutionPolicy,
    guidance_contracts,
)

#: The model's one denoise program.
DENOISE_PROGRAM_ID = "ideogram-4.6"

CAPABILITIES = (
    CapabilityContract(
        "conditioning.text", 1, "conditioning",
        "Qwen3-VL 8B 13-layer text conditioning for Ideogram 4.6 dev",
    ),
    CapabilityContract(
        "conditioning.edit", 1, "conditioning",
        "Ideogram 4.6 dev multi-reference instruction editing with 4x4 reference VAE tokens",
    ),
    CapabilityContract(
        f"denoise.{DENOISE_PROGRAM_ID}", 1, "denoise",
        "Ideogram 4.6 dev CFG-free rectified-flow sampling with a resolution-shifted logit-normal schedule",
        allowed_conditioning=("text", "edit"),
        exact_scheduler="logit_normal",
        allows_creative_adapters=False,
    ),
    *guidance_contracts(GUIDANCE_NONE),
    *REFINE_CAPABILITIES,
)

DEFAULT_STEPS = 12
STEPS_HINT = (
    f"Ideogram 4.6 dev: {DEFAULT_STEPS} steps, logit-normal schedule, CFG-free "
    "(Euler, RES Multistep, ER-SDE, or SA-Solver PECE)."
)
TRANSLATIONS = {
    "zh-CN": {
        STEPS_HINT: (
            f"Ideogram 4.6 dev：{DEFAULT_STEPS} 步，logit-normal 调度，无需 CFG"
            "（Euler、RES Multistep、ER-SDE 或 SA-Solver PECE）。"
        ),
    },
}


DESCRIPTOR = BackendDescriptor(
    backend_id="ideogram46",
    family="ideogram46",
    family_label="Ideogram 4.6",
    display_name="Ideogram 4.6 dev",
    variant="dev",
    tasks=frozenset({"text_to_image", "edit", "refine"}),
    guidance_modes=("none",),
    latent_channels=FLUX2_LATENT_CHANNELS,
    latent_downsample=FLUX2_LATENT_DOWNSAMPLE,
    latent_arch=FLUX2_LATENT_ARCH,
    reference_modes=(
        ReferenceMode(
            "instruction", "edit", "Image edit",
            (ImageRole("source", min=1), ImageRole("reference", max=9)),
            source_canvas=True,
            prompt_reference_template="image {index}",
        ),
    ),
    resolution=ResolutionPolicy(
        multiple=16,
        min_dimension=256,
        max_dimension=8_192,
        max_pixels=16_777_216,
        max_aspect=6.0,
    ),
    backend_params=("magic_prompt", "snapback"),
    samplers=("euler", "res_multistep", "er_sde", "sa_solver_pece"),
    schedulers=("logit_normal",),
    default_sampler="euler",
    default_scheduler="logit_normal",
    default_steps=DEFAULT_STEPS,
    default_cfg=1,
    translations=TRANSLATIONS,
    minimum_cfg=1,
    composer=ComposerPolicy(
        steps_min=4,
        steps_max=32,
        steps_hint=STEPS_HINT,
    ),
    refine_defaults=RefineDefaults(
        steps=4,
        denoise=0.35,
        sampler="euler",
        scheduler="logit_normal",
        upscale_by=1.5,
        large_canvas_upscale_by=1.0,
        large_canvas_threshold=1536,
        color_match=True,
    ),
    # Measured working memory beyond the weights (issue #220).
    memory=MemoryProfile(
        decode_per_pixel=FLUX2_DECODE_PER_PIXEL, extra_per_pixel=128, min_bytes=4 << 30,
        reference_bytes=512 << 20, reference_per_pixel=256,
    ),
    refine_tiling=RefineTiling(
        overlap_quarter=(32, 256), feather="cosine-full", per_image=False,
        accumulate_on_device=False, honors_traversal=True,
    ),
    required_roles=("dit", "text_encoder", "vae"),
    render_stages=("conditioning", "sampling", "decode"),
    # The bundled Magic Prompt adapter conditions the text encoder.
    builtin_adapter_roles=("prompt",),
    runtime="imago.backends.ideogram46:Ideogram46Backend",
    capabilities=CAPABILITIES,
    render_compiler="imago.backends.ideogram46:compile_render",
    checkpoint_signature=CheckpointSignature(all_keys=frozenset({
        "input_proj.weight",
        "ref_latent_proj.weight",
        "llm_cond_proj.weight",
        "embed_image_indicator.weight",
        "reference_latent_indicator.weight",
    })),
    checkpoint_class_names=("Ideogram46Transformer2DModel", "Ideogram4_6Transformer"),
    checkpoint_prefixes=("ideogram46-", "ideogram_4.6"),
    vae_prefixes=FLUX2_VAE_PREFIXES,
    license=LicensePolicy(
        license_id="ideogram-4-6-non-commercial",
        commercial_use=True,
        url="https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy",
        terms=(
            "Non-commercial use and commercial use under USD 1M trailing annual "
            "revenue; higher revenue requires an Ideogram commercial license."
        ),
    ),
)
