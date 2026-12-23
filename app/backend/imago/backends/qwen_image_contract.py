"""Qwen Image 2.1 model contract: descriptor and capabilities.

Pure data only; the runtime lives in :mod:`imago.backends.qwen_image`.
"""

from __future__ import annotations

from .base import (
    MemoryProfile,
    GUIDANCE_CFG,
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

REMOVE_BACKGROUND_PROMPT = "Remove the background, and output a PNG image"
#: The model's one denoise program.
DENOISE_PROGRAM_ID = "qwen-image-2.1"

CAPABILITIES = (
    CapabilityContract(
        "conditioning.text", 1, "conditioning",
        "Qwen3-VL 8B text conditioning for Qwen Image 2.1",
    ),
    CapabilityContract(
        "conditioning.edit", 1, "conditioning",
        "Qwen3-VL 8B multi-image instruction editing with reference VAE latents",
    ),
    CapabilityContract(
        f"denoise.{DENOISE_PROGRAM_ID}", 1, "denoise",
        "Qwen Image 2.1 FlowMatch sampling with Prefix KV Cache",
        allowed_conditioning=("text", "edit"),
        allows_creative_adapters=False,
    ),
    *guidance_contracts(GUIDANCE_NONE, GUIDANCE_CFG),
    *REFINE_CAPABILITIES,
)

DEFAULT_STEPS = 25
STEPS_HINT = f"Qwen Image 2.1: {DEFAULT_STEPS} steps, Euler, simple schedule, CFG 1 (raise CFG only when using negative prompt)."
REMOVE_BACKGROUND_LABEL = "Remove background"
TRANSLATIONS = {
    "zh-CN": {
        STEPS_HINT: f"Qwen Image 2.1：{DEFAULT_STEPS} 步，Euler，simple 调度，CFG 1（仅在使用负面提示词时调高 CFG）。",
        REMOVE_BACKGROUND_LABEL: "一键去背景",
    },
}


DESCRIPTOR = BackendDescriptor(
    backend_id="qwen_image",
    family="qwen_image",
    family_label="Qwen Image 2.1",
    display_name="Qwen Image 2.1",
    variant="base",
    tasks=frozenset({"text_to_image", "edit", "refine"}),
    guidance_modes=("none", "cfg"),
    latent_channels=64,
    latent_downsample=16,
    latent_arch="qwen_image_64ch_rgba",
    reference_modes=(
        ReferenceMode(
            "instruction", "edit", "Image edit",
            (ImageRole("source", min=1), ImageRole("reference", max=9)),
            source_canvas=True,
            prompt_reference_template="<image{index}>",
        ),
        ReferenceMode(
            "remove_background", "edit", REMOVE_BACKGROUND_LABEL,
            (ImageRole("source", min=1),),
            source_canvas=True, default_prompt=REMOVE_BACKGROUND_PROMPT, alpha_output=True,
        ),
    ),
    output_alpha=True,
    resolution=ResolutionPolicy(
        multiple=32,
        max_dimension=4_096,
        max_pixels=16_777_216,
    ),
    backend_params=("vae_degrid",),
    samplers=("euler", "er_sde", "res_multistep"),
    schedulers=("simple", "beta", "normal"),
    default_sampler="euler",
    default_scheduler="simple",
    default_steps=DEFAULT_STEPS,
    default_cfg=1,
    translations=TRANSLATIONS,
    minimum_cfg=1,
    composer=ComposerPolicy(
        steps_min=4,
        steps_max=50,
        steps_hint=STEPS_HINT,
    ),
    refine_defaults=RefineDefaults(
        steps=12,
        denoise=0.35,
        sampler="euler",
        scheduler="simple",
        upscale_by=1.5,
        large_canvas_upscale_by=1.0,
        large_canvas_threshold=1536,
        color_match=True,
    ),
    # 32 px latent patches, linear ramp, tiles capped at the raw side.
    # Measured working memory beyond the weights (issue #220); an untiled VAE
    # decode takes 6,718 B/px on an H100 (~26 GiB at 2048x2048). Turbo
    # quantizes the DiT linears to ConvRot INT8 before they reach the GPU.
    memory=MemoryProfile(
        decode_per_pixel=6912, base_bytes=1 << 30, extra_per_pixel=128, min_bytes=4 << 30,
        reference_bytes=0, turbo_dit_weight_fraction=0.52,
    ),
    refine_tiling=RefineTiling(
        multiple=32, align_side=False, min_step=32, feather="linear", seed_modulus=1 << 63,
    ),
    required_roles=("dit", "text_encoder", "vae"),
    render_stages=("conditioning", "sampling", "decode"),
    builtin_adapter_roles=("protocol", "distillation"),
    runtime="imago.backends.qwen_image:QwenImageBackend",
    capabilities=CAPABILITIES,
    render_compiler="imago.backends.qwen_image:compile_render",
    checkpoint_signature=CheckpointSignature(any_key=r"^txt_in\.text_norm\."),
    checkpoint_prefixes=("qwen-image-", "qwen_image_"),
    vae_prefixes=("qwen-image-64ch",),
    license=LicensePolicy(
        license_id="apache-2.0",
        commercial_use=True,
        url="https://huggingface.co/Comfy-Org/Qwen-Image-2.1",
    ),
)
