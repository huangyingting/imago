"""Qwen Image 2.1 model contract: descriptor and capabilities.

Pure data only; the runtime lives in :mod:`imago.backends.qwen_image`.
"""

from __future__ import annotations

from ..limits import BASE_ONLY_PRESET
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
    ModelPreset,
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
MODEL_PRESETS = (
    ModelPreset(
        id="native-2k",
        label="Native 2K · ~4 MP",
        description="Official 25-step Euler/simple CFG-free 2K native preset (~4 MP, 32-aligned).",
        steps=DEFAULT_STEPS,
        cfg=1.0,
        sampler="euler",
        scheduler="simple",
        megapixels=4.0,
        size_multiple=32,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="native-2k-hq",
        label="Native 2K HQ · 35 steps",
        description="Higher-step 35-step Euler/beta CFG-free 2K native render (~4 MP) for dense scenes and text.",
        steps=35,
        cfg=1.0,
        sampler="euler",
        scheduler="beta",
        megapixels=4.0,
        size_multiple=32,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="balanced-1mp",
        label="Balanced · 1 MP fast",
        description="25-step Euler/simple 1 MP native canvas for rapid layout and prompt iteration.",
        steps=DEFAULT_STEPS,
        cfg=1.0,
        sampler="euler",
        scheduler="simple",
        megapixels=1.0,
        size_multiple=32,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
)
TRANSLATIONS = {
    "zh-CN": {
        STEPS_HINT: f"Qwen Image 2.1：{DEFAULT_STEPS} 步，Euler，simple 调度，CFG 1（仅在使用负面提示词时调高 CFG）。",
        REMOVE_BACKGROUND_LABEL: "一键去背景",
        MODEL_PRESETS[0].label: "原生 2K · 约 4 MP",
        MODEL_PRESETS[0].description: "官方 25 步 Euler/simple 无 CFG 原生 2K 推荐配置（约 4 MP，32 对齐）。",
        MODEL_PRESETS[1].label: "原生 2K 精修 · 35 步",
        MODEL_PRESETS[1].description: "35 步 Euler/beta 无 CFG 原生 2K 高细节渲染（约 4 MP），适合复杂场景与文字。",
        MODEL_PRESETS[2].label: "轻量 · 1 MP 快速",
        MODEL_PRESETS[2].description: "25 步 Euler/simple 1 MP 轻量画布，适合快速构图与提示词试错。",
    },
}


DESCRIPTOR = BackendDescriptor(
    backend_id="qwen_image",
    family="qwen_image",
    family_label="Qwen Image 2.1",
    display_name="Qwen Image 2.1",
    variant="base",
    tasks=frozenset({"text_to_image", "edit", "refine"}),
    features=frozenset({"seed_variance"}),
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
    model_presets=MODEL_PRESETS,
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
