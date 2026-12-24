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
        "Qwen Image 2.1 FlowMatch sampling with Prefix KV Cache, dynamic resolution shift, and tapered CFG",
        allowed_conditioning=("text", "edit"),
        allows_creative_adapters=False,
    ),
    *guidance_contracts(GUIDANCE_NONE, GUIDANCE_CFG),
    *REFINE_CAPABILITIES,
)

DEFAULT_STEPS = 25
DEFAULT_QWEN_IMAGE_NEGATIVE_PROMPT = (
    "plastic airbrushed skin, CGI 3D render, oversaturated HDR, flat flash lighting, "
    "extra fingers, extra hands, fused fingers, missing limbs, extra limbs, merged bodies, "
    "fused arms, shared limbs between people, floating objects, floating hands, deformed anatomy, "
    "watermark, text overlay, black bars, letterbox"
)
STEPS_HINT = (
    f"Qwen Image 2.1: {DEFAULT_STEPS} steps Euler/simple (CFG 1) for fast stock renders, "
    "or 25–30 steps ER-SDE/beta with 75% tapered CFG 1.6 for Fine Cinema and negative prompts."
)
REMOVE_BACKGROUND_LABEL = "Remove background"
MODEL_PRESETS = (
    ModelPreset(
        id="fine-cinema-4k",
        label="Fine Cinema · 4K Fast (1.5 MP + SeedVR2)",
        description=(
            "Optimal fast 4K cinema recipe (#261): 25-step ER-SDE/beta with 75% tapered "
            "CFG 1.6 at ~1.5 MP paired with SeedVR2 + Blend 4K finishing (~3× faster than 4 MP)."
        ),
        steps=DEFAULT_STEPS,
        cfg=1.6,
        sampler="er_sde",
        scheduler="beta",
        negative_prompt=DEFAULT_QWEN_IMAGE_NEGATIVE_PROMPT,
        megapixels=1.5,
        size_multiple=32,
        enhancement_preset="seedvr2-blend",
    ),
    ModelPreset(
        id="fine-cinema-2mp-4k",
        label="Fine Cinema · 4K (2 MP + SeedVR2)",
        description=(
            "Balanced 4K cinema recipe (#261): 25-step ER-SDE/beta with 75% tapered CFG 1.6 "
            "at ~2.0 MP paired with SeedVR2 + Blend 4K finishing (~2.2× faster than 4 MP)."
        ),
        steps=DEFAULT_STEPS,
        cfg=1.6,
        sampler="er_sde",
        scheduler="beta",
        negative_prompt=DEFAULT_QWEN_IMAGE_NEGATIVE_PROMPT,
        megapixels=2.0,
        size_multiple=32,
        enhancement_preset="seedvr2-blend",
    ),
    ModelPreset(
        id="fine-cinema-2k",
        label="Fine Cinema · 2K",
        description=(
            "25-step ER-SDE/beta with 75% tapered CFG 1.6, anatomy/optical negative prompt, "
            "and dynamic shift (~4 MP, 32-aligned)."
        ),
        steps=DEFAULT_STEPS,
        cfg=1.6,
        sampler="er_sde",
        scheduler="beta",
        negative_prompt=DEFAULT_QWEN_IMAGE_NEGATIVE_PROMPT,
        megapixels=4.0,
        size_multiple=32,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="fine-cinema-2k-hq",
        label="Fine Cinema · 2K HQ",
        description=(
            "30-step ER-SDE/beta with 75% tapered CFG 1.6 for dense multi-person scenes, "
            "fine fabrics, and hand-held props (~4 MP, 32-aligned)."
        ),
        steps=30,
        cfg=1.6,
        sampler="er_sde",
        scheduler="beta",
        negative_prompt=DEFAULT_QWEN_IMAGE_NEGATIVE_PROMPT,
        megapixels=4.0,
        size_multiple=32,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="fine-cinema-1.5mp",
        label="Fine Cinema · 1.5 MP fast",
        description=(
            "25-step ER-SDE/beta with 75% tapered CFG 1.6 at ~1.5 MP for fast cinematic framing "
            "and style iteration."
        ),
        steps=DEFAULT_STEPS,
        cfg=1.6,
        sampler="er_sde",
        scheduler="beta",
        negative_prompt=DEFAULT_QWEN_IMAGE_NEGATIVE_PROMPT,
        megapixels=1.5,
        size_multiple=32,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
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
        STEPS_HINT: (
            f"Qwen Image 2.1：原生无 CFG 推荐 {DEFAULT_STEPS} 步 Euler/simple（CFG 1）；"
            "电影精微画质与负向提示词推荐 25–30 步 ER-SDE/beta，搭配前 75% 渐退 CFG 1.6。"
        ),
        REMOVE_BACKGROUND_LABEL: "一键去背景",
        MODEL_PRESETS[0].label: "电影精微 · 4K 快速（1.5 MP + SeedVR2）",
        MODEL_PRESETS[0].description: (
            "实测高速 4K 电影方案（#261）：25 步 ER-SDE/beta + 前 75% 渐退 CFG 1.6（约 1.5 MP）"
            "搭配 SeedVR2 + 细节混合 4K 输出，比 4 MP 底图快约 3 倍。"
        ),
        MODEL_PRESETS[1].label: "电影精微 · 4K（2 MP + SeedVR2）",
        MODEL_PRESETS[1].description: (
            "均衡 4K 电影方案（#261）：25 步 ER-SDE/beta + 前 75% 渐退 CFG 1.6（约 2 MP）"
            "搭配 SeedVR2 + 细节混合 4K 输出，比 4 MP 快约 2.2 倍。"
        ),
        MODEL_PRESETS[2].label: "电影精微 · 原生 2K",
        MODEL_PRESETS[2].description: (
            "25 步 ER-SDE/beta + 前 75% 渐退 CFG 1.6 + 动态 shift（约 4 MP，32 对齐），"
            "内置多人肢体与光学画质负向防护。"
        ),
        MODEL_PRESETS[3].label: "电影精微 · 2K 精修",
        MODEL_PRESETS[3].description: (
            "30 步 ER-SDE/beta + 前 75% 渐退 CFG 1.6，适合多人互动、精细织物与手持道具场景（约 4 MP，32 对齐）。"
        ),
        MODEL_PRESETS[4].label: "电影精微 · 1.5 MP 快速",
        MODEL_PRESETS[4].description: (
            "25 步 ER-SDE/beta + 前 75% 渐退 CFG 1.6 的约 1.5 MP 画布，适合快速电影构图与风格试错。"
        ),
        MODEL_PRESETS[5].label: "原生 2K · 约 4 MP",
        MODEL_PRESETS[5].description: "官方 25 步 Euler/simple 无 CFG 原生 2K 推荐配置（约 4 MP，32 对齐）。",
        MODEL_PRESETS[6].label: "轻量 · 1 MP 快速",
        MODEL_PRESETS[6].description: "25 步 Euler/simple 1 MP 轻量画布，适合快速构图与提示词试错。",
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
    # The last quarter of the steps runs without CFG.
    cfg_cutoff=0.75,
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
    default_negative_prompt=DEFAULT_QWEN_IMAGE_NEGATIVE_PROMPT,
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
