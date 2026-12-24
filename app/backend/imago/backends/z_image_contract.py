"""Z-Image Turbo model contract: descriptor and capabilities.

Pure data only; the runtime lives in :mod:`imago.backends.z_image`.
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
    LicensePolicy,
    ModelPreset,
    RefineDefaults,
    ResolutionPolicy,
    guidance_contracts,
)

#: Turbo's one denoise program and stock defaults.
DENOISE_PROGRAM_ID = "z-image-turbo"
SAMPLER = "euler"
SCHEDULER = "simple"

#: Empirically verified negative prompt for Z-Image Turbo 50% tapered CFG runs
#: (issue #259): guards anatomy, skin realism, and full-bleed framing without
#: stripping authentic scene signage or frying highlights.
DEFAULT_Z_IMAGE_NEGATIVE_PROMPT = (
    "plastic airbrushed skin, waxy smooth face, CGI 3D render, oversaturated HDR, "
    "flat flash lighting, extra fingers, extra hands, fused fingers, missing limbs, "
    "extra limbs, merged bodies, fused arms, shared limbs between people, "
    "floating hands, deformed anatomy, watermark, black bars, letterbox"
)

CAPABILITIES = (
    CapabilityContract("conditioning.text", 1, "conditioning", "Qwen3 4B text conditioning"),
    CapabilityContract(
        f"denoise.{DENOISE_PROGRAM_ID}", 1, "denoise",
        "Z-Image Turbo FlowMatch sampling with optional 50% tapered CFG",
        allowed_conditioning=("text",),
        allows_creative_adapters=False,
    ),
    *guidance_contracts(GUIDANCE_NONE, GUIDANCE_CFG),
    *REFINE_CAPABILITIES,
)

DEFAULT_STEPS = 9
STEPS_HINT = (
    f"Z-Image Turbo: {DEFAULT_STEPS} steps Euler/simple (CFG 1) for fastest stock renders, "
    "12 steps ER-SDE/beta (CFG 1) for Fine Cinema micro-detail, or CFG 1.35 (50% tapered) for negative prompts."
)
MODEL_PRESETS = (
    ModelPreset(
        id="fine-cinema-4k",
        label="Fine Cinema · 4K (1536 + SeedVR2)",
        description=(
            "Fastest high-detail 4K cinema recipe (#261): 12-step ER-SDE/beta (CFG 1) at "
            "1536 tier (~2.25 MP) paired with SeedVR2 + Blend 4K finishing (<10s on H100)."
        ),
        steps=12,
        cfg=1.0,
        sampler="er_sde",
        scheduler="beta",
        megapixels=2.25,
        enhancement_preset="seedvr2-blend",
    ),
    ModelPreset(
        id="fine-cinema-4k-fast",
        label="Fine Cinema · 4K Fast (1280 + SeedVR2)",
        description=(
            "12-step ER-SDE/beta (CFG 1) at 1280 tier (~1.5 MP) paired with SeedVR2 + Blend "
            "4K finishing — faster and cleaner than stock 9-step 4K (#261)."
        ),
        steps=12,
        cfg=1.0,
        sampler="er_sde",
        scheduler="beta",
        megapixels=1.5,
        enhancement_preset="seedvr2-blend",
    ),
    ModelPreset(
        id="fine-cinema-1536",
        label="Fine Cinema · 1536 tier",
        description=(
            "12-step ER-SDE/beta (CFG 1) at Z-Image's upper native tier (~2.25 MP) — "
            "replaces waxy skin and deterministic ODE hand artifacts with natural pores and fabric grain."
        ),
        steps=12,
        cfg=1.0,
        sampler="er_sde",
        scheduler="beta",
        megapixels=2.25,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="fine-cinema-1280",
        label="Fine Cinema · 1280 tier",
        description=(
            "12-step ER-SDE/beta (CFG 1) at Z-Image's balanced 1280 native tier (~1.5 MP) "
            "for crisp cinema realism at high throughput."
        ),
        steps=12,
        cfg=1.0,
        sampler="er_sde",
        scheduler="beta",
        megapixels=1.5,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="fine-cinema-1k",
        label="Fine Cinema · 1K fast",
        description=(
            "12-step ER-SDE/beta (CFG 1) at 1 MP (1024px tier) for rapid cinematic framing "
            "and 16-style template iteration."
        ),
        steps=12,
        cfg=1.0,
        sampler="er_sde",
        scheduler="beta",
        megapixels=1.0,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="fine-cinema-neg",
        label="Fine Cinema · Negative CFG",
        description=(
            "12-step ER-SDE/beta with 50% tapered CFG 1.35 at 1536 tier (~2.25 MP) — "
            "enables explicit negative-prompt steering without highlight blowout."
        ),
        steps=12,
        cfg=1.35,
        sampler="er_sde",
        scheduler="beta",
        negative_prompt=DEFAULT_Z_IMAGE_NEGATIVE_PROMPT,
        megapixels=2.25,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="fast-1k",
        label="Fast · 1K base",
        description="Official 9-step Euler/simple baseline at 1 MP (1024px tier) for fastest throughput.",
        steps=DEFAULT_STEPS,
        cfg=1.0,
        sampler=SAMPLER,
        scheduler=SCHEDULER,
        megapixels=1.0,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="native-max",
        label="Native Max · 1536 tier",
        description="9-step Euler/simple at Z-Image's official upper native tier (~2.25 MP) without upscaling.",
        steps=DEFAULT_STEPS,
        cfg=1.0,
        sampler=SAMPLER,
        scheduler=SCHEDULER,
        megapixels=2.25,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="native-4k",
        label="Native + 4K (SeedVR2 + Blend)",
        description="9-step 1536-tier native base paired with SeedVR2 + Blend 4K finishing.",
        steps=DEFAULT_STEPS,
        cfg=1.0,
        sampler=SAMPLER,
        scheduler=SCHEDULER,
        megapixels=2.25,
        enhancement_preset="seedvr2-blend",
    ),
)
TRANSLATIONS = {
    "zh-CN": {
        STEPS_HINT: (
            f"Z-Image Turbo：极速基线用 {DEFAULT_STEPS} 步 Euler/simple（CFG 1），"
            "电影精微画质推荐 12 步 ER-SDE/beta（CFG 1），需要负向排除时可用前 50% 渐退 CFG 1.35。"
        ),
        MODEL_PRESETS[0].label: "电影精微 · 4K（1536 + SeedVR2）",
        MODEL_PRESETS[0].description: (
            "实测最快高细节 4K 电影方案（#261）：12 步 ER-SDE/beta（CFG 1，1536 级约 2.25 MP）"
            "搭配 SeedVR2 + 细节混合 4K 输出。"
        ),
        MODEL_PRESETS[1].label: "电影精微 · 4K 快速（1280 + SeedVR2）",
        MODEL_PRESETS[1].description: (
            "12 步 ER-SDE/beta（CFG 1，1280 级约 1.5 MP）搭配 SeedVR2 + 细节混合 4K 输出，"
            "比原版 9 步 4K 更快更清晰（#261）。"
        ),
        MODEL_PRESETS[2].label: "电影精微 · 1536 级",
        MODEL_PRESETS[2].description: (
            "12 步 ER-SDE/beta（CFG 1）高阶原生分辨率（约 2.25 MP），显著改善皮肤毛孔、织物纹理与手部自然度。"
        ),
        MODEL_PRESETS[3].label: "电影精微 · 1280 级",
        MODEL_PRESETS[3].description: (
            "12 步 ER-SDE/beta（CFG 1）均衡原生 1280 级画布（约 1.5 MP），兼顾电影质感与高速出图。"
        ),
        MODEL_PRESETS[4].label: "电影精微 · 1K 快速",
        MODEL_PRESETS[4].description: (
            "12 步 ER-SDE/beta（CFG 1）1 MP 画布（1024 级），适合快速构图与电影风格试错。"
        ),
        MODEL_PRESETS[5].label: "电影精微 · 负向引导",
        MODEL_PRESETS[5].description: (
            "12 步 ER-SDE/beta + 前 50% 渐退 CFG 1.35（1536 级约 2.25 MP），支持负向提示词排除并避免高光过曝。"
        ),
        MODEL_PRESETS[6].label: "极速 · 1K 底图",
        MODEL_PRESETS[6].description: "官方 9 步 Euler/simple 1 MP（1024 级）基线，出图速度最快。",
        MODEL_PRESETS[7].label: "原生高阶 · 1536 级",
        MODEL_PRESETS[7].description: "9 步 Euler/simple 在 Z-Image 官方高阶原生分辨率（约 2.25 MP）直接生成。",
        MODEL_PRESETS[8].label: "原生高阶 + 4K（SeedVR2 + 混合）",
        MODEL_PRESETS[8].description: "9 步 1536 级原生底图搭配 SeedVR2 + 细节混合 4K 输出。",
    },
}


DESCRIPTOR = BackendDescriptor(
    backend_id="z_image",
    family="z_image",
    family_label="Z-Image Turbo",
    display_name="Z-Image Turbo",
    variant="turbo",
    tasks=frozenset({"text_to_image", "refine"}),
    features=frozenset({"seed_variance"}),
    guidance_modes=("none", "cfg"),
    # Only the first half of the steps runs CFG so distilled highlights never clip.
    cfg_cutoff=0.5,
    latent_channels=16,
    latent_downsample=8,
    latent_arch="flux1_16ch",
    resolution=ResolutionPolicy(multiple=16),
    samplers=("euler", "er_sde", "res_multistep"),
    schedulers=("simple", "beta", "sgm_uniform"),
    default_sampler=SAMPLER,
    default_scheduler=SCHEDULER,
    default_steps=DEFAULT_STEPS,
    default_cfg=1,
    default_negative_prompt=DEFAULT_Z_IMAGE_NEGATIVE_PROMPT,
    model_presets=MODEL_PRESETS,
    translations=TRANSLATIONS,
    minimum_cfg=1,
    composer=ComposerPolicy(
        steps_min=4,
        steps_max=16,
        steps_hint=STEPS_HINT,
    ),
    refine_defaults=RefineDefaults(
        steps=3,
        denoise=0.35,
        sampler="euler",
        scheduler="simple",
    ),
    # Measured working memory beyond the weights (issue #220); an untiled
    # FLUX.1 AE decode takes 1,792 B/px on an H100 (7 GiB at 2048x2048).
    memory=MemoryProfile(decode_per_pixel=1920, extra_per_image=2 << 30, reference_bytes=0),
    required_roles=("dit", "text_encoder", "tokenizer", "vae"),
    builtin_adapter_roles=("protocol", "distillation"),
    runtime="imago.backends.z_image:ZImageBackend",
    capabilities=CAPABILITIES,
    render_compiler="imago.backends.z_image:compile_render",
    checkpoint_signature=CheckpointSignature(any_key=r"^cap_embedder\."),
    checkpoint_prefixes=("z-image-", "z_image_"),
    vae_prefixes=("flux1-ae",),
    license=LicensePolicy(
        license_id="apache-2.0",
        commercial_use=True,
        url="https://huggingface.co/Tongyi-MAI/Z-Image-Turbo",
    ),
)
