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
    SizePresets,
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

DEFAULT_STEPS = 12
STOCK_STEPS = 9
SIZE_PRESETS = SizePresets(megapixels=2.25, multiple=16)
DESCRIPTION = (
    "Ultra-fast ideation & layout engine (~5s at 1536): surprisingly accurate on short "
    "Chinese/English commercial copy, clean full-body anatomy, and rapid architectural or "
    "watercolor drafts. Not recommended for exact multi-object counting or dense fine art."
)
STEPS_HINT = (
    f"Z-Image Turbo: {DEFAULT_STEPS} steps ER-SDE/beta (CFG 1) is the tuned default for crisp "
    f"skin and fabric detail; use {STOCK_STEPS} steps Euler/simple for stock drafts or CFG 1.35 "
    "(50% tapered) for negative prompts."
)
MODEL_PRESETS = (
    ModelPreset(
        id="fine-cinema-4k",
        label="Fine Cinema · 4K (1536 + SeedVR2)",
        description=(
            "Recommended default for ultra-fast photorealistic 4K: 12-step ER-SDE/beta "
            "(CFG-free) at the 1536 native tier (~2.25 MP) + SeedVR2 + Blend 4K finishing. "
            "Natural skin pores and fabric detail in under 10s on H100."
        ),
        steps=DEFAULT_STEPS,
        cfg=1.0,
        sampler="er_sde",
        scheduler="beta",
        megapixels=SIZE_PRESETS.megapixels,
        enhancement_preset="seedvr2-blend",
    ),
    ModelPreset(
        id="fine-cinema-4k-fast",
        label="Fine Cinema · 4K Fast (1280 + SeedVR2)",
        description=(
            "Maximum-throughput 4K delivery: 12-step ER-SDE/beta (CFG-free) at the 1280 "
            "tier (~1.5 MP) + SeedVR2 + Blend 4K finishing. Ideal for high-volume 4K "
            "batches with cleaner textures than stock 9-step."
        ),
        steps=DEFAULT_STEPS,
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
            "High-detail ~2.25 MP native base without 4K upscaling (12-step ER-SDE/beta, "
            "CFG-free). Eliminates waxy skin and stiff hands for crisp native cinema stills."
        ),
        steps=DEFAULT_STEPS,
        cfg=1.0,
        sampler="er_sde",
        scheduler="beta",
        megapixels=SIZE_PRESETS.megapixels,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="fine-cinema-1280",
        label="Fine Cinema · 1280 tier",
        description=(
            "Balanced ~1.5 MP native cinema canvas without upscaling (12-step ER-SDE/beta, "
            "CFG-free). Fast turnaround with rich lighting and natural material grain."
        ),
        steps=DEFAULT_STEPS,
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
            "Fast ~1 MP (1024 tier) cinema preview without upscaling (12-step ER-SDE/beta, "
            "CFG-free). Best for rapidly testing framings, lighting, and style templates."
        ),
        steps=DEFAULT_STEPS,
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
            "Enables explicit negative-prompt exclusion on Z-Image Turbo: 12-step "
            "ER-SDE/beta with 50% tapered CFG 1.35 (~2.25 MP) to suppress unwanted "
            "elements without highlight blowout."
        ),
        steps=DEFAULT_STEPS,
        cfg=1.35,
        sampler="er_sde",
        scheduler="beta",
        negative_prompt=DEFAULT_Z_IMAGE_NEGATIVE_PROMPT,
        megapixels=SIZE_PRESETS.megapixels,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="fast-1k",
        label="Fast · 1K base",
        description=(
            "Official 9-step Euler/simple 1 MP baseline (CFG-free, no upscaler). "
            "Lowest latency for instant concept drafts."
        ),
        steps=STOCK_STEPS,
        cfg=1.0,
        sampler=SAMPLER,
        scheduler=SCHEDULER,
        megapixels=1.0,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="native-max",
        label="Native Max · 1536 tier",
        description=(
            "Official 9-step Euler/simple at Z-Image's ~2.25 MP upper native tier without "
            "upscaling. Fastest way to inspect full native resolution."
        ),
        steps=STOCK_STEPS,
        cfg=1.0,
        sampler=SAMPLER,
        scheduler=SCHEDULER,
        megapixels=SIZE_PRESETS.megapixels,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="native-4k",
        label="Native + 4K (SeedVR2 + Blend)",
        description=(
            "Official 9-step Euler/simple ~2.25 MP base paired with SeedVR2 + Blend 4K "
            "finishing. Fast stock 4K path when minimal sampling time matters most."
        ),
        steps=STOCK_STEPS,
        cfg=1.0,
        sampler=SAMPLER,
        scheduler=SCHEDULER,
        megapixels=SIZE_PRESETS.megapixels,
        enhancement_preset="seedvr2-blend",
    ),
)
TRANSLATIONS = {
    "zh-CN": {
        DESCRIPTION: (
            "极速创意发散与版式草图主力（1536 级约 5s）：短中英文商业文案准确率出色，"
            "人物比例自然，适合高频出图与前期试稿；不适合严格多主体计数或复杂精微画作。"
        ),
        STEPS_HINT: (
            f"Z-Image Turbo：默认 {DEFAULT_STEPS} 步 ER-SDE/beta（无 CFG）兼顾皮肤与织物细节；"
            f"极速草图可用 {STOCK_STEPS} 步 Euler/simple，需负向排除时开启前 50% 渐退 CFG 1.35。"
        ),
        MODEL_PRESETS[0].label: "电影精微 · 4K（1536 + SeedVR2）",
        MODEL_PRESETS[0].description: (
            "推荐默认极速 4K 电影写实方案：12 步 ER-SDE/beta（无 CFG，1536 级约 2.25 MP）+ "
            "SeedVR2 混合 4K 输出。皮肤毛孔与织物纹理自然，H100 不足 10 秒即可出 4K。"
        ),
        MODEL_PRESETS[1].label: "电影精微 · 4K 快速（1280 + SeedVR2）",
        MODEL_PRESETS[1].description: (
            "最高吞吐量 4K 批量方案：12 步 ER-SDE/beta（无 CFG，1280 级约 1.5 MP）+ "
            "SeedVR2 混合 4K 输出。比原版 9 步更锐净，适合大批量快速出 4K 图。"
        ),
        MODEL_PRESETS[2].label: "电影精微 · 1536 级",
        MODEL_PRESETS[2].description: (
            "约 2.25 MP 高阶原生底图（不做 4K 放大，12 步 ER-SDE/beta 无 CFG）。"
            "显著改善蜡质皮肤与手部僵硬，直出电影质感原图。"
        ),
        MODEL_PRESETS[3].label: "电影精微 · 1280 级",
        MODEL_PRESETS[3].description: (
            "约 1.5 MP 均衡原生电影画布（无放大，12 步 ER-SDE/beta 无 CFG）。"
            "兼顾高速出图与自然光影材质。"
        ),
        MODEL_PRESETS[4].label: "电影精微 · 1K 快速",
        MODEL_PRESETS[4].description: (
            "约 1 MP（1024 级）快速电影预览（无放大，12 步 ER-SDE/beta 无 CFG）。"
            "适合极速筛选构图、光影与电影风格模板。"
        ),
        MODEL_PRESETS[5].label: "电影精微 · 负向引导",
        MODEL_PRESETS[5].description: (
            "为 Z-Image Turbo 启用负向提示词排除能力：12 步 ER-SDE/beta + 前 50% 渐退 CFG 1.35"
            "（约 2.25 MP），有效屏蔽干扰元素且避免高光过曝。"
        ),
        MODEL_PRESETS[6].label: "极速 · 1K 底图",
        MODEL_PRESETS[6].description: (
            "官方 9 步 Euler/simple 1 MP 基线（无 CFG、无放大）。延迟最低，适合即时草图与概念验证。"
        ),
        MODEL_PRESETS[7].label: "原生高阶 · 1536 级",
        MODEL_PRESETS[7].description: (
            "官方 9 步 Euler/simple 在约 2.25 MP 高阶原生分辨率直接生成（无放大），"
            "最快预览原生满画幅效果。"
        ),
        MODEL_PRESETS[8].label: "原生高阶 + 4K（SeedVR2 + 混合）",
        MODEL_PRESETS[8].description: (
            "官方 9 步 Euler/simple 约 2.25 MP 底图搭配 SeedVR2 混合 4K 输出，"
            "适合优先追求原版 9 步极速 4K 渲染。"
        ),
    },
}


DESCRIPTOR = BackendDescriptor(
    backend_id="z_image",
    family="z_image",
    family_label="Z-Image Turbo",
    display_name="Z-Image Turbo",
    description=DESCRIPTION,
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
    default_sampler="er_sde",
    default_scheduler="beta",
    default_steps=DEFAULT_STEPS,
    default_cfg=1,
    size_presets=SIZE_PRESETS,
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
