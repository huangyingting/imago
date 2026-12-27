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
    SizePresets,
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
SIZE_PRESETS = SizePresets(megapixels=1.5, multiple=32)
DEFAULT_QWEN_IMAGE_NEGATIVE_PROMPT = (
    "plastic airbrushed skin, CGI 3D render, oversaturated HDR, flat flash lighting, "
    "extra fingers, extra hands, fused fingers, missing limbs, extra limbs, merged bodies, "
    "fused arms, shared limbs between people, floating objects, floating hands, deformed anatomy, "
    "watermark, text overlay, black bars, letterbox"
)
DESCRIPTION = (
    "Broadest artistic range & top Chinese/bilingual typography engine: excels at 2D anime, "
    "B&W manga with Chinese dialogue, Chinese e-commerce/UI/posters, Song ink, oil painting, "
    "watercolor, sci-fi concept art, couture, 3D toys, and native RGBA cutouts. Casual candid "
    "portraits look flatter than Krea 2 or Ideogram 4.6."
)
STEPS_HINT = (
    f"Qwen Image 2.1: {DEFAULT_STEPS} steps ER-SDE/beta with 75% tapered CFG 1.6 is the tuned "
    "default; raise to 30 steps for dense native 2K scenes or set CFG 1 for fast stock drafts."
)
REMOVE_BACKGROUND_LABEL = "Remove background"
MODEL_PRESETS = (
    ModelPreset(
        id="fine-cinema-4k",
        label="Fine Cinema · 4K Fast (1.5 MP + SeedVR2)",
        description=(
            "Recommended default for 4K illustration, bilingual commercial layouts, and "
            "editorial scenes: 25-step ER-SDE/beta + 75% tapered CFG 1.6 (~1.5 MP) with "
            "SeedVR2 + Blend 4K. Supports negative prompts; ~3× faster than 4 MP."
        ),
        steps=DEFAULT_STEPS,
        cfg=1.6,
        sampler="er_sde",
        scheduler="beta",
        negative_prompt=DEFAULT_QWEN_IMAGE_NEGATIVE_PROMPT,
        megapixels=SIZE_PRESETS.megapixels,
        size_multiple=SIZE_PRESETS.multiple,
        enhancement_preset="seedvr2-blend",
    ),
    ModelPreset(
        id="fine-cinema-2mp-4k",
        label="Fine Cinema · 4K (2 MP + SeedVR2)",
        description=(
            "Higher-resolution 2 MP base with SeedVR2 + Blend 4K finishing (25-step "
            "ER-SDE/beta, 75% tapered CFG 1.6). Extra native structure for dense crowds, "
            "small text, and intricate props (~2.2× faster than 4 MP)."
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
            "Direct ~4 MP native 2K output without 4K upscaling (25-step ER-SDE/beta, "
            "75% tapered CFG 1.6). Best for dense small Chinese text, manga panels, fine art, "
            "and crisp bilingual layouts."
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
            "Maximum native 2K convergence without upscaling (30-step ER-SDE/beta, "
            "75% tapered CFG 1.6, ~4 MP) for dense multi-person scenes, fine fabrics, "
            "hands, and intricate props."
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
            "Fast ~1.5 MP native cinema canvas without 4K upscaling (25-step ER-SDE/beta, "
            "75% tapered CFG 1.6). Keeps negative-prompt control while iterating quickly "
            "on framing and style."
        ),
        steps=DEFAULT_STEPS,
        cfg=1.6,
        sampler="er_sde",
        scheduler="beta",
        negative_prompt=DEFAULT_QWEN_IMAGE_NEGATIVE_PROMPT,
        megapixels=SIZE_PRESETS.megapixels,
        size_multiple=SIZE_PRESETS.multiple,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="native-2k",
        label="Native 2K · ~4 MP",
        description=(
            "Official CFG-free 2K native baseline (25-step Euler/simple, ~4 MP, no "
            "negative prompt). Fast single-pass ~4 MP output when negative guidance is "
            "not needed."
        ),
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
        description=(
            "Fastest CFG-free 1 MP sketch canvas (25-step Euler/simple, no negative "
            "prompt or upscaler). Ideal for rapid layout checks and prompt iteration."
        ),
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
        DESCRIPTION: (
            "题材跨度最广且中文/双语排版最稳的主力：擅长日系动漫、黑白中文漫画、电商主图/"
            "海报/App UI、宋代青绿山水、古典油画、水彩绘本、科幻原画、高定与 3D 潮玩，"
            "原生支持透明背景抠图；日常随拍人像光影相对偏平。"
        ),
        STEPS_HINT: (
            f"Qwen Image 2.1：默认 {DEFAULT_STEPS} 步 ER-SDE/beta 搭配前 75% 渐退 CFG 1.6；"
            "复杂原生 2K 场景可增至 30 步，极速草图可切回无 CFG（CFG 1）。"
        ),
        REMOVE_BACKGROUND_LABEL: "一键去背景",
        MODEL_PRESETS[0].label: "电影精微 · 4K 快速（1.5 MP + SeedVR2）",
        MODEL_PRESETS[0].description: (
            "推荐默认 4K 插画、中英商业排版与电影画面方案：25 步 ER-SDE/beta + 前 75% 渐退 "
            "CFG 1.6（约 1.5 MP）+ SeedVR2 混合 4K 输出。支持负向提示词，比 4 MP 底图快约 3 倍。"
        ),
        MODEL_PRESETS[1].label: "电影精微 · 4K（2 MP + SeedVR2）",
        MODEL_PRESETS[1].description: (
            "更高底图解析力的 4K 电影方案：25 步 ER-SDE/beta + 前 75% 渐退 CFG 1.6（约 2 MP）+ "
            "SeedVR2 混合 4K 输出。适合多人场景、小字招牌与复杂道具，比 4 MP 快约 2.2 倍。"
        ),
        MODEL_PRESETS[2].label: "电影精微 · 原生 2K",
        MODEL_PRESETS[2].description: (
            "约 4 MP 原生 2K 直出（不做 4K 放大）：25 步 ER-SDE/beta + 前 75% 渐退 CFG 1.6，"
            "最适合密集小字中文、漫画分镜、精微画作与高清晰双语排版。"
        ),
        MODEL_PRESETS[3].label: "电影精微 · 2K 精修",
        MODEL_PRESETS[3].description: (
            "原生 2K 最高收敛画质（30 步 ER-SDE/beta + 前 75% 渐退 CFG 1.6，约 4 MP），"
            "适合多人互动、精细织物、手部与复杂道具直出。"
        ),
        MODEL_PRESETS[4].label: "电影精微 · 1.5 MP 快速",
        MODEL_PRESETS[4].description: (
            "约 1.5 MP 电影快渲画布（不做 4K 放大，25 步 ER-SDE/beta + 渐退 CFG 1.6）。"
            "保留负向提示词与电影质感，适合快速试构图与风格。"
        ),
        MODEL_PRESETS[5].label: "原生 2K · 约 4 MP",
        MODEL_PRESETS[5].description: (
            "官方无 CFG 原生 2K 基线（25 步 Euler/simple，约 4 MP，不启用负向提示词）。"
            "无需负向排除时的高速单次 2K 直出。"
        ),
        MODEL_PRESETS[6].label: "轻量 · 1 MP 快速",
        MODEL_PRESETS[6].description: (
            "最快的无 CFG 1 MP 轻量草图（25 步 Euler/simple，无负向引导与放大）。"
            "适合极速构图探索与提示词试错。"
        ),
    },
}


DESCRIPTOR = BackendDescriptor(
    backend_id="qwen_image",
    family="qwen_image",
    family_label="Qwen Image 2.1",
    vision_language=True,
    display_name="Qwen Image 2.1",
    description=DESCRIPTION,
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
            vision_conditioned=True,
        ),
        ReferenceMode(
            "remove_background", "edit", REMOVE_BACKGROUND_LABEL,
            (ImageRole("source", min=1),),
            source_canvas=True, default_prompt=REMOVE_BACKGROUND_PROMPT, alpha_output=True,
            settings={"cfg": 1.0, "negative_prompt": "", "sampler_name": "euler", "scheduler": "simple"},
        ),
    ),
    output_alpha=True,
    resolution=ResolutionPolicy(
        multiple=32,
        max_dimension=4_096,
        max_pixels=16_777_216,
        # The Qwen-Image-2.1 reference spec: the source's aspect at about 1 MP.
        source_fit="area",
        default_source_resolution=1024,
    ),
    backend_params=("vae_degrid",),
    samplers=("euler", "er_sde", "res_multistep"),
    schedulers=("simple", "beta", "normal"),
    default_sampler="er_sde",
    default_scheduler="beta",
    default_steps=DEFAULT_STEPS,
    default_cfg=1.6,
    size_presets=SIZE_PRESETS,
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
    # References add no peak: with one to three 1 MP references and CFG the
    # base-sample peak stayed at 57.7 GiB (text-to-image: 65.1 GiB), set by
    # the decode rather than the prefix K/V the sampling keeps.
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
