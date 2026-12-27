"""Ideogram 4.6 dev model contract: descriptor and capabilities.

Pure data only; the runtime lives in :mod:`imago.backends.ideogram46`.
"""

from __future__ import annotations

from ..limits import BASE_ONLY_PRESET
from ..models.flux2_vae import (
    FLUX2_DECODE_PER_PIXEL,
    FLUX2_LATENT_ARCH,
    FLUX2_LATENT_CHANNELS,
    FLUX2_LATENT_DOWNSAMPLE,
    FLUX2_VAE_PREFIXES,
)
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

#: The model's one denoise program.
DENOISE_PROGRAM_ID = "ideogram-4.6"

#: Empirically verified negative prompt for Ideogram 4.6 tapered CFG runs
#: (issues #256, #261): suppresses single- and multi-person limb/hand artifacts,
#: oversharpening halos, plastic airbrushing, muddy shadows, and non-photo drift
#: while preserving authentic scene signage and calligraphy.
DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT = (
    "deformed anatomy, distorted limbs, extra fingers, missing fingers, "
    "fused fingers, extra limbs, merged bodies, fused arms, shared limbs between people, "
    "tangled distorted limbs, unnatural hand pose, floating extra hand, "
    "blurry mushy details, coarse noise, oversharpened halos, plastic airbrushed skin, "
    "waxy smooth face, crushed pitch-black shadows, muddy dim face, "
    "overexposed blown-out highlights, watermark, text overlay, "
    "illustration, 3D render, CGI, anime, cartoon"
)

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
        "Ideogram 4.6 dev rectified-flow sampling with resolution-shifted logit-normal schedules and optional tapered CFG",
        allowed_conditioning=("text", "edit"),
        allows_creative_adapters=False,
    ),
    *guidance_contracts(GUIDANCE_NONE, GUIDANCE_CFG),
    *REFINE_CAPABILITIES,
)

DEFAULT_STEPS = 16
DESCRIPTION = (
    "Flagship 2K/4K generalist (~33s at 2K): excels at candid film photography, architecture, "
    "food, luxury logos, bilingual posters, fine art, and concept art. Native structured JSON "
    "captions unlock top lighting and genre fidelity at zero extra cost; tiny Chinese text may "
    "still slip by a character."
)
STEPS_HINT = (
    f"Ideogram 4.6 dev: {DEFAULT_STEPS} steps ER-SDE / logit_normal_detail with 75% tapered "
    "CFG 1.35 is the tuned default; lower to 12 steps for faster 4K or CFG 1 for stock drafts."
)
MODEL_PRESETS = (
    ModelPreset(
        id="fine-cinema-4k",
        label="Fine Cinema · 4K (2K + SeedVR2)",
        description=(
            "Recommended default for 4K cinema, crisp typography, and complex scenes: "
            "16-step ER-SDE + 75% tapered CFG 1.35 at 2K with SeedVR2 + Blend 4K finishing. "
            "Supports negative prompts; ~5× faster and cleaner than direct 4K."
        ),
        steps=DEFAULT_STEPS,
        cfg=1.35,
        sampler="er_sde",
        scheduler="logit_normal_detail",
        long_side=2048,
        size_multiple=32,
        negative_prompt=DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT,
        enhancement_preset="seedvr2-blend",
        toggles={"magic_prompt": False},
    ),
    ModelPreset(
        id="fine-cinema-4k-fast",
        label="Fine Cinema · 4K Fast (12 steps)",
        description=(
            "Faster 4K delivery with strong typography and lighting: 12-step ER-SDE + "
            "75% tapered CFG 1.35 at 2K with SeedVR2 + Blend 4K finishing. Supports negative "
            "prompts with ~20% lower render time."
        ),
        steps=12,
        cfg=1.35,
        sampler="er_sde",
        scheduler="logit_normal_detail",
        long_side=2048,
        size_multiple=32,
        negative_prompt=DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT,
        enhancement_preset="seedvr2-blend",
        toggles={"magic_prompt": False},
    ),
    ModelPreset(
        id="fine-cinema-2k",
        label="Fine Cinema · 2K (CFG 1.35)",
        description=(
            "Direct 2K output without 4K upscaling: 16-step ER-SDE + 75% tapered CFG 1.35 "
            "at 2048px long side. Supports negative prompts, signage fidelity, and "
            "zero-latency structured cinema styles."
        ),
        steps=DEFAULT_STEPS,
        cfg=1.35,
        sampler="er_sde",
        scheduler="logit_normal_detail",
        long_side=2048,
        size_multiple=32,
        negative_prompt=DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT,
        enhancement_preset=BASE_ONLY_PRESET,
        toggles={"magic_prompt": False},
    ),
    ModelPreset(
        id="fine-cinema-4k-direct",
        label="Fine Cinema · 4K Direct (slow)",
        description=(
            "Single-pass 4096px native 4K render without an upscaler (16-step ER-SDE, "
            "tapered CFG 1.35). Best for tiny native text or ultra-fine layout, at ~5× "
            "the render time of 2K + SeedVR2."
        ),
        steps=DEFAULT_STEPS,
        cfg=1.35,
        sampler="er_sde",
        scheduler="logit_normal_detail",
        long_side=4096,
        size_multiple=32,
        negative_prompt=DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT,
        enhancement_preset=BASE_ONLY_PRESET,
        toggles={"magic_prompt": False},
    ),
    ModelPreset(
        id="balanced-2k",
        label="Balanced · 2K native",
        description=(
            "Fast CFG-free 2K baseline (12-step Euler/logit-normal, no negative prompt, "
            "no Magic Prompt). Best for quick 2K composition drafts and literal prompt following."
        ),
        steps=12,
        cfg=1.0,
        sampler="euler",
        scheduler="logit_normal",
        long_side=2048,
        size_multiple=32,
        enhancement_preset=BASE_ONLY_PRESET,
        toggles={"magic_prompt": False},
    ),
    ModelPreset(
        id="magic-2k",
        label="Magic Prompt · 2K",
        description=(
            "Auto-expands short or simple prompts into rich structured descriptions via "
            "Magic Prompt (12-step Euler/logit-normal, CFG-free 2K). Great for quick ideation "
            "from brief prompts."
        ),
        steps=12,
        cfg=1.0,
        sampler="euler",
        scheduler="logit_normal",
        long_side=2048,
        size_multiple=32,
        enhancement_preset=BASE_ONLY_PRESET,
        toggles={"magic_prompt": True},
    ),
    ModelPreset(
        id="native-4k",
        label="Native 4K Direct · 16 steps",
        description=(
            "CFG-free single-pass 4096px native 4K render (16-step RES Multistep, no upscaler "
            "or negative prompt). Produces pure native 4K pixels at high render cost."
        ),
        steps=16,
        cfg=1.0,
        sampler="res_multistep",
        scheduler="logit_normal",
        long_side=4096,
        size_multiple=32,
        enhancement_preset=BASE_ONLY_PRESET,
        toggles={"magic_prompt": False},
    ),
)
TRANSLATIONS = {
    "zh-CN": {
        DESCRIPTION: (
            "旗舰 2K/4K 全能主力（2K 约 33s）：擅长胶片纪实人像、建筑美食、高端 Logo、"
            "中英海报、油画/水彩/科幻原画与高定大片。使用原生结构化 JSON 提示词可零延迟"
            "释放完整光影与题材上限；大号中文精准，极小字号复杂中文偶有单字偏差。"
        ),
        STEPS_HINT: (
            f"Ideogram 4.6 dev：默认 {DEFAULT_STEPS} 步 ER-SDE / logit_normal_detail 搭配前 75% "
            "渐退 CFG 1.35；提速可降至 12 步，快速草稿可改用无 CFG（CFG 1）。"
        ),
        MODEL_PRESETS[0].label: "电影精微 · 4K（2K + SeedVR2）",
        MODEL_PRESETS[0].description: (
            "推荐默认 4K 电影与文字排版方案：16 步 ER-SDE + 前 75% 渐退 CFG 1.35（2K 底图）+ "
            "SeedVR2 混合 4K 输出。支持负向提示词，清晰保留招牌文字，比原生 4K 直出快约 5 倍。"
        ),
        MODEL_PRESETS[1].label: "电影精微 · 4K 快速（12 步）",
        MODEL_PRESETS[1].description: (
            "高速 4K 电影方案：12 步 ER-SDE + 前 75% 渐退 CFG 1.35（2K 底图）+ SeedVR2 混合 4K 输出。"
            "支持负向提示词与精准文字，耗时减少约 20%。"
        ),
        MODEL_PRESETS[2].label: "电影精微 · 原生 2K（CFG 1.35）",
        MODEL_PRESETS[2].description: (
            "原生 2K 直出（不做 4K 放大）：16 步 ER-SDE + 前 75% 渐退 CFG 1.35（2048px 长边），"
            "支持负向提示词、准确招牌文字与零延迟结构化电影风格。"
        ),
        MODEL_PRESETS[3].label: "电影精微 · 原生 4K 直出（慢）",
        MODEL_PRESETS[3].description: (
            "4096px 长边单次原生 4K 渲染（不经过放大器，16 步 ER-SDE + 渐退 CFG 1.35）。"
            "适合极小原生文字与精细版面，耗时约为 2K + SeedVR2 的 5 倍。"
        ),
        MODEL_PRESETS[4].label: "均衡 · 原生 2K",
        MODEL_PRESETS[4].description: (
            "快速无 CFG 2K 基线（12 步 Euler/logit-normal，不启用负向提示词与 Magic Prompt）。"
            "适合快速 2K 构图测试与直白响应提示词。"
        ),
        MODEL_PRESETS[5].label: "Magic Prompt · 2K 智能扩写",
        MODEL_PRESETS[5].description: (
            "开启 Magic Prompt 自动将简短提示词扩写为丰富细节（12 步 Euler/logit-normal，无 CFG 原生 2K）。"
            "适合用一句话快速发散创意。"
        ),
        MODEL_PRESETS[6].label: "原生 4K 直出 · 16 步",
        MODEL_PRESETS[6].description: (
            "无 CFG 单次 4096px 原生 4K 直出（16 步 RES Multistep，无放大器与负向引导）。"
            "纯原生 4K 像素输出，耗时较高。"
        ),
    },
}


DESCRIPTOR = BackendDescriptor(
    backend_id="ideogram46",
    family="ideogram46",
    family_label="Ideogram 4.6",
    vision_language=True,
    display_name="Ideogram 4.6 dev",
    description=DESCRIPTION,
    variant="dev",
    tasks=frozenset({"text_to_image", "edit", "refine"}),
    features=frozenset({"seed_variance"}),
    guidance_modes=("none", "cfg"),
    # The last quarter of the steps runs without CFG to avoid halos.
    cfg_cutoff=0.75,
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
        source_fit="longest_side",
    ),
    backend_params=("magic_prompt", "snapback"),
    samplers=("euler", "res_multistep", "er_sde", "sa_solver_pece"),
    schedulers=("logit_normal", "logit_normal_detail"),
    default_sampler="er_sde",
    default_scheduler="logit_normal_detail",
    default_steps=DEFAULT_STEPS,
    default_cfg=1.35,
    default_negative_prompt=DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT,
    model_presets=MODEL_PRESETS,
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
    ),
    # Measured working memory beyond the weights (issue #220).
    memory=MemoryProfile(
        decode_per_pixel=FLUX2_DECODE_PER_PIXEL, extra_per_pixel=128, min_bytes=4 << 30,
        reference_bytes=512 << 20, reference_per_pixel=256,
    ),
    refine_tiling=RefineTiling(
        overlap_quarter=(32, 256), feather="cosine-full", honors_traversal=True,
    ),
    required_roles=("dit", "text_encoder", "vae"),
    # The bundled Magic Prompt adapter conditions the text encoder.
    builtin_adapter_roles=("prompt",),
    runtime="imago.backends.ideogram46:Ideogram46Backend",
    capabilities=CAPABILITIES,
    render_compiler="imago.backends.ideogram46:compile_render",
    prompt_style_formatter="imago.backends.ideogram46:format_prompt_style",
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
