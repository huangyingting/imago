"""MOSS-Image model contract: descriptors, capabilities, and workflows.

Pure data only; the runtime lives in :mod:`imago.backends.moss_image`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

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
    LicensePolicy,
    ModelPreset,
    RefineDefaults,
    RefineTiling,
    ResolutionPolicy,
    SizePresets,
    WorkflowOption,
    guidance_contracts,
)

#: Text encoder assets the runtime prefers when installed.
INT8_TEXT_ENCODER = "qwen3.5-9b__int8_convrot.safetensors"
BF16_TEXT_ENCODER = "qwen3.5-9b__bf16"
#: Adapter roles the MOSS protocol attaches itself.
BUILTIN_ADAPTER_ROLES = ("protocol", "distillation")
#: The flow-matching shift of every MOSS schedule.
SHIFT = 5.0
#: Longest prompt, chat template included, in Qwen3.5 tokens.
MAX_TEXT_TOKENS = 4096


@dataclass(frozen=True)
class MossProtocol:
    """What one MOSS workflow runs beyond its :class:`WorkflowOption`."""

    #: Recorded in the manifest as the workflow's sampling profile.
    profile_id: str
    #: The denoise program (``denoise.<program_id>`` capability).
    program_id: str
    #: DiT layers the negative (CFG) branch skips, between the two sampling
    #: percentages (inclusive).
    uncond_skip_layers: tuple[int, ...] = ()
    uncond_skip_percent: tuple[float, float] = (0.0, 0.0)


DEFAULT_MOSS_NEGATIVE_PROMPT = (
    "Amputee, severed hands, severed feet, twisted arms, twisted legs, "
    "multiple arms, multiple thighs, extra limbs, extra arms, extra legs, "
    "extra hands, extra feet, missing limbs, floating limbs, disconnected hands, "
    "merged bodies, conjoined limbs, fused arms, fused legs, fused hands, "
    "shared limbs between people, tangled distorted limbs, extra fingers, "
    "missing fingers, fused fingers, mutated hands, backwards elbows, "
    "backwards knees, dislocated joints, melted limbs, anatomically impossible limbs, "
    "worst quality, bad anatomy, watermark, jpeg artifacts"
)
#: Issue #250 anti-roughness / anti-letterbox cinema negative prompt; begins
#: verbatim with ``DEFAULT_MOSS_NEGATIVE_PROMPT`` so the Studio's built-in
#: single- and multi-person anatomy filter stays active.
FINE_CINEMA_NEGATIVE_PROMPT = (
    f"{DEFAULT_MOSS_NEGATIVE_PROMPT}, "
    "letterbox, black bars, cinema bars, harsh digital sharpening, halos, "
    "oversharpened micro-noise, coarse film grain, gritty noise, blotchy rough skin, "
    "posterized shadows, plastic airbrushed skin"
)

#: Every MOSS workflow's framings.
SIZE_PRESETS = SizePresets(megapixels=2.0, multiple=32)
MOSS_CFG = 2.8
FAST_CFG = 3.0
STANDARD_STEPS = 25
FAST_STEPS = 12
#: The protocol of each MOSS workflow, by workflow id.
PROTOCOLS = {
    "standard": MossProtocol("universal", "moss-image"),
    "fast": MossProtocol(
        "fast-dmd", "moss-image-fast-dmd", uncond_skip_layers=(22,), uncond_skip_percent=(0.0, 0.5),
    ),
}


#: The DMD distillation adapter (the DMD bundle's ``adapter`` component): the
#: DMD variant runs it at full strength, the SFT Fast workflow at half.
DMD_ADAPTER_REPO = "lodestones/MOSS-Image-SFT-8-steps-dmd"
DMD_ADAPTER_STRENGTH = 1.0
FAST_DMD_ADAPTER_STRENGTH = 0.5
#: The DMD variant's one fixed program: no CFG, Euler on the MOSS schedule.
DMD_STEPS = 8
DMD_SAMPLER = "euler"
DMD_SCHEDULER = "moss"
DMD_PROGRAM_ID = f"moss-image-dmd-{DMD_STEPS}"


STANDARD_LABEL = f"Standard ({STANDARD_STEPS} steps)"
FAST_LABEL = f"Fast · {FAST_STEPS}-step DMD"
STANDARD = WorkflowOption(
    "standard", STANDARD_LABEL, steps=STANDARD_STEPS, sampler="er_sde", scheduler="beta", cfg=MOSS_CFG,
)
FAST = WorkflowOption("fast", FAST_LABEL, steps=FAST_STEPS, sampler="er_sde", scheduler="simple", cfg=FAST_CFG)
WORKFLOW_LABEL = "MOSS workflow"
WORKFLOW_HINT = (
    f"Standard ({STANDARD.steps} steps) is recommended for maximum stability; "
    f"Fast ({FAST.steps}-step DMD) halves sampling time using the built-in "
    f"DMD LoRA at {FAST_DMD_ADAPTER_STRENGTH} strength."
)
STANDARD_STEPS_HINT = (
    f"MOSS Universal: {STANDARD.steps} steps, CFG {STANDARD.cfg:g}, ER-SDE, "
    f"{STANDARD.scheduler} schedule, {SIZE_PRESETS.megapixels:g} MP "
    "(works across all MOSS models)."
)
FAST_STEPS_HINT = (
    f"Fast {FAST.steps}-step DMD: attaches built-in DMD LoRA at "
    f"{FAST_DMD_ADAPTER_STRENGTH:.2f} with CFG {FAST.cfg:g}, ER-SDE, "
    f"{FAST.scheduler} schedule (~4.5s base). Raise steps to 16-20 "
    "when pairing with character LoRAs."
)
DMD_STEPS_HINT = f"MOSS DMD: {DMD_STEPS} steps, no CFG, Euler, shift {SHIFT:g}."

MODEL_PRESETS = (
    ModelPreset(
        id="fine-cinema-2mp-4k",
        label="Fine Cinema · 4K (2 MP + SeedVR2)",
        description=(
            "Recommended default for 4K cinema photography and multi-person anatomy: "
            "25-step ER-SDE/beta (CFG 2.8, pure model without LoRA) at 2 MP + SeedVR2 + "
            "Blend 4K. ~1.9× faster than 3 MP with strong anatomy and anti-roughness protection."
        ),
        **STANDARD.preset_fields(),
        megapixels=SIZE_PRESETS.megapixels,
        negative_prompt=FINE_CINEMA_NEGATIVE_PROMPT,
        loras=(),
        enhancement_preset="seedvr2-blend",
    ),
    ModelPreset(
        id="fine-cinema-4k",
        label="Fine Cinema · 4K HQ (3 MP + SeedVR2)",
        description=(
            "Maximum-detail 4K cinema render from a 3 MP native base: 25-step ER-SDE/beta "
            "(CFG 2.8, no LoRA) + SeedVR2 + Blend 4K. Best for wide scenes, small faces, "
            "and intricate signage."
        ),
        **STANDARD.preset_fields(),
        megapixels=3.0,
        negative_prompt=FINE_CINEMA_NEGATIVE_PROMPT,
        loras=(),
        enhancement_preset="seedvr2-blend",
    ),
    ModelPreset(
        id="fast-4k",
        label="Fast · 4K (12-step DMD + SeedVR2)",
        description=(
            "High-speed 4K delivery via built-in 12-step DMD acceleration (CFG 3.0, 2 MP) "
            "with cinema negative protection and SeedVR2 + Blend 4K finishing (~3× faster "
            "4K throughput)."
        ),
        **FAST.preset_fields(),
        megapixels=SIZE_PRESETS.megapixels,
        negative_prompt=FINE_CINEMA_NEGATIVE_PROMPT,
        loras=(),
        enhancement_preset="seedvr2-blend",
    ),
    ModelPreset(
        id="fine-cinema-base",
        label="Fine Cinema · 3 MP base",
        description=(
            "Native 3 MP high-detail cinema render without 4K upscaling: 30-step ER-SDE/beta "
            "(CFG 2.8, no LoRA) with anatomy and anti-roughness protection for crisp direct "
            "3 MP output."
        ),
        workflow=STANDARD.id,
        steps=30,
        cfg=STANDARD.cfg,
        sampler=STANDARD.sampler,
        scheduler=STANDARD.scheduler,
        megapixels=3.0,
        negative_prompt=FINE_CINEMA_NEGATIVE_PROMPT,
        loras=(),
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="balanced",
        label="Balanced · 2 MP",
        description=(
            "Classic 2 MP native baseline without 4K upscaling: 25-step ER-SDE/beta (CFG 3.0) "
            "with core anatomy protection. Great for fast 2 MP review or pairing with custom LoRAs."
        ),
        workflow=STANDARD.id,
        steps=STANDARD.steps,
        cfg=3.0,
        sampler=STANDARD.sampler,
        scheduler=STANDARD.scheduler,
        megapixels=SIZE_PRESETS.megapixels,
        negative_prompt=DEFAULT_MOSS_NEGATIVE_PROMPT,
        loras=(),
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="fast-draft",
        label="Fast Draft · 12-step DMD",
        description=(
            "Fastest 2 MP native draft using built-in 12-step DMD acceleration (~4.5s base, "
            "no upscaler). Built for rapid prompt, pose, and composition iteration."
        ),
        **FAST.preset_fields(),
        megapixels=SIZE_PRESETS.megapixels,
        negative_prompt=DEFAULT_MOSS_NEGATIVE_PROMPT,
        loras=(),
        enhancement_preset=BASE_ONLY_PRESET,
    ),
)

DMD_MODEL_PRESETS = (
    ModelPreset(
        id="fast-4k",
        label="Fast + 4K (SeedVR2 + Blend)",
        description=(
            "Recommended default for ultra-fast MOSS 4K: fixed 8-step CFG-free DMD "
            "distillation at 2 MP paired with SeedVR2 + Blend 4K upscaling."
        ),
        steps=DMD_STEPS,
        cfg=1.0,
        sampler=DMD_SAMPLER,
        scheduler=DMD_SCHEDULER,
        megapixels=SIZE_PRESETS.megapixels,
        enhancement_preset="seedvr2-blend",
    ),
    ModelPreset(
        id="fast-2mp",
        label="Fast · 2 MP base",
        description=(
            "Fixed 8-step CFG-free DMD distillation at 2 MP without upscaling. "
            "Lowest-latency MOSS output for instant layout and prompt drafts."
        ),
        steps=DMD_STEPS,
        cfg=1.0,
        sampler=DMD_SAMPLER,
        scheduler=DMD_SCHEDULER,
        megapixels=SIZE_PRESETS.megapixels,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
)

DESCRIPTION = (
    "Fast 2 MP all-rounder (~12s): excels at food macro, interior architecture, 3D vinyl toys, "
    "exact multi-object spatial/counting layouts, and zero-error Chinese e-commerce or App UI. "
    "Photorealistic finetunes may add realistic shading to strict monochrome 2D styles."
)
DMD_DESCRIPTION = (
    "Ultra-fast 8-step CFG-free MOSS distillation at 2 MP: lowest-latency MOSS path for rapid "
    "layout, pose, and prompt drafting without negative prompts."
)
TRANSLATIONS = {
    "zh-CN": {
        DESCRIPTION: (
            "高速 2 MP 全能主力（约 12s）：擅长美食微距、室内建筑、3D 潮玩、严格多主体空间计数"
            "以及零错字中英电商与 App UI；写实微调权重在纯黑白漫画或淡彩绘本中可能带入写实光影。"
        ),
        STANDARD_LABEL: f"标准（{STANDARD.steps} 步推荐）",
        FAST_LABEL: f"快速 · {FAST.steps} 步 DMD",
        WORKFLOW_LABEL: "MOSS 工作流",
        WORKFLOW_HINT: (
            f"标准（{STANDARD.steps} 步）为全 MOSS 通用稳定设定；"
            f"快速（{FAST.steps} 步 DMD）自动启用内置 DMD LoRA"
            f"（强度 {FAST_DMD_ADAPTER_STRENGTH}），速度翻倍。"
        ),
        STANDARD_STEPS_HINT: (
            f"MOSS 通用设定：{STANDARD.steps} 步，CFG {STANDARD.cfg:g}，ER-SDE，"
            f"{STANDARD.scheduler} 调度，{SIZE_PRESETS.megapixels:g} MP（全 MOSS 模型通用）。"
        ),
        FAST_STEPS_HINT: (
            f"快速 {FAST.steps} 步 DMD：自动启用内置 DMD LoRA（{FAST_DMD_ADAPTER_STRENGTH:.2f}），"
            f"CFG {FAST.cfg:g}，ER-SDE，{FAST.scheduler} 调度（底图约 4.5s）；"
            "搭配人物 LoRA 时可调高至 16-20 步。"
        ),
        MODEL_PRESETS[0].label: "电影精微 · 4K（2 MP + SeedVR2）",
        MODEL_PRESETS[0].description: (
            "推荐默认 4K 电影摄影与多人自然构图方案：25 步 ER-SDE/beta（CFG 2.8，纯模型不叠加 LoRA）"
            "2 MP 底图 + SeedVR2 混合 4K 输出。内置肢体与防粗糙负向防护，比 3 MP 快约 1.9 倍。"
        ),
        MODEL_PRESETS[1].label: "电影精微 · 4K 精修（3 MP + SeedVR2）",
        MODEL_PRESETS[1].description: (
            "最高解析力 4K 电影精修方案：25 步 ER-SDE/beta（CFG 2.8，不叠加 LoRA）"
            "3 MP 原生底图 + SeedVR2 混合 4K 输出。适合大场景群像、远景人脸与精细文字招牌。"
        ),
        MODEL_PRESETS[2].label: "极速 · 4K（12 步 DMD + SeedVR2）",
        MODEL_PRESETS[2].description: (
            "内置 12 步 DMD 加速的高速 4K 方案（CFG 3.0，2 MP）搭配电影负向防护与 "
            "SeedVR2 混合 4K 输出，4K 吞吐提速约 3 倍。"
        ),
        MODEL_PRESETS[3].label: "电影精微 · 3 MP 底图",
        MODEL_PRESETS[3].description: (
            "高细节 3 MP 原生电影直出（不做 4K 放大）：30 步 ER-SDE/beta（CFG 2.8，不叠加 LoRA），"
            "内置多人肢体与防粗糙负向防护。"
        ),
        MODEL_PRESETS[4].label: "均衡 · 2 MP 底图",
        MODEL_PRESETS[4].description: (
            "经典 2 MP 原生底图（不做 4K 放大）：25 步 ER-SDE/beta（CFG 3.0）搭配基础肢体防护，"
            "适合快速 2 MP 预览或自由叠加自选 LoRA。"
        ),
        MODEL_PRESETS[5].label: "快速草稿 · 12 步 DMD",
        MODEL_PRESETS[5].description: (
            "内置 12 步 DMD 加速的极速 2 MP 草稿（底图约 4.5s，无放大），"
            "专为高速迭代提示词、姿势与构图而设计。"
        ),
    },
}
DMD_TRANSLATIONS = {
    "zh-CN": {
        DMD_DESCRIPTION: (
            "超高速 8 步无 CFG MOSS 蒸馏版（2 MP）：MOSS 系列最低延迟方案，适合快速验证构图、"
            "姿势与提示词草稿（不支持负向提示词）。"
        ),
        DMD_STEPS_HINT: f"MOSS DMD：{DMD_STEPS} 步，无 CFG，Euler，偏移 {SHIFT:g}。",
        DMD_MODEL_PRESETS[0].label: "极速 + 4K（SeedVR2 + 混合）",
        DMD_MODEL_PRESETS[0].description: (
            "推荐默认极速 MOSS 4K 方案：固定 8 步无 CFG DMD 蒸馏（2 MP 底图）搭配 "
            "SeedVR2 混合 4K 放大，兼顾高分辨率与极致速度。"
        ),
        DMD_MODEL_PRESETS[1].label: "极速 · 2 MP 底图",
        DMD_MODEL_PRESETS[1].description: (
            "固定 8 步无 CFG DMD 蒸馏 2 MP 直出（无后期放大），MOSS 系列最低延迟，"
            "适合即时构图与提示词草稿。"
        ),
    },
}


CAPABILITIES = (
    CapabilityContract(
        "conditioning.text", 1, "conditioning",
        "Literal Qwen3.5 text and JSON layout conditioning",
    ),
    CapabilityContract(
        f"denoise.{PROTOCOLS[STANDARD.id].program_id}", 1, "denoise",
        "MOSS universal FlowMatch sampling with full-model CFG",
        allowed_conditioning=("text",),
    ),
    CapabilityContract(
        f"denoise.{PROTOCOLS[FAST.id].program_id}", 1, "denoise",
        f"MOSS {FAST.steps}-step semi-distilled sampling with built-in "
        f"DMD LoRA at {FAST_DMD_ADAPTER_STRENGTH} strength",
        allowed_conditioning=("text",),
    ),
    *guidance_contracts(GUIDANCE_NONE, GUIDANCE_CFG),
    *REFINE_CAPABILITIES,
)

DESCRIPTOR = BackendDescriptor(
    backend_id="moss_image",
    family="moss_image",
    family_label="MOSS-Image",
    display_name="MOSS-Image SFT",
    description=DESCRIPTION,
    variant="sft",
    tasks=frozenset({"text_to_image", "refine"}),
    features=frozenset({"loras", "decode_vae", "seed_variance"}),
    guidance_modes=("none", "cfg"),
    latent_channels=FLUX2_LATENT_CHANNELS,
    latent_downsample=FLUX2_LATENT_DOWNSAMPLE,
    latent_arch=FLUX2_LATENT_ARCH,
    # Measured working memory beyond the weights (issue #220).
    memory=MemoryProfile(decode_per_pixel=FLUX2_DECODE_PER_PIXEL, extra_per_pixel=256, reference_bytes=0),
    resolution=ResolutionPolicy(multiple=16),
    samplers=("er_sde", "euler"),
    schedulers=("beta", "simple", "moss"),
    default_sampler=STANDARD.sampler,
    default_scheduler=STANDARD.scheduler,
    default_steps=STANDARD.steps,
    default_cfg=STANDARD.cfg,
    size_presets=SIZE_PRESETS,
    model_presets=MODEL_PRESETS,
    composer=ComposerPolicy(
        workflow_param="workflow", workflow_label=WORKFLOW_LABEL,
        workflow_hint=WORKFLOW_HINT,
        workflows=(STANDARD, FAST),
        steps_hint=STANDARD_STEPS_HINT,
        steps_hints={"fast": FAST_STEPS_HINT},
    ),
    translations=TRANSLATIONS,
    refine_defaults=RefineDefaults(
        steps=5,
        denoise=0.2,
        sampler="er_sde",
        scheduler="beta",
        cfg=2.5,
        large_canvas_upscale_by=1.5,
        color_match=False,
    ),
    minimum_cfg=1,
    # Whole frames up to 2176 x 2176; about four tiles above that.
    refine_tiling=RefineTiling(
        whole_frame_max_pixels=4_718_592, tile_from_half=96, overlap_quarter=(16, 192), feather="cosine-full",
    ),
    required_roles=("dit", "text_encoder", "tokenizer", "vae"),
    lora_families=("moss_image",),
    lora_formats=("native_diffusion_model", "peft_transformer", "kohya_lora_unet"),
    default_negative_prompt=FINE_CINEMA_NEGATIVE_PROMPT,
    builtin_adapter_roles=BUILTIN_ADAPTER_ROLES,
    runtime="imago.backends.moss_image:MossBackend",
    capabilities=CAPABILITIES,
    render_compiler="imago.backends.moss_image.planning:compile_render",
    checkpoint_signature=CheckpointSignature(
        all_keys=frozenset({
            "video_embedder.weight", "text_embedder.proj.weight",
            "shared_block_modulation.weight", "video_head_modulation.weight",
        }),
        any_of=frozenset({"layers.0.proj.q.weight", "layers.0.proj.qkv.weight"}),
    ),
    checkpoint_class_names=("MOSSImageTransformer",),
    checkpoint_prefixes=("moss-", "moss_image_"),
    vae_prefixes=FLUX2_VAE_PREFIXES,
    license=LicensePolicy(
        license_id="apache-2.0",
        commercial_use=True,
        url="https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT",
    ),
)

DMD_DESCRIPTOR = replace(
    DESCRIPTOR,
    backend_id="moss_image_dmd",
    display_name="MOSS-Image SFT (8-step DMD)",
    description=DMD_DESCRIPTION,
    variant="dmd",
    tasks=frozenset({"text_to_image"}),
    features=frozenset({"decode_vae", "seed_variance"}),
    guidance_modes=("none",),
    samplers=(DMD_SAMPLER,),
    schedulers=(DMD_SCHEDULER,),
    default_sampler=DMD_SAMPLER,
    default_scheduler=DMD_SCHEDULER,
    default_steps=DMD_STEPS,
    default_cfg=1,
    refine_defaults=None,
    composer=ComposerPolicy(fixed_steps=DMD_STEPS, steps_hint=DMD_STEPS_HINT),
    translations=DMD_TRANSLATIONS,
    required_roles=("dit", "text_encoder", "tokenizer", "vae", "adapter"),
    lora_families=(),
    lora_formats=(),
    default_negative_prompt="",
    size_presets=None,
    model_presets=DMD_MODEL_PRESETS,
    capabilities=(
        CAPABILITIES[0],
        CapabilityContract(
            f"denoise.{DMD_PROGRAM_ID}", 1, "denoise",
            "Managed eight-step MOSS DMD with no CFG",
            allowed_conditioning=("text",),
            exact_sampler=DMD_SAMPLER, exact_scheduler=DMD_SCHEDULER, exact_steps=DMD_STEPS,
            allows_creative_adapters=False,
        ),
        *guidance_contracts(GUIDANCE_NONE),
    ),
    runtime="imago.backends.moss_image:MossDmdBackend",
    render_compiler="imago.backends.moss_image.planning:compile_dmd_render",
    # A standalone finetune uses SFT sampling, never an implicit DMD adapter.
    local_finetunes=False,
)
