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
    ModelPresetLora,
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
ATMOSPHERIC_PHOTOGRAPHY_LORA = (
    "moss_image/styles/moss-atmospheric-photography__v1.0.0.safetensors"
)

#: Every MOSS workflow's framings.
SIZE_PRESETS = SizePresets(megapixels=2.0, multiple=32)
MOSS_CFG = 3.0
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
FAST = WorkflowOption("fast", FAST_LABEL, steps=FAST_STEPS, sampler="er_sde", scheduler="simple", cfg=MOSS_CFG)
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
        label="Fine Cinema · 4K Fast (2 MP + SeedVR2)",
        description=(
            "Optimal speed + quality 4K cinema recipe (#261): 25-step ER-SDE/beta at 2 MP "
            "(CFG 2.8, subtle 0.15 atmospheric LoRA) paired with SeedVR2 + Blend 4K finishing "
            "— ~1.9× faster than 30-step 3 MP with matching 4K skin and signage detail."
        ),
        workflow=STANDARD.id,
        steps=STANDARD.steps,
        cfg=2.8,
        sampler="er_sde",
        scheduler="beta",
        megapixels=SIZE_PRESETS.megapixels,
        negative_prompt=FINE_CINEMA_NEGATIVE_PROMPT,
        loras=(ModelPresetLora(ATMOSPHERIC_PHOTOGRAPHY_LORA, 0.15),),
        enhancement_preset="seedvr2-blend",
    ),
    ModelPreset(
        id="fine-cinema-4k",
        label="Fine Cinema · 4K HQ (3 MP + SeedVR2)",
        description=(
            "Max-detail 4K cinema recipe (#250, #261): 25-step ER-SDE/beta at 3 MP "
            "(CFG 2.8, light 0.15 atmospheric LoRA) paired with SeedVR2 + Blend 4K finishing "
            "(matches 30–36 steps after SeedVR2 at lower latency)."
        ),
        workflow=STANDARD.id,
        steps=STANDARD.steps,
        cfg=2.8,
        sampler="er_sde",
        scheduler="beta",
        megapixels=3.0,
        negative_prompt=FINE_CINEMA_NEGATIVE_PROMPT,
        loras=(ModelPresetLora(ATMOSPHERIC_PHOTOGRAPHY_LORA, 0.15),),
        enhancement_preset="seedvr2-blend",
    ),
    ModelPreset(
        id="fast-4k",
        label="Fast · 4K (12-step DMD + SeedVR2)",
        description=(
            "Semi-distilled 12-step ER-SDE/simple DMD at 2 MP with cinema negative prompt "
            "and SeedVR2 + Blend 4K finishing (~3× faster 4K throughput, #261)."
        ),
        workflow=FAST.id,
        steps=FAST.steps,
        cfg=FAST.cfg,
        sampler=FAST.sampler,
        scheduler=FAST.scheduler,
        megapixels=SIZE_PRESETS.megapixels,
        negative_prompt=FINE_CINEMA_NEGATIVE_PROMPT,
        loras=(),
        enhancement_preset="seedvr2-blend",
    ),
    ModelPreset(
        id="fine-cinema-base",
        label="Fine Cinema · 3 MP base",
        description=(
            "Issue #250 cinema quality recipe: 3 MP native base, 30 steps, CFG 2.8 "
            "(stronger multi-person anatomy guidance), subtle Atmospheric Photography "
            "LoRA (0.15), and anti-roughness negative prompt."
        ),
        workflow=STANDARD.id,
        steps=30,
        cfg=2.8,
        sampler="er_sde",
        scheduler="beta",
        megapixels=3.0,
        negative_prompt=FINE_CINEMA_NEGATIVE_PROMPT,
        loras=(ModelPresetLora(ATMOSPHERIC_PHOTOGRAPHY_LORA, 0.15),),
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="balanced",
        label="Balanced · 2 MP",
        description="Universal 25-step ER-SDE/beta baseline at 2 MP (CFG 3.0) with built-in anatomy protection.",
        workflow=STANDARD.id,
        steps=STANDARD.steps,
        cfg=STANDARD.cfg,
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
        description="Semi-distilled 12-step ER-SDE/simple workflow at 2 MP for rapid iteration (~4.5s base).",
        workflow=FAST.id,
        steps=FAST.steps,
        cfg=FAST.cfg,
        sampler=FAST.sampler,
        scheduler=FAST.scheduler,
        megapixels=SIZE_PRESETS.megapixels,
        negative_prompt=DEFAULT_MOSS_NEGATIVE_PROMPT,
        loras=(),
        enhancement_preset=BASE_ONLY_PRESET,
    ),
)

DMD_MODEL_PRESETS = (
    ModelPreset(
        id="fast-2mp",
        label="Fast · 2 MP base",
        description="Fixed 8-step CFG-free DMD distillation at 2 MP without post-upscaling.",
        steps=DMD_STEPS,
        cfg=1.0,
        sampler=DMD_SAMPLER,
        scheduler=DMD_SCHEDULER,
        megapixels=SIZE_PRESETS.megapixels,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="fast-4k",
        label="Fast + 4K (SeedVR2 + Blend)",
        description="8-step 2 MP DMD base paired with SeedVR2 + Blend 4K upscaling.",
        steps=DMD_STEPS,
        cfg=1.0,
        sampler=DMD_SAMPLER,
        scheduler=DMD_SCHEDULER,
        megapixels=SIZE_PRESETS.megapixels,
        enhancement_preset="seedvr2-blend",
    ),
)

TRANSLATIONS = {
    "zh-CN": {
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
        MODEL_PRESETS[0].label: "电影精微 · 4K 快速（2 MP + SeedVR2）",
        MODEL_PRESETS[0].description: (
            "实测速度画质兼优 4K 电影方案（#261）：25 步 ER-SDE/beta（2 MP、CFG 2.8、轻度 0.15 氛围 LoRA）"
            "搭配 SeedVR2 + 细节混合 4K 输出，比 30 步 3 MP 快约 1.9 倍且细节相当。"
        ),
        MODEL_PRESETS[1].label: "电影精微 · 4K 精修（3 MP + SeedVR2）",
        MODEL_PRESETS[1].description: (
            "高细节 4K 电影方案（#250、#261）：25 步 ER-SDE/beta（3 MP、CFG 2.8、轻度 0.15 氛围 LoRA）"
            "搭配 SeedVR2 + 细节混合 4K 输出，经 SeedVR2 精修后画质与 30–36 步相当且更快。"
        ),
        MODEL_PRESETS[2].label: "快速 · 4K（12 步 DMD + SeedVR2）",
        MODEL_PRESETS[2].description: (
            "12 步半蒸馏 ER-SDE/simple DMD（2 MP）搭配防粗糙电影负向词与 SeedVR2 + 细节混合 4K，"
            "4K 出图提速约 3 倍（#261）。"
        ),
        MODEL_PRESETS[3].label: "电影精微 · 3 MP 底图",
        MODEL_PRESETS[3].description: "实测电影精细画质方案（#250）：3 MP 原生底图、30 步、CFG 2.8（增强多人肢体约束）、轻度氛围摄影 LoRA（0.15）及防粗糙负向词。",
        MODEL_PRESETS[4].label: "均衡 · 2 MP 基础",
        MODEL_PRESETS[4].description: "通用 25 步 ER-SDE/beta 基础配置，2 MP 原生画布（CFG 3.0）并启用单人及多人肢体防畸变负向保护。",
        MODEL_PRESETS[5].label: "快速草稿 · 12 步 DMD",
        MODEL_PRESETS[5].description: "12 步半蒸馏 ER-SDE/simple 快速方案，2 MP 画布快速出图试错（底图约 4.5s）。",
    },
}
DMD_TRANSLATIONS = {
    "zh-CN": {
        DMD_STEPS_HINT: f"MOSS DMD：{DMD_STEPS} 步，无 CFG，Euler，偏移 {SHIFT:g}。",
        DMD_MODEL_PRESETS[0].label: "极速 · 2 MP 底图",
        DMD_MODEL_PRESETS[0].description: "固定 8 步无 CFG DMD 蒸馏底图（2 MP），不做后期放大。",
        DMD_MODEL_PRESETS[1].label: "极速 + 4K（SeedVR2 + 混合）",
        DMD_MODEL_PRESETS[1].description: "8 步 2 MP DMD 底图搭配 SeedVR2 + 细节混合 4K 放大。",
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
    # Whole frames up to 2176 x 2176; about four tiles above that, the batch together.
    refine_tiling=RefineTiling(
        whole_frame_max_pixels=4_718_592, tile_from_half=96, overlap_quarter=(16, 192),
        feather="cosine-full", per_image=False, accumulate_on_device=False,
    ),
    required_roles=("dit", "text_encoder", "tokenizer", "vae"),
    lora_families=("moss_image",),
    lora_formats=("native_diffusion_model", "peft_transformer", "kohya_lora_unet"),
    default_negative_prompt=DEFAULT_MOSS_NEGATIVE_PROMPT,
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
