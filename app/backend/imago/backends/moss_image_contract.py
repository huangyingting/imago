"""MOSS-Image model contract: descriptors, capabilities, and sampling profiles.

Pure data only; the runtime lives in :mod:`imago.backends.moss_image`.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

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
    RefineDefaults,
    RefineTiling,
    ResolutionPolicy,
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
class MossSamplingProfile:
    profile_id: str
    program_id: str
    label: str
    steps: int
    fixed_steps: bool
    cfg: float
    sampler: str
    scheduler: str
    megapixels: float
    multiple: int
    uncond_skip_layers: tuple[int, ...]
    uncond_skip_start_percent: float
    uncond_skip_end_percent: float


DEFAULT_MOSS_NEGATIVE_PROMPT = (
    "Amputee, severed hands, severed feet, twisted arms, twisted legs, "
    "multiple arms, multiple thighs, extra fingers, fused fingers, melted limbs, "
    "worst quality, bad anatomy, watermark, jpeg artifacts"
)

UNIVERSAL_MOSS_PROFILE = MossSamplingProfile(
    profile_id="universal",
    program_id="moss-image",
    label="MOSS Universal",
    steps=25,
    fixed_steps=False,
    cfg=3.0,
    sampler="er_sde",
    scheduler="beta",
    megapixels=2.0,
    multiple=32,
    uncond_skip_layers=(),
    uncond_skip_start_percent=0.0,
    uncond_skip_end_percent=0.0,
)
FAST_DMD_MOSS_PROFILE = MossSamplingProfile(
    profile_id="fast-dmd",
    program_id="moss-image-fast-dmd",
    label="MOSS Fast (12-step DMD)",
    steps=12,
    fixed_steps=False,
    cfg=3.0,
    sampler="er_sde",
    scheduler="simple",
    megapixels=1.5,
    multiple=32,
    uncond_skip_layers=(22,),
    uncond_skip_start_percent=0.0,
    uncond_skip_end_percent=0.5,
)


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


STANDARD_LABEL = f"Standard ({UNIVERSAL_MOSS_PROFILE.steps} steps)"
FAST_LABEL = f"Fast · {FAST_DMD_MOSS_PROFILE.steps}-step DMD"
WORKFLOW_LABEL = "MOSS workflow"
WORKFLOW_HINT = (
    f"Standard ({UNIVERSAL_MOSS_PROFILE.steps} steps) is recommended for maximum stability; "
    f"Fast ({FAST_DMD_MOSS_PROFILE.steps}-step DMD) halves sampling time using the built-in "
    f"DMD LoRA at {FAST_DMD_ADAPTER_STRENGTH} strength."
)
STANDARD_STEPS_HINT = (
    f"MOSS Universal: {UNIVERSAL_MOSS_PROFILE.steps} steps, CFG {UNIVERSAL_MOSS_PROFILE.cfg:g}, ER-SDE, "
    f"{UNIVERSAL_MOSS_PROFILE.scheduler} schedule, {UNIVERSAL_MOSS_PROFILE.megapixels:g} MP "
    "(works across all MOSS models)."
)
FAST_STEPS_HINT = (
    f"Fast {FAST_DMD_MOSS_PROFILE.steps}-step DMD: attaches built-in DMD LoRA at "
    f"{FAST_DMD_ADAPTER_STRENGTH:.2f} with CFG {FAST_DMD_MOSS_PROFILE.cfg:g}, ER-SDE, "
    f"{FAST_DMD_MOSS_PROFILE.scheduler} schedule (~4.5s base). Raise steps to 16-20 "
    "when pairing with character LoRAs."
)
DMD_STEPS_HINT = f"MOSS DMD: {DMD_STEPS} steps, no CFG, Euler, shift {SHIFT:g}."
TRANSLATIONS = {
    "zh-CN": {
        STANDARD_LABEL: f"标准（{UNIVERSAL_MOSS_PROFILE.steps} 步推荐）",
        FAST_LABEL: f"快速 · {FAST_DMD_MOSS_PROFILE.steps} 步 DMD",
        WORKFLOW_LABEL: "MOSS 工作流",
        WORKFLOW_HINT: (
            f"标准（{UNIVERSAL_MOSS_PROFILE.steps} 步）为全 MOSS 通用稳定设定；"
            f"快速（{FAST_DMD_MOSS_PROFILE.steps} 步 DMD）自动启用内置 DMD LoRA"
            f"（强度 {FAST_DMD_ADAPTER_STRENGTH}），速度翻倍。"
        ),
        STANDARD_STEPS_HINT: (
            f"MOSS 通用设定：{UNIVERSAL_MOSS_PROFILE.steps} 步，CFG {UNIVERSAL_MOSS_PROFILE.cfg:g}，ER-SDE，"
            f"{UNIVERSAL_MOSS_PROFILE.scheduler} 调度，{UNIVERSAL_MOSS_PROFILE.megapixels:g} MP（全 MOSS 模型通用）。"
        ),
        FAST_STEPS_HINT: (
            f"快速 {FAST_DMD_MOSS_PROFILE.steps} 步 DMD：自动启用内置 DMD LoRA（{FAST_DMD_ADAPTER_STRENGTH:.2f}），"
            f"CFG {FAST_DMD_MOSS_PROFILE.cfg:g}，ER-SDE，{FAST_DMD_MOSS_PROFILE.scheduler} 调度（底图约 4.5s）；"
            "搭配人物 LoRA 时可调高至 16-20 步。"
        ),
    },
}
DMD_TRANSLATIONS = {
    "zh-CN": {DMD_STEPS_HINT: f"MOSS DMD：{DMD_STEPS} 步，无 CFG，Euler，偏移 {SHIFT:g}。"},
}


def moss_profile(model: str | None, workflow: str) -> MossSamplingProfile:
    """Sampling preset for a MOSS workflow; every MOSS checkpoint shares them."""
    del model
    return FAST_DMD_MOSS_PROFILE if workflow == "fast" else UNIVERSAL_MOSS_PROFILE


def _workflow_option(workflow_id: str, label: str, profile: MossSamplingProfile) -> WorkflowOption:
    """The composer's option for ``profile``: its own steps and sampling."""
    return WorkflowOption(
        workflow_id, label, steps=profile.steps, sampler=profile.sampler,
        scheduler=profile.scheduler, fixed_steps=profile.fixed_steps,
    )


CAPABILITIES = (
    CapabilityContract(
        "conditioning.text", 1, "conditioning",
        "Literal Qwen3.5 text and JSON layout conditioning",
    ),
    CapabilityContract(
        f"denoise.{UNIVERSAL_MOSS_PROFILE.program_id}", 1, "denoise",
        "MOSS universal FlowMatch sampling with full-model CFG",
        allowed_conditioning=("text",),
    ),
    CapabilityContract(
        f"denoise.{FAST_DMD_MOSS_PROFILE.program_id}", 1, "denoise",
        f"MOSS {FAST_DMD_MOSS_PROFILE.steps}-step semi-distilled sampling with built-in "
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
    features=frozenset({"loras", "decode_vae"}),
    guidance_modes=("none", "cfg"),
    latent_channels=FLUX2_LATENT_CHANNELS,
    latent_downsample=FLUX2_LATENT_DOWNSAMPLE,
    latent_arch=FLUX2_LATENT_ARCH,
    # Measured working memory beyond the weights (issue #220).
    memory=MemoryProfile(decode_per_pixel=FLUX2_DECODE_PER_PIXEL, extra_per_pixel=256, reference_bytes=0),
    resolution=ResolutionPolicy(multiple=16),
    backend_params=("vae_degrid",),
    samplers=("er_sde", "euler"),
    schedulers=("beta", "simple", "moss"),
    default_sampler=UNIVERSAL_MOSS_PROFILE.sampler,
    default_scheduler=UNIVERSAL_MOSS_PROFILE.scheduler,
    default_steps=UNIVERSAL_MOSS_PROFILE.steps,
    default_cfg=UNIVERSAL_MOSS_PROFILE.cfg,
    composer=ComposerPolicy(
        workflow_param="workflow", workflow_label=WORKFLOW_LABEL,
        workflow_hint=WORKFLOW_HINT,
        workflows=(
            _workflow_option("standard", STANDARD_LABEL, UNIVERSAL_MOSS_PROFILE),
            _workflow_option("fast", FAST_LABEL, FAST_DMD_MOSS_PROFILE),
        ),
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
        upscale_by=1.5,
        large_canvas_upscale_by=1.5,
        large_canvas_threshold=1536,
        color_match=False,
    ),
    minimum_cfg=1,
    # Whole frames up to 2176 x 2176; about four tiles above that, the batch together.
    refine_tiling=RefineTiling(
        whole_frame_max_pixels=4_718_592, tile_from_half=96, overlap_quarter=(16, 192),
        feather="cosine-full", per_image=False, accumulate_on_device=False,
    ),
    required_roles=("dit", "text_encoder", "tokenizer", "vae"),
    render_stages=("conditioning", "sampling", "decode"),
    lora_families=("moss_image",),
    lora_formats=("native_diffusion_model", "peft_transformer", "kohya_lora_unet"),
    default_negative_prompt=DEFAULT_MOSS_NEGATIVE_PROMPT,
    sampling_profile=moss_profile,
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
    features=frozenset({"decode_vae"}),
    guidance_modes=("none",),
    backend_params=("vae_degrid",),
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
    sampling_profile=None,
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
