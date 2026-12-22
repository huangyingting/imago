"""Krea 2 model contract: descriptor, capabilities, and render compiler.

Pure data and planning only; the runtime lives in :mod:`imago.backends.krea2`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from .base import (
    VisualRelayMode,
    SamplingPreset,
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
    WorkflowOption,
    guidance_contracts,
)
from .render_planning import CompiledRender, reference_roles

if TYPE_CHECKING:
    from ..planning import AdapterPlan, DenoiseProgram, SupportsPlanning

BACKEND_ID = "krea2"
SDA_ADAPTER_ID = "diversity.sda"
STYLE_REFERENCE_ADAPTER_ID = "protocol.style-reference"
IDENTITY_ADAPTER_ID = "protocol.identity"

STANDARD = WorkflowOption("standard", "Standard", steps=8, sampler="er_sde", scheduler="simple", cfg=1.0)
FAST_STEPS = 4
EXPLORE_STEPS = 8
FAST = WorkflowOption(
    "fast", f"Fast · {FAST_STEPS}-step distilled", steps=FAST_STEPS, sampler="euler", scheduler="simple",
    cfg=1.0, fixed_steps=True,
)
EXPLORE = WorkflowOption(
    "explore", f"Explore · {EXPLORE_STEPS} steps", steps=EXPLORE_STEPS, sampler="euler", scheduler="simple",
    cfg=1.0, fixed_steps=True, creative_adapters=False,
)
WORKFLOW_HINT = (
    f"Standard keeps the recipe's sampling; Fast uses a fixed {FAST.steps}-step distilled "
    f"program; Explore uses {EXPLORE.steps} steps without LoRAs for wider variation."
)
STEPS_HINT = f"{STANDARD.steps} steps is the tuned default; fewer render sooner, more sharpen detail."
#: Style Reference's fixed step count.
STYLE_REFERENCE_STEPS = 8
#: Denoise programs (each the ``denoise.<program id>`` capability).
FAST_PROGRAM_ID = f"{FAST.id}-{FAST.steps}"
EXPLORE_PROGRAM_ID = f"{EXPLORE.id}-{EXPLORE.steps}"
STYLE_REFERENCE_PROGRAM_ID = f"style-reference-{STYLE_REFERENCE_STEPS}"
#: The request's own sampling, which satisfies ``denoise.standard``.
CONFIGURED_PROGRAM_ID = "configured"


def _style_reference_compatible(entry) -> bool:
    return entry is not None and (entry.kind == "character" or entry.style_reference_compatible)


#: Krea 2 conditions on these Qwen3-VL 4B ``hidden_states``, stacked per token.
TEXT_TAP_LAYERS = (2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35)
#: Krea 2's chat template; ``{}`` takes the prompt.
PROMPT_TEMPLATE = (
    "<|im_start|>system\nDescribe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:<|im_end|>\n"
    "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n"
)
#: Identity Edit's system prompt when the request sets none.
IDENTITY_EDIT_SYSTEM_PROMPT = (
    "Focus exclusively on the reference person's stable facial identity features: "
    "facial structure and proportions, face shape, eyes, eyebrows, nose, lips, "
    "jawline, skin tone, and distinctive facial details. Ignore expression, gaze, "
    "hairstyle, hair color, hair accessories, makeup, jewelry, pose, body, clothing, "
    "background, lighting, camera angle, and composition. Follow the user's generation "
    "prompt for everything except facial identity."
)


#: Identity Edit grounds the prompt on a subject (and optionally a scene)
#: through the bundled identity adapter, without creative LoRAs.
IDENTITY = ReferenceMode(
    "identity", "edit", "Identity Edit",
    (ImageRole("scene"), ImageRole("subject", min=1), ImageRole("subject_mask", mask=True)),
    prompt_prefix=True,
    settings={"sampler_name": "euler", "scheduler": "simple"},
    keeps_lora=lambda entry: False,
)
#: Ostris Style Reference: one or two style images, an 8-step CFG-free
#: program, and only catalogued characters or explicitly compatible LoRAs.
STYLE = ReferenceMode(
    "style", "style_reference", "Style Reference",
    (ImageRole("style", min=1, max=2),),
    settings={
        "workflow": STANDARD.id, "steps": STYLE_REFERENCE_STEPS, "cfg": 1.0, "batch_size": 1,
        "visual_relay_mode": "off", "seed_variance_strength": 0.0,
        "prompt_adherence_strength": 0.0, "prompt_adherence_text_scale": 1.0,
        "negative_guidance_strength": 0.0,
        "run_tiled_redraw": False, "run_color_match": False,
    },
    keeps_lora=_style_reference_compatible,
)
#: Depth structure control from an uploaded image; fidelity adds the
#: identity adapter and a clean source latent.
STRUCTURE = ReferenceMode(
    "structure", "structure_control", "Structure control",
    (ImageRole("structure", min=1),),
    strength=(0.01, 2.0),
    variants=("fast", "fidelity"),
    variant_text={
        "fast": ("Fast", "Preserve composition and pose with visual grounding and Depth."),
        "fidelity": (
            "High fidelity",
            "Also use Identity guidance and a clean source latent to retain the subject more closely.",
        ),
    },
)
VISUAL_RELAY_MODES = {
    "fast": VisualRelayMode("Fast", "Faster. Preserves composition with a reference image and depth guidance."),
    "fidelity": VisualRelayMode(
        "Fidelity", "Slower. Adds identity guidance to preserve the subject more closely.", clean_latent=True,
    ),
}
TRANSLATIONS = {
    "zh-CN": {
        FAST.label: f"快速 · {FAST.steps} 步加速",
        EXPLORE.label: f"探索 · {EXPLORE.steps} 步",
        EXPLORE.id.capitalize(): "探索",
        IDENTITY.label: "身份编辑",
        WORKFLOW_HINT: (
            f"标准保留配方的采样设置；快速使用固定的 {FAST.steps} 步加速程序；"
            f"探索使用 {EXPLORE.steps} 步且不加载 LoRA，以获得更大的变化。"
        ),
        STEPS_HINT: f"{STANDARD.steps} 步是调优后的默认值；更少步数更快，更多步数细节更锐利。",
        STRUCTURE.variant_text["fast"][1]: "通过视觉定位和 Depth 保留构图与姿势。",
        STRUCTURE.variant_text["fidelity"][0]: "高保真",
        STRUCTURE.variant_text["fidelity"][1]: "同时使用身份引导和原图 clean latent，更准确地保留主体。",
        VISUAL_RELAY_MODES["fast"].description: "速度更快；使用参考图和深度引导保留构图。",
        VISUAL_RELAY_MODES["fidelity"].description: "速度较慢；增加身份引导，更准确地保留主体。",
    },
}


def bundled_asset(role: str) -> str:
    """The asset the Krea 2 bundle declares for ``role``, relative to its
    category: the default components (``dit``, ``text_encoder``, ``vae``),
    the adapters (``distillation``, ``diversity``, ``style_reference``,
    ``identity``) and depth control (``depth_control``, ``depth_estimator``)."""
    from ..bundles import required_template_bundle

    return required_template_bundle(BACKEND_ID).component(role).name


CAPABILITIES = (
    CapabilityContract("conditioning.text", 1, "conditioning", "Text-only Qwen conditioning"),
    CapabilityContract(
        "conditioning.identity", 1, "conditioning",
        "Conrad Locke clean-latent Identity Edit conditioning",
    ),
    CapabilityContract("conditioning.structure", 1, "conditioning", "Uploaded structural control"),
    CapabilityContract(
        "conditioning.style-reference", 1, "conditioning",
        "Ostris clean-latent style-reference conditioning",
        allows_creative_adapters=False,
    ),
    CapabilityContract(
        "render.visual-relay", 1, "render", "Two-pass generated-reference visual translation",
    ),
    CapabilityContract("denoise.standard", 1, "denoise", "Configured single-schedule denoising"),
    CapabilityContract(
        f"denoise.{FAST_PROGRAM_ID}", 1, "denoise", "Four-step distilled Euler/simple denoising",
        allowed_conditioning=("text",),
        exact_sampler=FAST.sampler, exact_scheduler=FAST.scheduler, exact_steps=FAST.steps,
    ),
    CapabilityContract(
        f"denoise.{EXPLORE_PROGRAM_ID}", 1, "denoise",
        "Eight-step Euler/simple denoising with SDA on steps zero and one",
        allowed_conditioning=("text",),
        exact_sampler=EXPLORE.sampler, exact_scheduler=EXPLORE.scheduler, exact_steps=EXPLORE.steps,
        allows_creative_adapters=False,
    ),
    CapabilityContract(
        f"denoise.{STYLE_REFERENCE_PROGRAM_ID}", 1, "denoise", "Eight-step Ostris Style Reference denoising",
        allowed_conditioning=("style-reference",),
        exact_steps=STYLE_REFERENCE_STEPS,
        allows_creative_adapters=False,
    ),
    *guidance_contracts(
        GUIDANCE_NONE,
        GUIDANCE_CFG,
        ("krea2_negative", "Weighted-negative guidance on early steps"),
    ),
    *REFINE_CAPABILITIES,
)

#: Sampling combinations benchmarked on Krea 2 for comparisons.
KREA2_SAMPLING_PRESETS = (
    SamplingPreset(
        "best-1mp", "Best at 1 MP", "1 MP 最佳",
        "Natural skin, a solid face, stable geometry, and balanced light.",
        "皮肤自然、面部稳定、结构可靠，光线均衡。",
        "heunpp2", "simple", 1024,
    ),
    SamplingPreset(
        "best-2mp-base", "Best 2 MP base / quality-speed balance", "2 MP 基础最佳 / 质量速度最均衡",
        "Clean anatomy, realistic skin, coherent geometry, and controlled reflections, "
        "with near-leading quality at substantially lower LoRA render time.",
        "人体结构干净、皮肤真实、几何稳定、反射受控，叠加 LoRA 时兼顾高画质和速度。",
        "euler", "beta", 2048,
    ),
    SamplingPreset(
        "best-with-loras", "Best with LoRAs", "叠加 LoRA 最佳",
        "Strong natural detail in hair, skin, hands, eyes, clothing, and hard surfaces.",
        "头发、皮肤、手、眼睛、服装和硬质表面的细节最自然。",
        "exp_heun_2_x0", "sgm_uniform", 2048,
    ),
    SamplingPreset(
        "cleanest", "Cleanest result", "画面最干净",
        "A polished result with very few artifacts and strong fine detail.",
        "伪影很少，画面干净精致，同时保留良好细节。",
        "dpmpp_sde_gpu", "simple", 2048,
    ),
    SamplingPreset(
        "fastest-acceptable", "Fastest acceptable option", "最快实用组合",
        "A softer but clean and stable result when generation time matters.",
        "细节稍柔和，但速度优先时仍能保持干净、稳定。",
        "er_sde", "beta", 2048,
    ),
)


DESCRIPTOR = BackendDescriptor(
    backend_id=BACKEND_ID,
    family="krea2",
    family_label="Krea 2",
    display_name="Krea 2",
    tasks=frozenset({
        "text_to_image", "edit", "style_reference", "visual_relay",
        "structure_control", "refine",
    }),
    features=frozenset({
        "loras", "decode_vae", "seed_variance", "prompt_adherence",
        "negative_guidance",
    }),
    guidance_modes=("none", "cfg", "krea2_negative"),
    cfg_free_tasks=frozenset({"style_reference", "visual_relay", "structure_control"}),
    latent_channels=16,
    latent_downsample=8,
    latent_arch="krea2_16ch",
    reference_modes=(IDENTITY, STYLE, STRUCTURE),
    required_roles=("dit", "text_encoder", "vae"),
    render_stages=("conditioning", "sampling", "decode"),
    resolution=ResolutionPolicy(
        multiple=8,
        task_max_pixels={"visual_relay": 4_300_000, "structure_control": 4_300_000, "edit": 2_000_000},
    ),
    # Whole-frame redraw up to the native canvas; larger canvases redraw in
    # tiles of half the side plus 96 px, in the requested traversal.
    # Measured peak activations at 2048x2048 are ~5 GiB (an untiled WanVAE
    # decode alone takes 1,261 B/px, 4.9 GiB): 2 GiB + 1536 B/px
    # reserves ~8 GiB at 4 MP without evicting resident upscalers on 80 GiB
    # GPUs. Batch images denoise and decode one at a time, so each further
    # image adds only its latents (+0.1 GiB at 2048x2048 batch 6) (issue #220).
    memory=MemoryProfile(decode_per_pixel=1536, extra_per_pixel=128),
    refine_tiling=RefineTiling(
        tile_from_half=96, max_tile=2048, overlap_quarter=(16, 192),
        feather="cosine-full", honors_traversal=True,
    ),
    backend_params=("vae_degrid",),
    samplers=(
        "dpm_2_ancestral", "dpmpp_2s_ancestral", "dpmpp_sde_gpu", "er_sde",
        "euler", "euler_ancestral", "exp_heun_2_x0", "heun", "heunpp2",
        "res_multistep", "sa_solver_pece",
    ),
    schedulers=("beta", "normal", "sgm_uniform", "simple"),
    default_sampler=STANDARD.sampler,
    default_scheduler=STANDARD.scheduler,
    default_steps=STANDARD.steps,
    default_cfg=STANDARD.cfg,
    composer=ComposerPolicy(
        steps_min=6, steps_max=12,
        workflow_param="workflow", workflow_label="Sampling",
        workflow_hint=WORKFLOW_HINT,
        workflows=(STANDARD, FAST, EXPLORE),
        steps_hint=STEPS_HINT,
    ),
    sampling_presets=KREA2_SAMPLING_PRESETS,
    robustness_pairs=(
        ("euler", "beta"), ("heunpp2", "simple"), ("exp_heun_2_x0", "sgm_uniform"), ("dpmpp_sde_gpu", "simple"),
    ),
    visual_relay_modes=VISUAL_RELAY_MODES,
    translations=TRANSLATIONS,
    # Visual relay and structure control condition on an estimated depth map.
    strategy_auxiliary_models={"visual-relay": ("depth",), "structure-control": ("depth",)},
    refine_defaults=RefineDefaults(
        steps=2,
        denoise=0.1,
        sampler="euler",
        scheduler="simple",
        upscale_by=2.0,
        large_canvas_upscale_by=2.0,
        large_canvas_threshold=1536,
        color_match=True,
    ),
    lora_families=("krea2",),
    lora_formats=(
        "peft_transformer", "native_diffusion_model", "kohya_lora_unet", "lokr",
    ),
    local_finetune_assets="configured",
    vision_language=True,
    runtime="imago.backends.krea2:Krea2Backend",
    capabilities=CAPABILITIES,
    render_compiler="imago.backends.krea2_contract:compile_render",
    config_validator="imago.backends.krea2_contract:validate_config",
    checkpoint_signature=CheckpointSignature(any_key=r"^blocks\.\d+\.attn\.qknorm\."),
    checkpoint_prefixes=("krea2-", "krea-"),
    vae_prefixes=("qwen-image-16ch", "wan2.1-vae"),
    license=LicensePolicy(
        license_id="krea-2-community-license",
        commercial_use=True,
        url="https://huggingface.co/krea/Krea-2-Raw",
        terms=(
            "Commercial use is permitted while trailing annual revenue is "
            "below USD 1M; above that an Enterprise License from Krea is required."
        ),
    ),
)


def _direct_only(cfg: SupportsPlanning, label: str) -> None:
    """Rules shared by Krea 2's programs that bypass guidance and finishing
    redraws: Style Reference, structure control and visual relay. Their CFG
    is held to 1 by planning, as ``cfg_free_tasks`` declares."""
    if cfg.batch_size != 1:
        raise ValueError(f"{label} requires batch-size=1")
    if cfg.negative_guidance_strength:
        raise ValueError(f"{label} does not support negative-conditioning guidance")
    if cfg.seed_variance_strength:
        raise ValueError(f"{label} does not support seed variance")
    if cfg.prompt_adherence_strength or cfg.prompt_adherence_text_scale != 1.0:
        raise ValueError(f"{label} requires prompt adherence to be disabled")
    if cfg.run_tiled_redraw:
        raise ValueError(f"{label} does not support tiled redraw")


def _validate_visual_relay(cfg: SupportsPlanning) -> None:
    label = "visual relay"
    if cfg.reference_mode is not None:
        raise ValueError("visual relay cannot be combined with uploaded references")
    _direct_only(cfg, label)
    if not 256 <= cfg.visual_relay_source_longest_side <= 2048:
        raise ValueError("visual-relay-source-longest-side must be between 256 and 2048")
    if cfg.visual_relay_source_longest_side % 32:
        raise ValueError("visual-relay-source-longest-side must be divisible by 32")
    if not 0 <= cfg.visual_relay_grounding_px <= 4096:
        raise ValueError("visual-relay-grounding-px must be between 0 and 4096")
    if not 0 < cfg.visual_relay_depth_strength <= 2:
        raise ValueError("visual-relay-depth-strength must be greater than 0 and at most 2")
    if not 0 <= cfg.visual_relay_clean_reference_boost <= 1000:
        raise ValueError("visual-relay-clean-reference-boost must be between 0 and 1000")
    if cfg.visual_relay_mode == "fidelity" and cfg.visual_relay_clean_reference_boost == 0:
        raise ValueError("visual relay fidelity requires a positive clean-reference boost")


def _selected_adapters(cfg: SupportsPlanning) -> tuple[AdapterPlan, ...]:
    """The request's LoRAs as statically merged adapters, by catalogue role."""
    from ..planning import AdapterPlan

    result = []
    catalog = cfg.resolve_lora_catalog()
    for name, strength in cfg.resolve_loras():
        entry = catalog.get(name)
        if entry is not None and entry.kind == "character":
            role = "character"
        elif entry is not None and entry.style_reference_compatible:
            role = entry.kind
        else:
            role = "creative"
        result.append(AdapterPlan(
            adapter_id=f"{role}.{name}",
            model=name,
            strength=float(strength),
            role=role,
            lifecycle="static-merge",
        ))
    return tuple(result)


def validate_config(cfg: SupportsPlanning) -> None:
    """The service settings Krea 2's Identity Edit owns."""
    if not 0 <= cfg.edit_grounding_px <= 4096:
        raise ValueError("edit-grounding-px must be between 0 and 4096")
    if not 0 <= cfg.edit_subject_boost <= 1000:
        raise ValueError("edit-subject-boost must be between 0 and 1000")
    if not 0 <= cfg.edit_scene_boost <= 1000:
        raise ValueError("edit-scene-boost must be between 0 and 1000")


def compile_render(cfg: SupportsPlanning) -> CompiledRender:
    """Keep Krea2's conditioning, adapters and special schedules unchanged."""
    from ..planning import AdapterPlan, GuidancePlan

    mode = cfg.reference_mode
    roles = reference_roles(cfg)
    identity: tuple[AdapterPlan, ...] = ()
    if cfg.visual_relay_mode != "off":
        _validate_visual_relay(cfg)
        strategy, conditioning, roles = "visual-relay", "relay", ("generated-source",)
    elif mode == STYLE.id:
        if cfg.steps != STYLE_REFERENCE_STEPS:
            raise ValueError(f"Style Reference requires exactly {STYLE_REFERENCE_STEPS} steps")
        _direct_only(cfg, STYLE.label)
        strategy, conditioning = "single-pass", "style-reference"
    elif mode == STRUCTURE.id:
        _direct_only(cfg, "structure control")
        if cfg.reference_variant == "fidelity" and cfg.visual_relay_clean_reference_boost == 0:
            raise ValueError("structure control fidelity requires a positive clean-reference boost")
        strategy, conditioning = "structure-control", "structure"
    elif mode == IDENTITY.id:
        if cfg.run_tiled_redraw:
            raise ValueError("tiled redraw is not supported in identity edit mode")
        strategy, conditioning = "single-pass", "identity"
        identity = (AdapterPlan(
            IDENTITY_ADAPTER_ID, bundled_asset("identity"), 1.0, "protocol", "static-merge",
        ),)
    else:
        strategy, conditioning, roles = "single-pass", "text", ()
    denoise, static, runtime = _denoise_program(
        cfg, strategy, conditioning, _selected_adapters(cfg),
    )
    if strategy != "single-pass" or conditioning == "style-reference":
        guidance = GuidancePlan("none", 1.0)
    elif cfg.negative_guidance_strength:
        guidance = GuidancePlan(
            "krea2_negative",
            denoise.cfg,
            cfg.negative_guidance_strength,
            min(cfg.negative_guidance_steps, denoise.steps),
        )
    else:
        guidance = GuidancePlan("cfg" if denoise.cfg != 1 else "none", denoise.cfg)
    return CompiledRender(
        strategy, conditioning, roles, replace(denoise, guidance=guidance),
        (*static, *identity), runtime,
        denoise_capability="denoise.standard" if denoise.program_id == CONFIGURED_PROGRAM_ID else "",
    )


def _denoise_program(
    cfg: SupportsPlanning,
    strategy: str,
    conditioning: str,
    selected: tuple[AdapterPlan, ...],
) -> tuple[DenoiseProgram, tuple[AdapterPlan, ...], tuple[AdapterPlan, ...]]:
    from ..planning import AdapterPlan, DenoisePhase, DenoiseProgram

    if conditioning == "style-reference":
        if cfg.workflow != STANDARD.id:
            raise ValueError("Style Reference requires the Standard workflow")
        character_adapters = tuple(item for item in selected if item.role == "character")
        if len(character_adapters) > 1 or any(
            item.role not in {"character", "control", "style"} for item in selected
        ):
            raise ValueError(
                "Style Reference supports at most one catalogued character "
                "and only explicitly compatible LoRAs"
            )
        adapter = AdapterPlan(
            STYLE_REFERENCE_ADAPTER_ID, bundled_asset("style_reference"), 1.0,
            "protocol", "static-merge",
        )
        return (
            DenoiseProgram(
                STYLE_REFERENCE_PROGRAM_ID, 1, cfg.sampler_name, cfg.scheduler,
                STYLE_REFERENCE_STEPS, 1.0, (DenoisePhase(0, STYLE_REFERENCE_STEPS),),
            ),
            (*selected, adapter), (),
        )
    if cfg.workflow in {FAST.id, EXPLORE.id}:
        label = "The Fast workflow" if cfg.workflow == FAST.id else "The Explore workflow"
        if cfg.negative_guidance_strength:
            raise ValueError(f"{label} does not support negative guidance")
        if cfg.seed_variance_strength:
            raise ValueError(f"{label} does not support seed variance")
        if cfg.prompt_adherence_strength:
            raise ValueError(f"{label} does not support prompt-adherence shaping")
    if cfg.workflow == FAST.id:
        if strategy != "single-pass":
            raise ValueError("The Fast workflow supports direct single-pass generation only")
        if conditioning != "text":
            raise ValueError("The Fast workflow supports text conditioning only")
        if cfg.run_tiled_redraw:
            raise ValueError("The Fast workflow does not support tiled redraw")
        adapter = AdapterPlan(
            f"distillation.{FAST_PROGRAM_ID}", bundled_asset("distillation"), 1.0, "protocol", "static-merge",
        )
        return (
            DenoiseProgram(
                FAST_PROGRAM_ID, 1, FAST.sampler, FAST.scheduler, FAST.steps, FAST.cfg,
                (DenoisePhase(0, FAST.steps),),
            ),
            (*selected, adapter), (),
        )
    if cfg.workflow == EXPLORE.id:
        if strategy != "single-pass":
            raise ValueError("The Explore workflow supports direct single-pass generation only")
        if conditioning != "text":
            raise ValueError("The Explore workflow supports text conditioning only")
        if cfg.run_tiled_redraw:
            raise ValueError("The Explore workflow does not support tiled redraw")
        if selected:
            raise ValueError("The Explore workflow cannot be combined with creative or protocol LoRAs")
        adapter = AdapterPlan(
            SDA_ADAPTER_ID, bundled_asset("diversity"), 1.0, "scheduled", "runtime-gated",
        )
        return (
            DenoiseProgram(
                EXPLORE_PROGRAM_ID, 1, EXPLORE.sampler, EXPLORE.scheduler, EXPLORE.steps, EXPLORE.cfg,
                (DenoisePhase(0, 2, (SDA_ADAPTER_ID,)), DenoisePhase(2, EXPLORE.steps)),
            ),
            (), (adapter,),
        )
    return (
        DenoiseProgram(
            CONFIGURED_PROGRAM_ID, 1, cfg.sampler_name, cfg.scheduler, cfg.steps, cfg.cfg,
            (DenoisePhase(0, cfg.steps),),
        ),
        selected, (),
    )
