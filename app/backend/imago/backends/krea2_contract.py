"""Krea 2 model contract: descriptor, capabilities, and render compiler.

Pure data and planning only; the runtime lives in :mod:`imago.backends.krea2`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from .base import (
    GUIDANCE_CFG,
    GUIDANCE_NONE,
    REFINE_CAPABILITIES,
    BackendDescriptor,
    CapabilityContract,
    CheckpointSignature,
    ComposerPolicy,
    LicensePolicy,
    RefineDefaults,
    ResolutionPolicy,
    WorkflowOption,
    guidance_contracts,
)
from .render_planning import CompiledRender, selected_adapters

if TYPE_CHECKING:
    from ..planning import AdapterPlan, DenoiseProgram, SupportsPlanning

SDA_ADAPTER_ID = "diversity.sda"
STYLE_REFERENCE_ADAPTER_ID = "protocol.style-reference"

STANDARD = WorkflowOption("standard", "Standard", steps=8, sampler="er_sde", scheduler="simple", cfg=1.0)
FAST = WorkflowOption(
    "fast", "Fast · 4-step distilled", steps=4, sampler="euler", scheduler="simple", cfg=1.0,
    fixed_steps=True,
)
EXPLORE = WorkflowOption(
    "explore", "Explore · 8 steps", steps=8, sampler="euler", scheduler="simple", cfg=1.0,
    fixed_steps=True, creative_adapters=False,
)


def bundled_adapter(role: str) -> str:
    """The adapter the Krea 2 bundle declares for ``role`` (``distillation``,
    ``diversity`` or ``style_reference``), relative to ``loras``."""
    from ..bundles import template_bundle

    bundle = template_bundle("krea2")
    if bundle is None:
        raise ValueError("Krea 2 requires a declared model bundle")
    return bundle.component(role).name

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
        "denoise.fast-4", 1, "denoise", "Four-step distilled Euler/simple denoising",
        allowed_conditioning=("text",),
        exact_sampler="euler", exact_scheduler="simple", exact_steps=4,
    ),
    CapabilityContract(
        "denoise.explore-8", 1, "denoise",
        "Eight-step Euler/simple denoising with SDA on steps zero and one",
        allowed_conditioning=("text",),
        exact_sampler="euler", exact_scheduler="simple", exact_steps=8,
        allows_creative_adapters=False,
    ),
    CapabilityContract(
        "denoise.style-reference-8", 1, "denoise", "Eight-step Ostris Style Reference denoising",
        allowed_conditioning=("style-reference",),
        exact_steps=8,
        allows_creative_adapters=False,
    ),
    CapabilityContract("review.anatomy", 1, "review", "Qwen anatomy review before expensive finishing"),
    *guidance_contracts(
        GUIDANCE_NONE,
        GUIDANCE_CFG,
        ("krea2_negative", "Weighted-negative guidance on early steps"),
    ),
    *REFINE_CAPABILITIES,
)

DESCRIPTOR = BackendDescriptor(
    backend_id="krea2",
    family="krea2",
    family_label="Krea 2",
    display_name="Krea 2",
    tasks=frozenset({
        "text_to_image", "edit", "style_reference", "visual_relay",
        "structure_control", "refine",
    }),
    features=frozenset({
        "loras", "decode_vae", "anatomy_review", "seed_variance", "prompt_adherence",
        "negative_guidance",
    }),
    guidance_modes=("none", "cfg", "krea2_negative"),
    latent_channels=16,
    latent_downsample=8,
    latent_arch="krea2_16ch",
    max_references={"edit": 2, "style_reference": 2, "structure_control": 1},
    edit_modes=("identity",),
    required_roles=("dit", "text_encoder", "vae"),
    render_stages=("conditioning", "sampling", "decode"),
    resolution=ResolutionPolicy(
        multiple=8,
        task_max_pixels={"visual_relay": 4_300_000, "structure_control": 4_300_000},
        preset_long_side={"edit": 1_408},
    ),
    backend_params=(
        "model", "decode_vae", "vae_degrid", "steps", "cfg", "sampler", "scheduler",
        "negative_guidance_strength", "negative_guidance_steps", "loras", "workflow",
    ),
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
        workflow_hint=(
            "Standard keeps the recipe's sampling; Fast uses a fixed 4-step distilled "
            "program; Explore uses 8 steps without LoRAs for wider variation."
        ),
        workflows=(STANDARD, FAST, EXPLORE),
        steps_hint="8 steps is the tuned default; fewer render sooner, more sharpen detail.",
    ),
    refine_defaults=RefineDefaults(
        steps=2,
        denoise=0.1,
        sampler="euler",
        scheduler="simple",
        upscale_by=2.0,
        large_canvas_upscale_by=2.0,
        large_canvas_threshold=1536,
        color_match=True,
        guidance=True,
    ),
    lora_families=("krea2",),
    lora_formats=(
        "peft_transformer", "native_diffusion_model", "kohya_lora_unet", "lokr",
    ),
    records_decode_vae=True,
    local_finetune_assets="configured",
    vision_language=True,
    runtime="imago.backends.krea2:Krea2Backend",
    capabilities=CAPABILITIES,
    render_compiler="imago.backends.krea2_contract:compile_render",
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


def compile_render(cfg: SupportsPlanning) -> CompiledRender:
    """Keep Krea2's conditioning, adapters and special schedules unchanged."""
    from ..planning import GuidancePlan

    if cfg.style_reference_enabled:
        strategy, conditioning = "single-pass", "style-reference"
        roles = tuple(
            f"style-reference-{index}"
            for index in range(1, len(cfg.style_reference_images) + 1)
        )
    elif cfg.visual_relay_mode != "off":
        strategy, conditioning, roles = "visual-relay", "relay", ("generated-source",)
    elif cfg.structure_control_enabled:
        strategy, conditioning, roles = "structure-control", "structure", ("structure",)
    elif cfg.edit_enabled:
        strategy, conditioning = "single-pass", "identity"
        roles = ("scene", "subject") if cfg.edit_scene_image else ("subject",)
    else:
        strategy, conditioning, roles = "single-pass", "text", ()
    denoise, static, runtime = _denoise_program(
        cfg, strategy, conditioning, selected_adapters(cfg),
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
        static, runtime,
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
            STYLE_REFERENCE_ADAPTER_ID, bundled_adapter("style_reference"), 1.0,
            "protocol", "static-merge",
        )
        return (
            DenoiseProgram(
                "style-reference-8", 1, cfg.sampler_name, cfg.scheduler, 8, 1.0,
                (DenoisePhase(0, 8),),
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
            "distillation.fast-4", bundled_adapter("distillation"), 1.0, "protocol", "static-merge",
        )
        return (
            DenoiseProgram(
                "fast-4", 1, FAST.sampler, FAST.scheduler, FAST.steps, FAST.cfg,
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
            SDA_ADAPTER_ID, bundled_adapter("diversity"), 1.0, "scheduled", "runtime-gated",
        )
        return (
            DenoiseProgram(
                "explore-8", 1, EXPLORE.sampler, EXPLORE.scheduler, EXPLORE.steps, EXPLORE.cfg,
                (DenoisePhase(0, 2, (SDA_ADAPTER_ID,)), DenoisePhase(2, EXPLORE.steps)),
            ),
            (), (adapter,),
        )
    return (
        DenoiseProgram(
            "configured", 1, cfg.sampler_name, cfg.scheduler, cfg.steps, cfg.cfg,
            (DenoisePhase(0, cfg.steps),),
        ),
        selected, (),
    )
