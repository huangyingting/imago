"""Built-in model capabilities, independent of model runtime imports."""

from dataclasses import replace

from ..moss_profiles import DEFAULT_MOSS_NEGATIVE_PROMPT, MOSS_WORKFLOWS, moss_profile
from .base import BackendDescriptor, ComposerPolicy, LicensePolicy, RefineDefaults, ResolutionPolicy, WorkflowOption

#: Adapters attached by the model protocol itself, validated as bundle assets.
BUILTIN_ADAPTER_ROLES = ("protocol", "distillation")

KREA2_DESCRIPTOR = BackendDescriptor(
    backend_id="krea2",
    family="krea2",
    display_name="Krea 2",
    tasks=frozenset({
        "text_to_image", "edit", "style_reference", "visual_relay",
        "structure_control", "refine",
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
        "negative_guidance_strength", "negative_guidance_steps", "loras",
    ),
    samplers=(
        "dpm_2_ancestral", "dpmpp_2s_ancestral", "dpmpp_sde_gpu", "er_sde",
        "euler", "euler_ancestral", "exp_heun_2_x0", "heun", "heunpp2",
        "res_multistep", "sa_solver_pece",
    ),
    schedulers=("beta", "normal", "sgm_uniform", "simple"),
    default_sampler="er_sde",
    default_scheduler="simple",
    default_steps=8,
    default_cfg=1,
    composer=ComposerPolicy(steps_min=6, steps_max=12),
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
    records_decode_vae=True,
    local_finetune_assets="configured",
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

MOSS_IMAGE_DESCRIPTOR = BackendDescriptor(
    backend_id="moss_image",
    family="moss_image",
    display_name="MOSS-Image SFT",
    variant="sft",
    tasks=frozenset({"text_to_image", "refine"}),
    guidance_modes=("none", "cfg"),
    latent_channels=128,
    latent_downsample=16,
    latent_arch="flux2_32ch",
    resolution=ResolutionPolicy(multiple=16),
    backend_params=("model", "decode_vae", "steps", "seed", "cfg", "loras", "moss_workflow"),
    samplers=("er_sde", "euler"),
    schedulers=("beta", "simple", "moss"),
    default_sampler="er_sde",
    default_scheduler="beta",
    default_steps=25,
    default_cfg=3,
    composer=ComposerPolicy(
        workflow_param="moss_workflow", workflow_label="MOSS workflow",
        workflow_hint="Standard (25 steps) is recommended for maximum stability; Fast (12-step DMD) halves sampling time using the built-in DMD LoRA at 0.5 strength.",
        workflows=(
            WorkflowOption("standard", "Standard (25 steps)", steps=25, sampler="er_sde", scheduler="beta", fixed_steps=False),
            WorkflowOption("fast", "Fast · 12-step DMD", steps=12, sampler="er_sde", scheduler="simple", fixed_steps=False),
        ),
        steps_hint="MOSS Universal: 25 steps, CFG 3, ER-SDE, beta schedule, 2 MP (works across all MOSS models).",
        steps_hints={
            "fast": "Fast 12-step DMD: attaches built-in DMD LoRA at 0.50 with CFG 3, ER-SDE, simple schedule (~4.5s base). Raise steps to 16-20 when pairing with character LoRAs.",
        },
    ),
    refine_defaults=RefineDefaults(
        steps=25,
        denoise=0.2,
        sampler="er_sde",
        scheduler="beta",
        upscale_by=1.5,
        large_canvas_upscale_by=1.5,
        large_canvas_threshold=1536,
        color_match=False,
        default_cfg=2.5,
    ),
    minimum_cfg=1,
    required_roles=("dit", "text_encoder", "tokenizer", "vae"),
    render_stages=("conditioning", "sampling", "decode"),
    lora_families=("moss_image",),
    lora_formats=("native_diffusion_model", "peft_transformer", "kohya_lora_unet"),
    default_negative_prompt=DEFAULT_MOSS_NEGATIVE_PROMPT,
    sampling_profile=moss_profile,
    sampling_workflows=MOSS_WORKFLOWS,
    builtin_adapter_roles=BUILTIN_ADAPTER_ROLES,
    license=LicensePolicy(
        license_id="apache-2.0",
        commercial_use=True,
        url="https://huggingface.co/OpenMOSS-Team/MOSS-Image-SFT",
    ),
)

MOSS_IMAGE_DMD_DESCRIPTOR = replace(
    MOSS_IMAGE_DESCRIPTOR,
    backend_id="moss_image_dmd",
    display_name="MOSS-Image SFT (8-step DMD)",
    variant="dmd",
    tasks=frozenset({"text_to_image"}),
    guidance_modes=("none",),
    backend_params=("model", "decode_vae", "steps", "seed", "cfg"),
    samplers=("euler",),
    schedulers=("moss",),
    default_sampler="euler",
    default_scheduler="moss",
    default_steps=8,
    default_cfg=1,
    refine_defaults=None,
    composer=ComposerPolicy(fixed_steps=8, steps_hint="MOSS DMD: 8 steps, no CFG, Euler, shift 5."),
    required_roles=("dit", "text_encoder", "tokenizer", "vae", "adapter"),
    lora_families=(),
    lora_formats=(),
    default_negative_prompt="",
    sampling_profile=None,
    sampling_workflows=("standard",),
    # A standalone finetune uses SFT sampling, never an implicit DMD adapter.
    local_finetunes=False,
)

Z_IMAGE_DESCRIPTOR = BackendDescriptor(
    backend_id="z_image",
    family="z_image",
    display_name="Z-Image Turbo",
    variant="turbo",
    tasks=frozenset({"text_to_image", "refine"}),
    guidance_modes=("none",),
    latent_channels=16,
    latent_downsample=8,
    latent_arch="flux1_16ch",
    resolution=ResolutionPolicy(multiple=16),
    backend_params=("model", "steps", "seed", "cfg"),
    samplers=("euler",),
    schedulers=("simple",),
    default_sampler="euler",
    default_scheduler="simple",
    default_steps=9,
    default_cfg=1,
    minimum_cfg=1,
    composer=ComposerPolicy(
        steps_min=4,
        steps_max=16,
        steps_hint="Z-Image Turbo: 9 steps, Euler, no CFG (CFG 1).",
    ),
    refine_defaults=RefineDefaults(
        steps=9,
        denoise=0.35,
        sampler="euler",
        scheduler="simple",
        upscale_by=1.5,
        large_canvas_upscale_by=1.0,
        large_canvas_threshold=1536,
        color_match=True,
    ),
    required_roles=("dit", "text_encoder", "tokenizer", "vae"),
    render_stages=("conditioning", "sample"),
    lora_families=(),
    lora_formats=(),
    license=LicensePolicy(
        license_id="apache-2.0",
        commercial_use=True,
        url="https://huggingface.co/Tongyi-MAI/Z-Image-Turbo",
    ),
    builtin_adapter_roles=BUILTIN_ADAPTER_ROLES,
)

QWEN_IMAGE_DESCRIPTOR = BackendDescriptor(
    backend_id="qwen_image",
    family="qwen_image",
    display_name="Qwen Image 2.1",
    variant="base",
    tasks=frozenset({"text_to_image", "edit", "refine"}),
    guidance_modes=("none", "cfg"),
    latent_channels=64,
    latent_downsample=16,
    latent_arch="qwen_image_64ch_rgba",
    max_references={"edit": 10},
    edit_modes=("instruction", "remove_background"),
    output_alpha=True,
    resolution=ResolutionPolicy(
        multiple=32,
        max_dimension=4_096,
        max_pixels=16_777_216,
    ),
    backend_params=("model", "vae_degrid", "steps", "seed", "cfg", "sampler", "scheduler"),
    samplers=("euler", "er_sde", "res_multistep"),
    schedulers=("simple", "beta", "normal"),
    default_sampler="euler",
    default_scheduler="simple",
    default_steps=25,
    default_cfg=1,
    minimum_cfg=1,
    composer=ComposerPolicy(
        steps_min=4,
        steps_max=50,
        steps_hint="Qwen Image 2.1: 25 steps, Euler, simple schedule, CFG 1 (raise CFG only when using negative prompt).",
    ),
    refine_defaults=RefineDefaults(
        steps=12,
        denoise=0.35,
        sampler="euler",
        scheduler="simple",
        upscale_by=1.5,
        large_canvas_upscale_by=1.0,
        large_canvas_threshold=1536,
        color_match=True,
    ),
    required_roles=("dit", "text_encoder", "vae"),
    render_stages=("conditioning", "sampling", "decode"),
    lora_families=(),
    lora_formats=(),
    license=LicensePolicy(
        license_id="apache-2.0",
        commercial_use=True,
        url="https://huggingface.co/Comfy-Org/Qwen-Image-2.1",
    ),
    builtin_adapter_roles=BUILTIN_ADAPTER_ROLES,
)

IDEOGRAM46_DESCRIPTOR = BackendDescriptor(
    backend_id="ideogram46",
    family="ideogram46",
    display_name="Ideogram 4.6 dev",
    variant="dev",
    tasks=frozenset({"text_to_image", "edit", "refine"}),
    guidance_modes=("none",),
    latent_channels=128,
    latent_downsample=16,
    latent_arch="flux2_32ch",
    max_references={"edit": 10},
    edit_modes=("instruction",),
    edit_preserve_unedited=True,
    resolution=ResolutionPolicy(
        multiple=16,
        max_dimension=8_192,
        max_pixels=16_777_216,
    ),
    backend_params=("model", "vae_degrid", "magic_prompt", "steps", "seed", "cfg", "sampler"),
    samplers=("euler", "res_multistep", "er_sde", "sa_solver_pece"),
    schedulers=("logit_normal",),
    default_sampler="euler",
    default_scheduler="logit_normal",
    default_steps=12,
    default_cfg=1,
    minimum_cfg=1,
    composer=ComposerPolicy(
        steps_min=4,
        steps_max=32,
        steps_hint="Ideogram 4.6 dev: 12 steps, logit-normal schedule, CFG-free (Euler, RES Multistep, ER-SDE, or SA-Solver PECE).",
    ),
    refine_defaults=RefineDefaults(
        steps=12,
        denoise=0.35,
        sampler="euler",
        scheduler="logit_normal",
        upscale_by=1.5,
        large_canvas_upscale_by=1.0,
        large_canvas_threshold=1536,
        color_match=True,
    ),
    required_roles=("dit", "text_encoder", "vae"),
    render_stages=("conditioning", "sampling", "decode"),
    lora_families=(),
    lora_formats=(),
    license=LicensePolicy(
        license_id="ideogram-4-6-non-commercial",
        commercial_use=True,
        url="https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy",
        terms=(
            "Non-commercial use and commercial use under USD 1M trailing annual "
            "revenue; higher revenue requires an Ideogram commercial license."
        ),
    ),
    builtin_adapter_roles=BUILTIN_ADAPTER_ROLES,
)

def composer_for_model(descriptor: BackendDescriptor, model: str) -> dict:
    policy = descriptor.composer
    if descriptor.sampling_profile is None:
        return policy.as_json()
    profile = descriptor.sampling_profile(model, "standard")
    hints = {
        "universal": "MOSS Universal: 25 steps, CFG 3, ER-SDE, beta schedule, 2 MP (works across all MOSS models).",
    }
    # Every workflow preset comes from the model's sampling profile, so the
    # composer never restates steps, samplers, or schedulers per model.
    listed = {option.id: option for option in policy.workflows}
    workflows = []
    for workflow_id in descriptor.sampling_workflows:
        workflow_profile = descriptor.sampling_profile(model, workflow_id)
        workflows.append(replace(
            listed[workflow_id],
            steps=workflow_profile.steps,
            sampler=workflow_profile.sampler,
            scheduler=workflow_profile.scheduler,
            fixed_steps=workflow_profile.fixed_steps,
        ))
    workflows = tuple(workflows)
    return replace(
        policy,
        fixed_steps=profile.steps if profile.fixed_steps else None,
        workflows=workflows,
        steps_hint=hints.get(profile.profile_id, policy.steps_hint),
    ).as_json()


BUILTIN_DESCRIPTORS = {
    descriptor.backend_id: descriptor
    for descriptor in (
        KREA2_DESCRIPTOR, MOSS_IMAGE_DESCRIPTOR, MOSS_IMAGE_DMD_DESCRIPTOR,
        Z_IMAGE_DESCRIPTOR, QWEN_IMAGE_DESCRIPTOR, IDEOGRAM46_DESCRIPTOR,
    )
}
