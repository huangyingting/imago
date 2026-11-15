"""Built-in model capabilities, independent of model runtime imports."""

from dataclasses import replace

from .base import BackendDescriptor, LicensePolicy, ResolutionPolicy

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
    max_references={"edit": 2, "style_reference": 2, "structure_control": 1},
    resolution=ResolutionPolicy(
        multiple=8,
        task_max_pixels={"visual_relay": 4_300_000, "structure_control": 4_300_000},
        preset_long_side={"edit": 1_408},
    ),
    backend_params=(
        "model", "decode_vae", "steps", "cfg", "sampler", "scheduler",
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
    lora_families=("krea2",),
    lora_formats=(
        "peft_transformer", "native_diffusion_model", "kohya_lora_unet", "lokr",
    ),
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
    tasks=frozenset({"text_to_image"}),
    guidance_modes=("none", "cfg"),
    latent_channels=128,
    latent_downsample=16,
    resolution=ResolutionPolicy(multiple=16),
    backend_params=("model", "steps", "seed", "cfg", "loras", "moss_workflow"),
    samplers=("euler", "er_sde"),
    schedulers=("moss", "beta", "simple"),
    default_sampler="euler",
    default_scheduler="moss",
    default_steps=50,
    default_cfg=3,
    minimum_cfg=1,
    lora_families=(),
    lora_formats=(),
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
    guidance_modes=("none",),
    backend_params=("model", "steps", "seed", "cfg", "loras"),
    samplers=("euler",),
    schedulers=("moss",),
    default_steps=8,
    default_cfg=1,
    lora_formats=(),
)

BUILTIN_DESCRIPTORS = {
    descriptor.backend_id: descriptor
    for descriptor in (
        KREA2_DESCRIPTOR, MOSS_IMAGE_DESCRIPTOR, MOSS_IMAGE_DMD_DESCRIPTOR,
    )
}
