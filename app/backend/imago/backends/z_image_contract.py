"""Z-Image Turbo model contract: descriptor and capabilities.

Pure data only; the runtime lives in :mod:`imago.backends.z_image`.
"""

from __future__ import annotations

from ..limits import BASE_ONLY_PRESET
from .base import (
    MemoryProfile,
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
    guidance_contracts,
)

#: Turbo's one denoise program and the only sampling it takes.
DENOISE_PROGRAM_ID = "z-image-turbo"
SAMPLER = "euler"
SCHEDULER = "simple"

CAPABILITIES = (
    CapabilityContract("conditioning.text", 1, "conditioning", "Qwen3 4B text conditioning"),
    CapabilityContract(
        f"denoise.{DENOISE_PROGRAM_ID}", 1, "denoise",
        "Z-Image Turbo FlowMatch Euler sampling with no CFG",
        allowed_conditioning=("text",),
        exact_sampler=SAMPLER, exact_scheduler=SCHEDULER,
        allows_creative_adapters=False,
    ),
    *guidance_contracts(GUIDANCE_NONE),
    *REFINE_CAPABILITIES,
)

DEFAULT_STEPS = 9
STEPS_HINT = f"Z-Image Turbo: {DEFAULT_STEPS} steps, Euler, no CFG (CFG 1)."
MODEL_PRESETS = (
    ModelPreset(
        id="fast-1k",
        label="Fast · 1K base",
        description="Official 9-step Euler/simple baseline at 1 MP (1024px tier) for fastest throughput.",
        steps=DEFAULT_STEPS,
        cfg=1.0,
        sampler=SAMPLER,
        scheduler=SCHEDULER,
        megapixels=1.0,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="native-max",
        label="Native Max · 1536 tier",
        description="9-step Euler/simple at Z-Image's official upper native tier (~2.25 MP) without upscaling.",
        steps=DEFAULT_STEPS,
        cfg=1.0,
        sampler=SAMPLER,
        scheduler=SCHEDULER,
        megapixels=2.25,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="native-4k",
        label="Native + 4K (SeedVR2 + Blend)",
        description="9-step 1536-tier native base paired with SeedVR2 + Blend 4K finishing.",
        steps=DEFAULT_STEPS,
        cfg=1.0,
        sampler=SAMPLER,
        scheduler=SCHEDULER,
        megapixels=2.25,
        enhancement_preset="seedvr2-blend",
    ),
)
TRANSLATIONS = {
    "zh-CN": {
        STEPS_HINT: f"Z-Image Turbo：{DEFAULT_STEPS} 步，Euler，无 CFG（CFG 1）。",
        MODEL_PRESETS[0].label: "极速 · 1K 底图",
        MODEL_PRESETS[0].description: "官方 9 步 Euler/simple 1 MP（1024 级）基线，出图速度最快。",
        MODEL_PRESETS[1].label: "原生高阶 · 1536 级",
        MODEL_PRESETS[1].description: "9 步 Euler/simple 在 Z-Image 官方高阶原生分辨率（约 2.25 MP）直接生成。",
        MODEL_PRESETS[2].label: "原生高阶 + 4K（SeedVR2 + 混合）",
        MODEL_PRESETS[2].description: "9 步 1536 级原生底图搭配 SeedVR2 + 细节混合 4K 输出。",
    },
}


DESCRIPTOR = BackendDescriptor(
    backend_id="z_image",
    family="z_image",
    family_label="Z-Image Turbo",
    display_name="Z-Image Turbo",
    variant="turbo",
    tasks=frozenset({"text_to_image", "refine"}),
    features=frozenset({"seed_variance"}),
    guidance_modes=("none",),
    latent_channels=16,
    latent_downsample=8,
    latent_arch="flux1_16ch",
    resolution=ResolutionPolicy(multiple=16),
    backend_params=(),
    samplers=(SAMPLER,),
    schedulers=(SCHEDULER,),
    default_sampler=SAMPLER,
    default_scheduler=SCHEDULER,
    default_steps=DEFAULT_STEPS,
    default_cfg=1,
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
        upscale_by=1.5,
        large_canvas_upscale_by=1.0,
        large_canvas_threshold=1536,
        color_match=True,
    ),
    # Single image at a time, cosine ramp inside the 256 px overlap.
    # Measured working memory beyond the weights (issue #220); an untiled
    # FLUX.1 AE decode takes 1,792 B/px on an H100 (7 GiB at 2048x2048).
    memory=MemoryProfile(decode_per_pixel=1920, extra_per_image=2 << 30, reference_bytes=0),
    refine_tiling=RefineTiling(feather="cosine"),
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
