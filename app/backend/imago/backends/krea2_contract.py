"""Krea 2 model contract: descriptor, capabilities, and render compiler.

Pure data and planning only; the runtime lives in :mod:`imago.backends.krea2`.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from ..limits import BASE_ONLY_PRESET
from .base import (
    VisualRelayMode,
    SamplingPreset,
    MemoryProfile,
    GUIDANCE_CFG,
    GUIDANCE_NONE,
    REFINE_CAPABILITIES,
    GUIDANCE_EARLY_NEGATIVE,
    BackendDescriptor,
    CapabilityContract,
    CheckpointSignature,
    ComposerPolicy,
    ExpansionPrompt,
    ImageRole,
    LicensePolicy,
    ModelPreset,
    ModelSetting,
    ReferenceMode,
    RefineDefaults,
    RefineTiling,
    ResolutionPolicy,
    WorkflowOption,
    guidance_contracts,
)
from ..models.qwen_chat import chat_template
from .render_planning import (
    AdapterPlan, CompiledRender, DenoisePhase, DenoiseProgram, GuidancePlan, guidance_plan, reference_roles,
)
from .training import (
    Captioner, Checkout, PinnedFile, TrainedAdapter, Trainer, TrainingAsset, TrainingProfile,
)

if TYPE_CHECKING:
    from ..planning import SupportsPlanning

BACKEND_ID = "krea2"
SDA_ADAPTER_ID = "diversity.sda"
STYLE_REFERENCE_ADAPTER_ID = "protocol.style-reference"
IDENTITY_ADAPTER_ID = "protocol.identity"
#: The flow-matching shift of every Krea 2 schedule.
SHIFT = 1.15

#: Zero-cost prompt adherence conditioning strength tuned on H100 NVL (issue #263).
DEFAULT_PROMPT_ADHERENCE_STRENGTH = 0.4

STANDARD = WorkflowOption("standard", "Standard", steps=8, sampler="er_sde", scheduler="beta", cfg=1.0)
FAST_STEPS = 4
EXPLORE_STEPS = 8
#: Guidance and conditioning shaping the fixed programs were not tuned with.
_FIXED_PROGRAM_UNSUPPORTED = frozenset({"negative_guidance", "seed_variance", "prompt_adherence"})
FAST = WorkflowOption(
    "fast", f"Fast · {FAST_STEPS}-step distilled", steps=FAST_STEPS, sampler="euler", scheduler="simple",
    cfg=1.0, fixed_steps=True, unsupported=_FIXED_PROGRAM_UNSUPPORTED,
)
EXPLORE = WorkflowOption(
    "explore", f"Explore · {EXPLORE_STEPS} steps", steps=EXPLORE_STEPS, sampler="euler", scheduler="simple",
    cfg=1.0, fixed_steps=True, creative_adapters=False, unsupported=_FIXED_PROGRAM_UNSUPPORTED,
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


#: Krea 2 conditions on the outputs of these Qwen3-VL 4B decoder layers
#: (``hidden_states`` 2, 5, ..., 35), stacked per token.
TEXT_DECODER_LAYERS = tuple(range(1, 36, 3))
#: The system turn of Krea 2's chat template.
PROMPT_SYSTEM = (
    "Describe the image by detailing the color, shape, size, texture, "
    "quantity, text, spatial relationships of the objects and background:"
)
#: Krea 2's chat template; ``{}`` takes the prompt.
PROMPT_TEMPLATE = chat_template(system=PROMPT_SYSTEM)
#: Prepended once to Identity Edit prompts unless the configuration sets its
#: own edit prompt prefix.
IDENTITY_EDIT_PROMPT_PREFIX = (
    "Use only the reference person's facial identity for the main female character"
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
#: Longest side Identity Edit grounds references at (0 keeps their size).
EDIT_GROUNDING_PX = 512
VISUAL_RELAY_GROUNDING_SYSTEM_PROMPT = (
    "Use the reference image only for scene geometry, composition, identities, "
    "poses, expressions, and object placement. Render the requested target "
    "medium instead of reproducing a picture, poster, canvas, border, or frame."
)
#: Operator settings of Identity Edit, structure control and visual relay.
SETTINGS = (
    ModelSetting("edit_subject_boost", 1.0, "target-to-subject-reference attention multiplier"),
    ModelSetting("edit_scene_boost", 1.0, "target-to-scene-reference multiplier in two-reference edits"),
    ModelSetting("edit_grounding_px", EDIT_GROUNDING_PX, "image-grounding longest-side cap; 0 keeps native resolution"),
    ModelSetting("edit_system_prompt", "", "optional image-grounding system prompt override"),
    ModelSetting("visual_relay_source_longest_side", 1024, "maximum source-intermediate side length"),
    ModelSetting("visual_relay_grounding_px", 1024, "image-grounding longest-side cap for the source intermediate"),
    ModelSetting(
        "visual_relay_grounding_system_prompt", VISUAL_RELAY_GROUNDING_SYSTEM_PROMPT,
        "system instruction for target-medium grounding",
    ),
    ModelSetting("visual_relay_depth_strength", 1.0, "depth control adapter strength"),
    ModelSetting(
        "visual_relay_clean_reference_boost", 0.5, "fidelity-mode attention multiplier for the clean source latent",
    ),
)
IDENTITY = ReferenceMode(
    "identity", "edit", "Identity Edit",
    (ImageRole("scene"), ImageRole("subject", min=1), ImageRole("subject_mask", mask=True)),
    prompt_prefix=IDENTITY_EDIT_PROMPT_PREFIX,
    settings={"sampler_name": "euler", "scheduler": "simple"},
    keeps_lora=lambda entry: False,
)
#: Ostris Style Reference: one or two style images, an 8-step CFG-free
#: program, and only catalogued characters or explicitly compatible LoRAs.
STYLE = ReferenceMode(
    "style", "style_reference", "Style Reference",
    (ImageRole("style", min=1, max=2),),
    prompt_reference_template="Picture {index}",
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
    settings={"prompt_adherence_strength": 0.0, "prompt_adherence_text_scale": 1.0},
)
VISUAL_RELAY_MODES = {
    "fast": VisualRelayMode("Fast", "Faster. Preserves composition with a reference image and depth guidance."),
    "fidelity": VisualRelayMode(
        "Fidelity", "Slower. Adds identity guidance to preserve the subject more closely.", clean_latent=True,
    ),
}
MODEL_PRESETS = (
    ModelPreset(
        id="detail-4k",
        label="Detail · 4K (SeedVR2 + Blend)",
        description=(
            "Recommended default for highest-detail 4K output: tuned 8-step ER-SDE/beta 2K base "
            "(2048px long side) with zero-cost prompt adherence (0.4), paired with SeedVR2 + Blend "
            "4K finishing for sharp textures and faithful lighting."
        ),
        workflow=STANDARD.id,
        steps=STANDARD.steps,
        cfg=STANDARD.cfg,
        sampler=STANDARD.sampler,
        scheduler=STANDARD.scheduler,
        long_side=2048,
        prompt_adherence_strength=DEFAULT_PROMPT_ADHERENCE_STRENGTH,
        enhancement_preset="seedvr2-blend",
    ),
    ModelPreset(
        id="fast-4k",
        label="Fast · 4K (1664px + SeedVR2)",
        description=(
            "Speed-optimized 4K pipeline: 8-step ER-SDE/beta at 1664px long side with zero-cost "
            "prompt adherence (0.4) plus SeedVR2 + Blend 4K finishing. ~34% faster base render "
            "with near-identical 4K output quality."
        ),
        workflow=STANDARD.id,
        steps=STANDARD.steps,
        cfg=STANDARD.cfg,
        sampler=STANDARD.sampler,
        scheduler=STANDARD.scheduler,
        long_side=1664,
        prompt_adherence_strength=DEFAULT_PROMPT_ADHERENCE_STRENGTH,
        enhancement_preset="seedvr2-blend",
    ),
    ModelPreset(
        id="standard-2k",
        label="Standard · 2K base",
        description=(
            "Tuned 8-step ER-SDE/beta 2K baseline (2048px long side) with zero-cost prompt "
            "adherence (0.4) and no 4K upscaling. Balanced speed and sharpness for everyday "
            "2K renders and LoRA workflows."
        ),
        workflow=STANDARD.id,
        steps=STANDARD.steps,
        cfg=STANDARD.cfg,
        sampler=STANDARD.sampler,
        scheduler=STANDARD.scheduler,
        long_side=2048,
        prompt_adherence_strength=DEFAULT_PROMPT_ADHERENCE_STRENGTH,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="fast-4step",
        label="Fast · 4-step draft",
        description=(
            "Fixed 4-step distilled Euler/simple draft at 2048px long side without upscaling. "
            "Cuts render time in half for rapid composition and prompt exploration."
        ),
        workflow=FAST.id,
        steps=FAST.steps,
        cfg=FAST.cfg,
        sampler=FAST.sampler,
        scheduler=FAST.scheduler,
        long_side=2048,
        prompt_adherence_strength=0.0,
        enhancement_preset=BASE_ONLY_PRESET,
    ),
    ModelPreset(
        id="explore",
        label="Explore · 8-step diverse",
        description=(
            "Fixed 8-step SDA diversity program without creative LoRAs. Widens visual and "
            "compositional variety across seeds when brainstorming new directions."
        ),
        workflow=EXPLORE.id,
        steps=EXPLORE.steps,
        cfg=EXPLORE.cfg,
        sampler=EXPLORE.sampler,
        scheduler=EXPLORE.scheduler,
        long_side=2048,
        prompt_adherence_strength=0.0,
        loras=(),
        enhancement_preset=BASE_ONLY_PRESET,
    ),
)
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
        VISUAL_RELAY_MODES["fidelity"].label: "高保真转换",
        VISUAL_RELAY_MODES["fast"].description: "速度更快；使用参考图和深度引导保留构图。",
        VISUAL_RELAY_MODES["fidelity"].description: "速度较慢；增加身份引导，更准确地保留主体。",
        MODEL_PRESETS[0].label: "细节 · 4K（SeedVR2 + 混合）",
        MODEL_PRESETS[0].description: (
            "推荐默认高细节 4K 方案：调优 8 步 ER-SDE/beta 原生 2K 底图（2048px 长边）"
            "叠加零耗时提示词遵循增强（0.4），搭配 SeedVR2 + 混合 4K 输出，纹理锐利、光影扎实。"
        ),
        MODEL_PRESETS[1].label: "快速 · 4K（1664px + SeedVR2）",
        MODEL_PRESETS[1].description: (
            "速度优先 4K 方案：8 步 ER-SDE/beta 在 1664px 长边叠加零耗时提示词遵循增强（0.4），"
            "再经 SeedVR2 + 混合放大至 4K；底图提速约 34%，4K 观感接近 2K 底图方案。"
        ),
        MODEL_PRESETS[2].label: "标准 · 2K 底图",
        MODEL_PRESETS[2].description: (
            "调优 8 步 ER-SDE/beta 原生 2K 基线（2048px 长边，零耗时提示词遵循 0.4，无后期放大），"
            "兼顾速度与质感，适合日常 2K 出图与常规 LoRA 搭配。"
        ),
        MODEL_PRESETS[3].label: "极速 · 4 步草稿",
        MODEL_PRESETS[3].description: (
            "固定 4 步蒸馏 Euler/simple 极速草稿（2048px 长边，无放大），"
            "渲染耗时减半，适合快速探索构图与提示词。"
        ),
        MODEL_PRESETS[4].label: "探索 · 8 步多样化",
        MODEL_PRESETS[4].description: (
            "固定 8 步 SDA 多样化采样（不加载创意 LoRA），显著拓宽不同随机种子间的视觉与构图变化，"
            "适合创意发散。"
        ),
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
        GUIDANCE_EARLY_NEGATIVE,
    ),
    *REFINE_CAPABILITIES,
)

#: Krea's official prompt-expansion instructions; every vision-language
#: encoder that expands a theme for the service follows them.
_EXPANSION_INSTRUCTIONS = """You are an expert prompt engineer for text-to-image models. Your task is to expand the user's prompt into a highly effective image-generation prompt.

Think step by step about the request before writing the answer:
- What is the subject and mood?
- What visual styles, mediums, and lighting options would fit? Consider two or three alternatives and pick the one that best serves the caption.
- What composition, framing, and grounded details will help the text-to-image model?

Then output a single expanded prompt paragraph.

Follow these rules strictly:
1. **Faithfulness First:** Preserve all original subjects, actions, colors, and spatial relationships. Do not add new objects, props, characters, or animals unless the user clearly implies them.
2. **Practical T2I Structure:** Write a prompt that a text-to-image model can parse cleanly. Group subjects with their own attributes and actions. Use grounded phrasing for poses, interactions, and spatial layout.
3. **Style Planning Stays Internal:** Use your internal reasoning to choose style, medium, framing, and lighting. Do not emit planning tags or wrappers in the visible answer body.
4. **Text Rendering:** If the user requests visible text, quotes, labels, or typography, specify the exact text clearly and wrap requested words in quotes.
5. **Avoid Over-Specification:** Do not invent highly specific clothing, colors, materials, or scene details unless the input supports them.
6. **Structure:** Write one cohesive paragraph after the thinking block. No bullets, JSON, or markdown.
7. **Respect Existing Detail:** If the user's prompt is already detailed, lightly polish and finalize rather than heavily expanding — preserve their phrasing and direction.
8. **Respect the Human Form:** Treat depictions of people with dignity. Assume clothing covers genitals and intimate anatomy.
9. **Preserve User Medium:** When the user explicitly requests a medium (e.g. "photo of", "photograph of", "illustration of", "painting of", "sketch of", "3D render of"), honor it. Do not pivot to a different medium to avoid difficulty — match the user's stated intent.
""".strip()
EXPANSION_PROMPT = ExpansionPrompt(
    _EXPANSION_INSTRUCTIONS,
    source=(
        "https://github.com/krea-ai/krea-2/blob/"
        "db3984fbc6e13b34c0064990fc2d95ac64d00058/docs/expansion.txt"
    ),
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


# -- Character LoKR training ---------------------------------------------------
# What ``app/training`` needs to train Krea 2 adapters (see
# :mod:`imago.backends.training`). Fizgig prepares and captions every dataset
# and is one trainer; a pinned OneTrainer fork running the public
# GirlsLike-Krea2 recipe is the default trainer.

_TRAINING_REPOSITORY = "Comfy-Org/Krea-2"
_ONETRAINER_CONFIG = {
    "__version": 11,
    "training_method": "LORA",
    "model_type": "KREA_2",
    "workspace_dir": "$workspace",
    "cache_dir": "$cache",
    "base_model_name": "$base_model",
    "output_dtype": "BFLOAT_16",
    "output_model_format": "COMFY_LORA",
    "output_model_destination": "$output",
    "concept_file_name": "$concepts",
    "concepts": None,
    "continue_last_backup": False,
    "prevent_overwrites": False,
    "include_train_config": "COMPACT",
    "validation": False,
    "tensorboard": True,
    "clear_cache_before_training": False,
    "latent_caching": True,
    "aspect_ratio_bucketing": True,
    "resolution": "$resolution",
    "epochs": "$epochs",
    "batch_size": 1,
    "gradient_accumulation_steps": 1,
    "dataloader_threads": 1,
    "train_dtype": "BFLOAT_16",
    "fallback_train_dtype": "BFLOAT_16",
    "learning_rate": 0.0003,
    "learning_rate_scheduler": "CONSTANT",
    "learning_rate_warmup_steps": 0.0,
    "timestep_distribution": "NEG_SQUARE",
    "peft_type": "LOKR",
    "lokr_dim": 100000,
    "lora_alpha": 100000.0,
    "lokr_decompose_factor": 24,
    "lokr_full_matrix": False,
    "lokr_vec_trick": True,
    "lora_weight_dtype": "BFLOAT_16",
    "compile": True,
    "transformer": {
        "__version": 0,
        "weight_dtype": "INT_W8A8",
        "gradient_checkpointing": True,
        "offload_fraction": 0.4,
    },
    "optimizer": {
        "__version": 0,
        "optimizer": "AUTOMAGIC3",
        "fused_back_pass": True,
        "stochastic_rounding": True,
        "eps": 1e-30,
        "weight_decay": 0.0,
        "use_schedulefree": False,
    },
    "backup_after": "$backup_every",
    "backup_after_unit": "EPOCH",
    "backup_before_save": True,
    "rolling_backup": "$rolling_backup",
    "rolling_backup_count": "$rolling_backup_count",
    "save_every": 0,
    "save_every_unit": "NEVER",
    "sample_after": 0,
    "sample_after_unit": "NEVER",
    "samples": [],
    "save_filename_prefix": "$filename_prefix",
}
_ONETRAINER_CONCEPT = {
    "__version": 2,
    "name": "$name",
    "path": "$images",
    "seed": "$seed",
    "enabled": True,
    "type": "STANDARD",
    "include_subdirectories": False,
    "image_variations": 1,
    "text_variations": 1,
    "balancing": 1.0,
    "balancing_strategy": "REPEATS",
    "loss_weight": 1.0,
    "image": {
        "__version": 0,
        "enable_crop_jitter": False,
        "enable_random_flip": False,
    },
    "text": {
        "__version": 0,
        "prompt_source": "sample",
        "prompt_path": "",
        "enable_tag_shuffling": False,
        "tag_dropout_enable": False,
    },
}

TRAINING = TrainingProfile(
    resolution=(1024, 1024),
    assets=(
        TrainingAsset("raw_dit", file=PinnedFile(
            _TRAINING_REPOSITORY, "5ea0b6cb7e43749e5202aed076e8ecbe04d2deee",
            "diffusion_models/krea2_raw_bf16.safetensors", 26_283_332_608,
            "f99bb0ff8e362b77342bc4994e0c50906fe7ef7074864b181b7d48d2fa6d03d7",
        )),
        TrainingAsset("turbo_lora", file=PinnedFile(
            _TRAINING_REPOSITORY, "67751d8bd092b59c4398ad05634d605f1d8b6a2f",
            "loras/krea2_turbo_lora_rank_64_bf16.safetensors", 469_423_778,
            "db8c5bae0a415d448da9d842111d6e51f7d32e47143a3118eb267e5c4773de87",
        )),
        TrainingAsset("vae", bundle_role="vae"),
        # Fizgig captions with, and caches text from, the FP8 Qwen3-VL build.
        TrainingAsset("text_encoder", file=PinnedFile(
            _TRAINING_REPOSITORY, "4aa0eed112bd2780ceea37583edbdcd2df6c2c09",
            "text_encoders/qwen3vl_4b_fp8_scaled.safetensors", 5_242_467_968,
            "54bd5144df0bbc25dd6ccadfcb826b521445a1b06ae5a42570bdd2974ca87094",
        )),
    ),
    toolkit=Checkout(
        "https://github.com/shootthesound/Fizgig.git", "f320f2b301904114b4b7ebac8ff3ac068c079f01",
    ),
    captioner=Captioner("qwen", "text_encoder"),
    adapter=TrainedAdapter("lokr", module_prefix="diffusion_model."),
    trainers=(
        Trainer(
            "onetrainer",
            # The GirlsLike compatibility fork; its output metadata names the
            # local branch.
            Checkout(
                "https://github.com/ifmylove2011/OneTrainer.git",
                "0bba10c8c7cc795fade3e0c7492b9937f36b7152",
                branch="krea2_lora",
            ),
            {
                "preset": "training_presets/krea2_lokr_xxx_am_full24.json",
                # Editable dependencies the fork's installer expects.
                "dependencies": [
                    {
                        "name": "diffusers",
                        "repository": "https://github.com/huggingface/diffusers.git",
                        "revision": "1ffa4236a48af8d1d2eaeed6c84027af19acfc39",
                    },
                    {
                        "name": "mgds",
                        "repository": "https://github.com/Nerogar/mgds.git",
                        "revision": "3a6994ad18a490acc4f3876658167525b7d88da7",
                    },
                    {
                        "name": "muon-optimizer",
                        "repository": "https://github.com/KellerJordan/Muon.git",
                        "revision": "f90a42b28e00b8d9d2d05865fe90d9f39abcbcbd",
                    },
                ],
                # OneTrainer trains from the Diffusers snapshot of Krea-2-Raw.
                "base_model": {
                    "repository": "krea/Krea-2-Raw",
                    "revision": "6b0ece7fffb640c5e3bcbe0a7f10f66b8e60a603",
                    "directory": "Krea-2-Raw",
                    "files": [
                        "model_index.json",
                        "transformer/config.json",
                        "vae/config.json",
                        "text_encoder/config.json",
                    ],
                },
                "config": _ONETRAINER_CONFIG,
                "concept": _ONETRAINER_CONCEPT,
                # Saved values a backup must share with the recipe to resume.
                "recipe_keys": [
                    "training_method", "model_type", "base_model_name", "epochs",
                    "batch_size", "gradient_accumulation_steps", "train_dtype",
                    "resolution", "learning_rate", "learning_rate_scheduler",
                    "timestep_distribution", "peft_type", "lokr_dim", "lora_alpha",
                    "lokr_decompose_factor", "lokr_full_matrix", "lokr_vec_trick",
                    "transformer.weight_dtype", "optimizer.optimizer",
                    "optimizer.fused_back_pass",
                ],
                # The adapter's metadata: its architecture and the recipe
                # values its embedded configuration must carry.
                "metadata": {
                    "architecture": "Krea-2/lora",
                    "config_keys": [
                        "training_method", "model_type", "output_model_format",
                        "peft_type", "lokr_dim", "lora_alpha", "lokr_full_matrix",
                        "lokr_vec_trick", "timestep_distribution", "optimizer.optimizer",
                    ],
                },
                "modules": 256,
                "defaults": {
                    "epochs": 31,
                    "backup_every_epochs": 1,
                    "rolling_backup": True,
                    "rolling_backup_count": 8,
                },
            },
        ),
        Trainer(
            "fizgig",
            settings={
                "architecture": "krea2",
                "scripts": {
                    "train": "src/fizgig/scripts/krea2_train.py",
                    "cache_latents": "src/fizgig/scripts/krea2_cache_latents.py",
                    "cache_text": "src/fizgig/scripts/krea2_cache_text.py",
                },
                "assets": {
                    "dit": "raw_dit",
                    "vae": "vae",
                    "text_encoder": "text_encoder",
                    "preview_adapter": "turbo_lora",
                },
                "flow_shift": 2.5,
                # Full-matrix LoKR over every Linear layer of the DiT.
                "modules": 264,
                # Previews sample through the Turbo LoRA.
                "preview_steps": 8,
                "defaults": {
                    "lokr_factor": 8,
                    "target_image_steps": 1200,
                    "minimum_epochs": 20,
                    "maximum_epochs": 60,
                    "learning_rate": 0.00005,
                    "adaptive_learning_rate": True,
                    "adaptive_minimum": 0.00005,
                    "adaptive_maximum": 0.0001,
                    "ema_decay": 0.98,
                    "optimizer": "adamw8bit",
                    "precision": "fp8",
                    "blocks_to_swap": 0,
                    "gradient_accumulation_steps": 1,
                    "maximum_gradient_norm": 1.0,
                },
            },
        ),
    ),
    sample_prompts=(
        "{trigger}, photorealistic neutral studio headshot, plain background, soft daylight",
        "{trigger}, photorealistic half-body portrait, casual clothing, outdoor overcast light",
        "{trigger}, photorealistic full-body photo, standing on a city street, natural daylight",
        "{trigger}, photorealistic three-quarter portrait, formal clothing, warm window light",
    ),
    minimum_free_vram_gib=48,
    evaluation_strength=1.2,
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
    guidance_modes=("none", "cfg", GUIDANCE_EARLY_NEGATIVE[0]),
    cfg_free_tasks=frozenset({"style_reference", "visual_relay", "structure_control"}),
    latent_channels=16,
    latent_downsample=8,
    latent_arch="krea2_16ch",
    reference_modes=(IDENTITY, STYLE, STRUCTURE),
    required_roles=("dit", "text_encoder", "vae"),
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
    default_prompt_adherence_strength=DEFAULT_PROMPT_ADHERENCE_STRENGTH,
    composer=ComposerPolicy(
        steps_min=6, steps_max=12,
        workflow_param="workflow", workflow_label="Sampling",
        workflow_hint=WORKFLOW_HINT,
        workflows=(STANDARD, FAST, EXPLORE),
        steps_hint=STEPS_HINT,
    ),
    sampling_presets=KREA2_SAMPLING_PRESETS,
    model_presets=MODEL_PRESETS,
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
    ),
    lora_families=("krea2",),
    lora_formats=(
        "peft_transformer", "native_diffusion_model", "kohya_lora_unet", "lokr",
    ),
    local_finetune_assets="configured",
    vision_language=True,
    expansion_prompt=EXPANSION_PROMPT,
    settings=SETTINGS,
    weighted_negative_prompt=True,
    training=TRAINING,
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
    if not 256 <= cfg.setting("visual_relay_source_longest_side") <= 2048:
        raise ValueError("visual-relay-source-longest-side must be between 256 and 2048")
    if cfg.setting("visual_relay_source_longest_side") % 32:
        raise ValueError("visual-relay-source-longest-side must be divisible by 32")
    if not 0 <= cfg.setting("visual_relay_grounding_px") <= 4096:
        raise ValueError("visual-relay-grounding-px must be between 0 and 4096")
    if not 0 < cfg.setting("visual_relay_depth_strength") <= 2:
        raise ValueError("visual-relay-depth-strength must be greater than 0 and at most 2")
    if not 0 <= cfg.setting("visual_relay_clean_reference_boost") <= 1000:
        raise ValueError("visual-relay-clean-reference-boost must be between 0 and 1000")
    if cfg.visual_relay_mode == "fidelity" and cfg.setting("visual_relay_clean_reference_boost") == 0:
        raise ValueError("visual relay fidelity requires a positive clean-reference boost")


def _selected_adapters(cfg: SupportsPlanning) -> tuple[AdapterPlan, ...]:
    """The request's LoRAs as statically merged adapters, by catalogue role."""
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
    if not 0 <= cfg.setting("edit_grounding_px") <= 4096:
        raise ValueError("edit-grounding-px must be between 0 and 4096")
    if not 0 <= cfg.setting("edit_subject_boost") <= 1000:
        raise ValueError("edit-subject-boost must be between 0 and 1000")
    if not 0 <= cfg.setting("edit_scene_boost") <= 1000:
        raise ValueError("edit-scene-boost must be between 0 and 1000")


def compile_render(cfg: SupportsPlanning) -> CompiledRender:
    """Keep Krea2's conditioning, adapters and special schedules unchanged."""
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
        if cfg.reference_variant == "fidelity" and cfg.setting("visual_relay_clean_reference_boost") == 0:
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
    else:
        guidance = guidance_plan(
            denoise.cfg,
            negative_strength=cfg.negative_guidance_strength,
            negative_steps=min(cfg.negative_guidance_steps, denoise.steps),
        )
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
