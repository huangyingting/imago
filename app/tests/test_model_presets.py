"""Tests for shared ModelPreset declarations and 3-part PromptStylePreset."""

from __future__ import annotations

import pytest

from imago import planning
from imago.backends.base import (
    BackendDescriptor,
    ModelPreset,
    ModelPresetLora,
    RenderInputs,
)
from imago.backends.ideogram46_contract import DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT
from imago.backends.moss_image_contract import (
    DEFAULT_MOSS_NEGATIVE_PROMPT,
    FINE_CINEMA_NEGATIVE_PROMPT,
)
from imago.backends.qwen_image_contract import DEFAULT_QWEN_IMAGE_NEGATIVE_PROMPT
from imago.backends.z_image_contract import DEFAULT_Z_IMAGE_NEGATIVE_PROMPT
from imago.backends.descriptors import BUILTIN_DESCRIPTORS
from imago.backends.registry import descriptor_for
from imago.composer_options import _resolve_model_presets, model_backend_payload
from imago.job_requests import JobParameters
from imago.prompt_styles import (
    PROMPT_STYLE_BY_ID,
    PROMPT_STYLE_PRESETS,
    apply_prompt_negative_append,
    apply_prompt_style,
    prompt_style_options,
)

PHOTOREAL_STYLE_GROUPS = (
    "Modern & Emotional",
    "Eastern & Epic",
    "Action, Sci-Fi & Suspense",
    "Auteur Directors",
)
from imago.sampling import SAMPLERS, SCHEDULERS
from imago.workflow_config import WorkflowConfig
from model_fixtures import TEST_RENDER_COMPILER


def _minimal_descriptor(**overrides) -> BackendDescriptor:
    base = dict(
        backend_id="preset_test",
        family="preset_test",
        display_name="Preset Test",
        tasks=frozenset({"text_to_image"}),
        guidance_modes=("cfg",),
        latent_channels=16,
        latent_downsample=8,
        samplers=tuple(SAMPLERS),
        schedulers=tuple(SCHEDULERS),
        capabilities=(
            planning.CapabilityContract("conditioning.text", 1, "conditioning", "Text"),
            planning.CapabilityContract("guidance.cfg", 1, "guidance", "CFG"),
        ),
        render_compiler=TEST_RENDER_COMPILER,
    )
    base.update(overrides)
    return BackendDescriptor(**base)


def test_model_preset_rejects_conflicting_size_tiers():
    with pytest.raises(ValueError, match="both megapixels and long_side"):
        ModelPreset(
            id="bad",
            label="Bad",
            description="Conflicting tiers.",
            megapixels=3.0,
            long_side=2048,
        )


def test_descriptor_rejects_invalid_model_preset_references():
    with pytest.raises(ValueError, match="duplicate model_preset"):
        _minimal_descriptor(
            model_presets=(
                ModelPreset(id="dup", label="One", description="First."),
                ModelPreset(id="dup", label="Two", description="Second."),
            ),
        )

    with pytest.raises(ValueError, match="unsupported sampler"):
        _minimal_descriptor(
            model_presets=(
                ModelPreset(id="bad-sampler", label="Bad", description="Bad.", sampler="nonexistent"),
            ),
        )

    with pytest.raises(ValueError, match="unsupported toggle"):
        _minimal_descriptor(
            model_presets=(
                ModelPreset(id="bad-toggle", label="Bad", description="Bad.", toggles=(("magic_prompt", True),)),
            ),
        )

    with pytest.raises(ValueError, match="does not implement loras"):
        _minimal_descriptor(
            model_presets=(
                ModelPreset(
                    id="bad-lora",
                    label="Bad",
                    description="Bad.",
                    loras=(ModelPresetLora("some/lora.safetensors", 0.5),),
                ),
            ),
        )


def test_resolve_model_presets_filters_optional_loras():
    optional_lora = "preset_test/styles/optional-look__v1.0.0.safetensors"
    descriptor = _minimal_descriptor(
        features=frozenset({"loras"}),
        model_presets=(
            ModelPreset(
                id="styled",
                label="Styled",
                description="Applies an optional style adapter when installed.",
                loras=(ModelPresetLora(optional_lora, 0.25),),
            ),
        ),
    )

    missing = _resolve_model_presets(descriptor, installed_loras=set())[0]
    assert missing["loras"] == []
    assert missing["missing_loras"] == [optional_lora]

    installed = _resolve_model_presets(descriptor, installed_loras={optional_lora})[0]
    assert installed["loras"] == [{"name": optional_lora, "strength": 0.25}]
    assert "missing_loras" not in installed


def test_resolve_model_presets_publishes_lora_free_4k_recipes_and_omits_default_sizes():
    moss = descriptor_for("moss_image")

    resolved = {entry["id"]: entry for entry in _resolve_model_presets(moss, installed_loras=set())}
    assert resolved["balanced"]["sizes"] is None
    assert resolved["fine-cinema-base"]["sizes"] is not None
    widescreen = next(s for s in resolved["fine-cinema-base"]["sizes"] if s["ratio"] == "16:9")
    assert (widescreen["width"], widescreen["height"]) == (2368, 1344)
    assert resolved["fine-cinema-base"]["cfg"] == 2.8
    assert resolved["fine-cinema-base"]["loras"] == []
    assert "missing_loras" not in resolved["fine-cinema-base"]
    assert resolved["fine-cinema-base"]["negative_prompt"] == FINE_CINEMA_NEGATIVE_PROMPT
    # Multi-person anatomy guards are embedded in MOSS's default & cinema negative prompts.
    for phrase in ("merged bodies", "fused arms", "shared limbs between people", "tangled distorted limbs"):
        assert phrase in DEFAULT_MOSS_NEGATIVE_PROMPT
        assert phrase in FINE_CINEMA_NEGATIVE_PROMPT

    # Empirically verified 4K cinema & fast DMD presets on MOSS SFT (#261), purely parameter-based.
    assert resolved["fine-cinema-2mp-4k"]["steps"] == 25
    assert resolved["fine-cinema-2mp-4k"]["cfg"] == 2.8
    assert resolved["fine-cinema-2mp-4k"]["sizes"] is None
    assert resolved["fine-cinema-2mp-4k"]["loras"] == []
    assert resolved["fine-cinema-2mp-4k"]["enhancement_preset"] == "seedvr2-blend"
    assert resolved["fine-cinema-4k"]["steps"] == 25
    assert resolved["fine-cinema-4k"]["sizes"] is not None
    assert resolved["fine-cinema-4k"]["loras"] == []
    assert resolved["fine-cinema-4k"]["enhancement_preset"] == "seedvr2-blend"
    assert resolved["fast-4k"]["workflow"] == "fast"
    assert resolved["fast-4k"]["steps"] == 12
    assert resolved["fast-4k"]["loras"] == []
    assert resolved["fast-4k"]["negative_prompt"] == FINE_CINEMA_NEGATIVE_PROMPT
    assert resolved["fast-4k"]["enhancement_preset"] == "seedvr2-blend"

    # Backend payload for Ideogram publishes optimal 2K + SeedVR2 4K presets alongside
    # native 2K and opt-in direct 4K, without blocking authentic scene signage in negatives.
    assert "text overlay" in DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT
    assert ", text," not in DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT
    assert ", logo," not in DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT
    ideogram_payload = model_backend_payload("ideogram46/ideogram_4.6_bf16.safetensors", "ideogram46")
    ideogram_presets = {entry["id"]: entry for entry in ideogram_payload["model_presets"]}
    assert ideogram_presets["fine-cinema-4k"]["sizes"] is None
    assert ideogram_presets["fine-cinema-4k"]["steps"] == 16
    assert ideogram_presets["fine-cinema-4k"]["cfg"] == 1.35
    assert ideogram_presets["fine-cinema-4k"]["scheduler"] == "logit_normal_detail"
    assert ideogram_presets["fine-cinema-4k"]["enhancement_preset"] == "seedvr2-blend"
    assert ideogram_presets["fine-cinema-4k-fast"]["steps"] == 12
    assert ideogram_presets["fine-cinema-4k-fast"]["enhancement_preset"] == "seedvr2-blend"
    assert ideogram_presets["fine-cinema-2k"]["sizes"] is None
    assert ideogram_presets["fine-cinema-2k"]["steps"] == 16
    assert ideogram_presets["fine-cinema-2k"]["cfg"] == 1.35
    assert ideogram_presets["fine-cinema-2k"]["sampler"] == "er_sde"
    assert ideogram_presets["fine-cinema-2k"]["scheduler"] == "logit_normal_detail"
    assert ideogram_presets["fine-cinema-2k"]["negative_prompt"] == DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT
    assert ideogram_presets["fine-cinema-4k-direct"]["sizes"] is not None
    fine_4k_wide = next(s for s in ideogram_presets["fine-cinema-4k-direct"]["sizes"] if s["ratio"] == "16:9")
    assert (fine_4k_wide["width"], fine_4k_wide["height"]) == (4096, 2304)
    assert ideogram_presets["balanced-2k"]["sizes"] is None
    assert ideogram_presets["magic-2k"]["toggles"] == {"magic_prompt": True}
    assert ideogram_presets["native-4k"]["sizes"] is not None
    native_4k_wide = next(s for s in ideogram_presets["native-4k"]["sizes"] if s["ratio"] == "16:9")
    assert (native_4k_wide["width"], native_4k_wide["height"]) == (4096, 2304)

    # Backend payload for Qwen Image 2.1 defaults to 1.5 MP (32-aligned) and publishes
    # fast 4K SeedVR2 presets alongside 2K & CFG-free baselines.
    qwen_payload = model_backend_payload("qwen_image/qwen-image-2.1__bf16.safetensors", "qwen_image")
    qwen_presets = {entry["id"]: entry for entry in qwen_payload["model_presets"]}
    assert qwen_presets["fine-cinema-4k"]["steps"] == 25
    assert qwen_presets["fine-cinema-4k"]["cfg"] == 1.6
    assert qwen_presets["fine-cinema-4k"]["sizes"] is None
    assert qwen_presets["fine-cinema-4k"]["enhancement_preset"] == "seedvr2-blend"
    assert qwen_presets["fine-cinema-2mp-4k"]["steps"] == 25
    assert qwen_presets["fine-cinema-2mp-4k"]["sizes"] is not None
    assert qwen_presets["fine-cinema-2mp-4k"]["enhancement_preset"] == "seedvr2-blend"
    assert qwen_presets["fine-cinema-2k"]["steps"] == 25
    assert qwen_presets["fine-cinema-2k"]["cfg"] == 1.6
    assert qwen_presets["fine-cinema-2k"]["sampler"] == "er_sde"
    assert qwen_presets["fine-cinema-2k"]["scheduler"] == "beta"
    assert qwen_presets["fine-cinema-2k"]["negative_prompt"] == DEFAULT_QWEN_IMAGE_NEGATIVE_PROMPT
    assert qwen_presets["fine-cinema-2k"]["sizes"] is not None
    qwen_2k_wide = next(s for s in qwen_presets["fine-cinema-2k"]["sizes"] if s["ratio"] == "16:9")
    assert (qwen_2k_wide["width"], qwen_2k_wide["height"]) == (2720, 1536)
    assert qwen_presets["fine-cinema-2k-hq"]["steps"] == 30
    assert qwen_presets["fine-cinema-1.5mp"]["cfg"] == 1.6
    assert qwen_presets["fine-cinema-1.5mp"]["sizes"] is None
    assert qwen_presets["native-2k"]["cfg"] == 1.0
    assert qwen_presets["balanced-1mp"]["cfg"] == 1.0

    # Backend payload for Z-Image Turbo defaults to 2.25 MP (16-aligned, 1536² / 2048×1152)
    # and publishes Fine Cinema 4K & native ER-SDE/beta presets alongside 9-step baselines.
    z_payload = model_backend_payload("z_image/z-image-turbo__bf16.safetensors", "z_image")
    z_presets = {entry["id"]: entry for entry in z_payload["model_presets"]}
    assert z_presets["fine-cinema-4k"]["steps"] == 12
    assert z_presets["fine-cinema-4k"]["sampler"] == "er_sde"
    assert z_presets["fine-cinema-4k"]["scheduler"] == "beta"
    assert z_presets["fine-cinema-4k"]["sizes"] is None
    assert z_presets["fine-cinema-4k"]["enhancement_preset"] == "seedvr2-blend"
    assert z_presets["fine-cinema-4k-fast"]["steps"] == 12
    assert z_presets["fine-cinema-4k-fast"]["sizes"] is not None
    assert z_presets["fine-cinema-4k-fast"]["enhancement_preset"] == "seedvr2-blend"
    assert z_presets["fine-cinema-1536"]["steps"] == 12
    assert z_presets["fine-cinema-1536"]["cfg"] == 1.0
    assert z_presets["fine-cinema-1536"]["sampler"] == "er_sde"
    assert z_presets["fine-cinema-1536"]["scheduler"] == "beta"
    assert z_presets["fine-cinema-1536"]["sizes"] is None
    assert z_presets["fine-cinema-1280"]["steps"] == 12
    assert z_presets["fine-cinema-1k"]["steps"] == 12
    assert z_presets["fine-cinema-neg"]["cfg"] == 1.35
    assert z_presets["fine-cinema-neg"]["sizes"] is None
    assert z_presets["fine-cinema-neg"]["negative_prompt"] == DEFAULT_Z_IMAGE_NEGATIVE_PROMPT
    assert z_presets["fast-1k"]["steps"] == 9
    assert z_presets["fast-1k"]["sampler"] == "euler"
    assert z_presets["fast-1k"]["scheduler"] == "simple"
    assert z_presets["native-max"]["steps"] == 9
    assert z_presets["native-max"]["sizes"] is None
    assert z_presets["native-4k"]["steps"] == 9


def test_all_backends_publish_optimal_defaults_and_bilingual_preset_descriptions():
    expected_first_preset = {
        "krea2": "detail-4k",
        "moss_image": "fine-cinema-2mp-4k",
        "moss_image_dmd": "fast-4k",
        "ideogram46": "fine-cinema-4k",
        "qwen_image": "fine-cinema-4k",
        "z_image": "fine-cinema-4k",
    }
    for descriptor in BUILTIN_DESCRIPTORS.values():
        assert descriptor.model_presets, f"{descriptor.backend_id} must declare model presets"
        first = descriptor.model_presets[0]
        assert first.id == expected_first_preset[descriptor.backend_id]
        # Out-of-the-box sampling defaults match the lead 4K preset on every family.
        sampling = descriptor.sampling_preset()
        if first.steps is not None:
            assert sampling["steps"] == first.steps
        if first.cfg is not None:
            assert sampling["cfg"] == pytest.approx(first.cfg)
        if first.sampler is not None:
            assert sampling["sampler"] == first.sampler
        if first.scheduler is not None:
            assert sampling["scheduler"] == first.scheduler
        if first.negative_prompt is not None:
            assert descriptor.default_negative_prompt == first.negative_prompt
        if descriptor.backend_id != "moss_image_dmd":
            assert first.enhancement_preset == "seedvr2-blend"
            resolved_first = _resolve_model_presets(descriptor, installed_loras=set())[0]
            assert resolved_first["sizes"] is None

        zh_translations = descriptor.translations.get("zh-CN", {})
        for preset in descriptor.model_presets:
            assert not preset.loras, f"{descriptor.backend_id}:{preset.id} should not bundle LoRAs"
            assert preset.description.strip(), f"{descriptor.backend_id}:{preset.id} missing description"
            assert zh_translations.get(preset.label, "").strip(), (
                f"{descriptor.backend_id}:{preset.id} missing zh-CN label"
            )
            assert zh_translations.get(preset.description, "").strip(), (
                f"{descriptor.backend_id}:{preset.id} missing zh-CN description"
            )


def test_model_switch_swaps_builtin_negative_prompts_and_keeps_remove_background_fast():
    base = WorkflowConfig()
    moss = JobParameters(model="moss_image_sft").apply_recipe(base, "portrait")
    assert (moss.steps, moss.cfg, moss.sampler_name, moss.scheduler) == (25, 2.8, "er_sde", "beta")
    assert moss.negative_prompt == FINE_CINEMA_NEGATIVE_PROMPT

    qwen = JobParameters(model="qwen_image/qwen-image-2.1__bf16.safetensors").apply_recipe(moss, "portrait")
    assert (qwen.steps, qwen.cfg, qwen.sampler_name, qwen.scheduler) == (25, 1.6, "er_sde", "beta")
    assert qwen.negative_prompt == DEFAULT_QWEN_IMAGE_NEGATIVE_PROMPT

    ideo = JobParameters(model="ideogram46/ideogram_4.6_bf16.safetensors").apply_recipe(qwen, "portrait")
    assert (ideo.steps, ideo.cfg, ideo.sampler_name, ideo.scheduler) == (16, 1.35, "er_sde", "logit_normal_detail")
    assert ideo.negative_prompt == DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT

    z_img = JobParameters(model="z_image/z-image-turbo__bf16.safetensors").apply_recipe(ideo, "portrait")
    assert (z_img.steps, z_img.cfg, z_img.sampler_name, z_img.scheduler) == (12, 1.0, "er_sde", "beta")
    assert z_img.negative_prompt == DEFAULT_Z_IMAGE_NEGATIVE_PROMPT

    krea = JobParameters(model="krea2/krea2-turbo__bf16.safetensors").apply_recipe(z_img, "portrait")
    assert krea.negative_prompt == ""
    assert (krea.steps, krea.cfg, krea.sampler_name, krea.scheduler, krea.prompt_adherence_strength) == (
        8, 1.0, "er_sde", "beta", 0.4,
    )

    # Krea 2 workflow & visual relay transitions manage prompt_adherence_strength cleanly.
    fast_krea = JobParameters(workflow="fast").apply_recipe(krea, "portrait")
    assert fast_krea.prompt_adherence_strength == 0.0
    restored_krea = JobParameters(workflow="standard").apply_recipe(fast_krea, "portrait")
    assert restored_krea.prompt_adherence_strength == 0.4
    relay_krea = JobParameters(visual_relay_mode="fast").apply_recipe(krea, "portrait")
    assert relay_krea.prompt_adherence_strength == 0.0
    structure_krea = krea.with_references("structure", [("structure", "/tmp/depth.png", "ref-2")])
    assert structure_krea.prompt_adherence_strength == 0.0

    # Krea 2 publishes its fast-4k tier, prompt_adherence_strength defaults, and workflow unsupported lists.
    krea_payload = model_backend_payload("krea2/krea2-turbo__bf16.safetensors", "krea2")
    assert krea_payload["default_prompt_adherence_strength"] == 0.4
    workflows = {item["id"]: item for item in krea_payload["composer"]["workflows"]}
    assert "prompt_adherence" in workflows["fast"]["unsupported"]
    assert "prompt_adherence" in workflows["explore"]["unsupported"]
    krea_presets = {entry["id"]: entry for entry in krea_payload["model_presets"]}
    assert krea_presets["detail-4k"]["scheduler"] == "beta"
    assert krea_presets["detail-4k"]["prompt_adherence_strength"] == 0.4
    assert krea_presets["fast-4k"]["long_side"] == 1664
    assert krea_presets["fast-4k"]["prompt_adherence_strength"] == 0.4
    assert krea_presets["fast-4k"]["enhancement_preset"] == "seedvr2-blend"
    assert krea_presets["fast-4step"]["prompt_adherence_strength"] == 0.0
    assert krea_presets["explore"]["prompt_adherence_strength"] == 0.0

    # User-customized negative prompts stay intact across CFG-capable backends.
    custom = JobParameters(
        model="moss_image_sft",
        negative_prompt="my custom avoid phrase",
    ).apply_recipe(base, "portrait")
    switched_custom = JobParameters(
        model="ideogram46/ideogram_4.6_bf16.safetensors",
    ).apply_recipe(custom, "portrait")
    assert switched_custom.negative_prompt == "my custom avoid phrase"

    # Qwen one-click remove_background stays fast & CFG-free despite Qwen's default CFG 1.6.
    remove_bg = qwen.with_references(
        "remove_background",
        [("source", "/tmp/source.png", "ref-1")],
    )
    assert (remove_bg.cfg, remove_bg.negative_prompt, remove_bg.sampler_name, remove_bg.scheduler) == (
        1.0, "", "euler", "simple",
    )


def test_sixteen_photorealistic_prompt_styles_compose_three_parts_idempotently():
    options = prompt_style_options()
    assert len(PROMPT_STYLE_PRESETS) == 16
    assert len(options) == 16
    assert tuple(dict.fromkeys(entry["group"] for entry in options)) == PHOTOREAL_STYLE_GROUPS

    for preset in PROMPT_STYLE_PRESETS:
        assert preset.prefix and preset.suffix and preset.negative_append
        assert preset.structured_style is not None
        assert preset.structured_style.medium == "photograph"
        assert len(preset.structured_style.color_palette) == 5
        # Every preset is strictly photorealistic, guards against non-photo drift,
        # and stays compact enough to compose cleanly with MOSS & Ideogram anatomy negatives.
        for non_photo in ("illustration", "oil painting", "3D render", "anime"):
            assert non_photo in preset.negative_append
        combined_neg = apply_prompt_negative_append(DEFAULT_MOSS_NEGATIVE_PROMPT, preset.style_id)
        assert len(combined_neg) < 1000
        combined_ideo_neg = apply_prompt_negative_append(
            DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT, preset.style_id
        )
        assert len(combined_ideo_neg) < 1000
        combined_z_neg = apply_prompt_negative_append(
            DEFAULT_Z_IMAGE_NEGATIVE_PROMPT, preset.style_id
        )
        assert len(combined_z_neg) < 1000

    styled = apply_prompt_style(
        "A wet lantern-lit alleyway in Hong Kong",
        style_id="director-wong-kar-wai",
    )
    hk_cinema = PROMPT_STYLE_BY_ID["director-wong-kar-wai"]
    assert styled.startswith(hk_cinema.prefix)
    assert styled.endswith(hk_cinema.suffix)
    assert apply_prompt_style(styled, style_id="director-wong-kar-wai") == styled

    neg = apply_prompt_negative_append("deformed hands, blurry", style_id="director-wong-kar-wai")
    assert neg.startswith("deformed hands, blurry, ")
    assert hk_cinema.negative_append in neg
    assert apply_prompt_negative_append(neg, style_id="director-wong-kar-wai") == neg


def test_effective_negative_prompt_is_cfg_gated():
    hk_cinema = PROMPT_STYLE_BY_ID["director-wong-kar-wai"]

    # MOSS SFT (CFG 2.8) combines user negative prompt with style negative_append.
    moss_cfg = WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="moss_image_sft",
        prompt_style="director-wong-kar-wai",
        negative_prompt="blurry",
        cfg=2.8,
        steps=30,
        sampler_name="er_sde",
        scheduler="simple",
        width=1760,
        height=1760,
    )
    moss_plan = planning.resolve_execution_plan(moss_cfg)
    moss_inputs = RenderInputs.from_config(moss_cfg, moss_plan.render.conditioning.protocol)
    assert moss_inputs.negative_prompt.startswith("blurry, ")
    assert hk_cinema.negative_append in moss_inputs.negative_prompt

    # MOSS DMD (CFG 1.0 / no CFG) skips style negative_append cleanly.
    dmd_cfg = WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="moss_image_sft_dmd",
        prompt_style="director-wong-kar-wai",
        negative_prompt="",
        cfg=1.0,
        steps=8,
        sampler_name="euler",
        scheduler="moss",
        width=1440,
        height=1440,
    )
    dmd_plan = planning.resolve_execution_plan(dmd_cfg)
    dmd_inputs = RenderInputs.from_config(dmd_cfg, dmd_plan.render.conditioning.protocol)
    assert dmd_inputs.negative_prompt == ""

    # Krea2 ignores style negative_append when negative guidance is off, and applies it when on.
    krea_off = WorkflowConfig(
        dit_model_name="krea2/krea2-turbo__bf16.safetensors",
        prompt_style="director-wong-kar-wai",
        negative_prompt="",
        cfg=1.0,
        negative_guidance_strength=0.0,
        steps=8,
        width=2048,
        height=2048,
    )
    assert krea_off.resolve_effective_negative_prompt() == ""

    krea_on = WorkflowConfig(
        dit_model_name="krea2/krea2-turbo__bf16.safetensors",
        prompt_style="director-wong-kar-wai",
        negative_prompt="watermark",
        cfg=1.0,
        negative_guidance_strength=0.8,
        steps=8,
        width=2048,
        height=2048,
    )
    effective_krea = krea_on.resolve_effective_negative_prompt()
    assert effective_krea.startswith("watermark, ")
    assert hk_cinema.negative_append in effective_krea

    # Ideogram 4.6 skips style negative_append at CFG 1.0 and appends it at CFG 1.35.
    ideo_off = WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="ideogram46/ideogram_4.6_bf16.safetensors",
        prompt_style="director-wong-kar-wai",
        negative_prompt="",
        cfg=1.0,
        steps=12,
        sampler_name="euler",
        scheduler="logit_normal",
    )
    assert ideo_off.resolve_effective_negative_prompt() == ""

    ideo_on = WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="ideogram46/ideogram_4.6_bf16.safetensors",
        prompt_style="director-wong-kar-wai",
        negative_prompt=DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT,
        cfg=1.35,
        steps=16,
        sampler_name="er_sde",
        scheduler="logit_normal_detail",
    )
    ideo_neg = ideo_on.resolve_effective_negative_prompt()
    assert ideo_neg.startswith(DEFAULT_IDEOGRAM46_NEGATIVE_PROMPT)
    assert hk_cinema.negative_append in ideo_neg

    # Z-Image Turbo skips style negative_append at CFG 1.0 and appends it at tapered CFG 1.35.
    z_off = WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="z_image/z-image-turbo__bf16.safetensors",
        prompt_style="director-wong-kar-wai",
        negative_prompt="",
        cfg=1.0,
        steps=12,
        sampler_name="er_sde",
        scheduler="beta",
    )
    assert z_off.resolve_effective_negative_prompt() == ""

    z_on = WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="z_image/z-image-turbo__bf16.safetensors",
        prompt_style="director-wong-kar-wai",
        negative_prompt=DEFAULT_Z_IMAGE_NEGATIVE_PROMPT,
        cfg=1.35,
        steps=12,
        sampler_name="er_sde",
        scheduler="beta",
    )
    z_neg = z_on.resolve_effective_negative_prompt()
    assert z_neg.startswith(DEFAULT_Z_IMAGE_NEGATIVE_PROMPT)
    assert hk_cinema.negative_append in z_neg
