from dataclasses import replace
import json
import os
import weakref

import pytest
import torch
from safetensors.torch import save_file

from imago import dlss5, jobs, metadata, resolution, upscale, workflow
from imago.dlss5nr import DLSS5NR, geometry_from_valid
from imago.dlss5nr.preprocess import make_features
from imago.gpu_memory import CudaMemorySnapshot
from imago.jobs import InvalidJobRequest, JobEnhancement
from imago.planning import CAPABILITIES, resolve_execution_plan
from imago.profiles import enhancement_preset_options, resolve_profile
from imago.recipes import RecipeStore
from imago.validation import validate_enhancement_models, validate_settings


def config(**updates):
    return workflow.WorkflowConfig(
        device="cpu", width=64, height=96, loras=[],
        run_seedvr2=False, run_blend=False, **updates,
    )


@pytest.mark.parametrize("intensity", [-0.1, 2.1, True, float("nan"), float("inf")])
def test_dlss_rejects_invalid_intensity(intensity):
    with pytest.raises(ValueError, match="dlss5-intensity"):
        validate_settings(config(dlss5_intensity=intensity))


@pytest.mark.parametrize("field,value", [
    ("position", "after-upscale"), ("position", ""), ("position", None),
    ("position", True), ("position", ["final"]),
    ("style", -1), ("style", 3), ("style", True), ("style", 1.5),
    ("tone", -0.1), ("tone", 2.1), ("tone", float("nan")), ("tone", True),
    ("structure", -0.1), ("structure", 2.1), ("structure", float("inf")),
    ("skin", -1.1), ("skin", 2.1), ("skin", False),
    ("auto_mask", 1), ("auto_mask", "false"),
    ("seed", -1), ("seed", 2**32), ("seed", True), ("seed", 1.2),
    ("seed", "random"),
])
def test_invalid_controls_are_rejected_by_config_and_job(field, value):
    with pytest.raises(ValueError, match=f"dlss5-{field.replace('_', '-')}"):
        validate_settings(config(**{f"dlss5_{field}": value}))
    with pytest.raises(InvalidJobRequest):
        JobEnhancement.from_json(
            {"preset": "base-only", "dlss5": {field: value}}, config(),
        ).apply(config(), validate_resources=False)


@pytest.mark.parametrize("seed", [0, 2**32 - 1, "generation"])
def test_dlss_seed_is_independent_unless_generation_is_selected(seed):
    cfg = config(seed=2**64 - 1, dlss5_seed=seed)
    validate_settings(cfg)
    assert cfg.resolve_dlss5_seed() == (cfg.seed if seed == "generation" else seed)


def test_disabled_dlss_requires_no_files_and_zero_intensity_is_exact(tmp_path):
    validate_enhancement_models(config(model_root=str(tmp_path)))
    image = torch.rand(2, 32, 40, 4)
    assert dlss5.enhance(
        image, model_root=str(tmp_path), device="cpu", intensity=0
    ) is image
    with pytest.raises(FileNotFoundError, match="DLSS 5 checkpoint"):
        validate_enhancement_models(config(
            model_root=str(tmp_path), run_dlss5=True,
        ))


def test_features_preserve_upstream_geometry_and_natural_conditioning():
    geometry = geometry_from_valid(65, 97)
    assert (geometry.full_width, geometry.full_height) == (320, 320)
    image = torch.full((97, 65, 3), 0.5)
    features = make_features(image, geometry, seed=7)
    assert features.shape == (320, 320, 16)
    assert torch.equal(features, make_features(image, geometry, seed=7))
    assert not torch.equal(features, make_features(image, geometry, seed=8))
    assert torch.all(features[..., 4:10] == 0)
    assert torch.all(features[..., 10] == 0)
    assert torch.all(features[..., 11:15] == 1)
    assert torch.all(features[..., 15] == 0)


def test_enhance_batches_sequentially_preserving_alpha_and_wrapping_seed(
    monkeypatch, tmp_path,
):
    calls = []
    weights = tmp_path / "weights"
    weights.touch()
    monkeypatch.setattr(dlss5, "require_models", lambda _root: (str(weights), str(weights)))

    class Model:
        def __call__(self, features, geometry):
            calls.append(("forward", features.shape, geometry.valid_width))
            assert torch.is_inference_mode_enabled()
            return torch.zeros(geometry.full_height, geometry.full_width, 4)

        def render(self, image, head, geometry, intensity):
            calls.append(("render", intensity))
            return image[..., :3] * intensity

    monkeypatch.setattr(dlss5, "_load_model", lambda *_args: Model())
    from imago.dlss5nr import preprocess

    original_features = preprocess.make_features

    def features(*args, **kwargs):
        calls.append(("seed", kwargs["seed"]))
        assert {key: kwargs[key] for key in (
            "style", "tone", "structure", "skin", "auto_mask",
        )} == dict(style=2, tone=0.25, structure=1.7, skin=0.3, auto_mask=False)
        return original_features(*args, **kwargs)

    monkeypatch.setattr(preprocess, "make_features", features)
    image = torch.rand(2, 97, 65, 4)
    result = dlss5.enhance(
        image, model_root=str(tmp_path), device="cpu",
        intensity=0.5, seed=2**64 - 1,
        style=2, tone=0.25, structure=1.7, skin=0.3, auto_mask=False,
    )
    assert result.shape == image.shape
    assert torch.equal(result[..., 3], image[..., 3])
    assert torch.equal(result[..., :3], image[..., :3] * 0.5)
    assert [item for item in calls if item[0] == "seed"] == [
        ("seed", 2**32 - 1), ("seed", 0),
    ]
    assert [item[0] for item in calls] == [
        "seed", "forward", "render", "seed", "forward", "render",
    ]


@pytest.mark.parametrize("channels,quantized", [(32, False), (64, True)])
def test_streamed_window_block_matches_full_block(
    tmp_path,
    channels,
    quantized,
):
    generator = torch.Generator().manual_seed(17)
    heads = channels // 32
    weights = {
        "blocks.0.ffn.expand": torch.randn(channels, 128, generator=generator) * 0.01,
        "blocks.0.ffn.contract": torch.randn(128, channels, generator=generator) * 0.01,
        "blocks.0.ffn.scale": torch.randn(channels, generator=generator) * 0.01,
        "blocks.0.attn.qkv": torch.randn(channels, channels * 3, generator=generator) * 0.01,
        "blocks.0.attn.head_scale": torch.ones(heads),
        "blocks.0.attn.prior": torch.zeros(heads, 64, 64),
        "blocks.0.attn.projection": torch.randn(channels, channels, generator=generator) * 0.01,
        "blocks.0.attn.scale": torch.randn(channels, generator=generator) * 0.01,
    }
    path = tmp_path / "weights.safetensors"
    save_file(weights, path)
    model = DLSS5NR(
        path,
        device="cpu",
        dtype=torch.float32,
        quantize_activations=quantized,
        block_chunk_windows=2,
    )
    source = torch.randn(16, 16, channels, generator=generator)

    expected, expected_raw = model._block(source, 0, 16, 16, (4, 4))
    actual, actual_raw = model._streamed_window_block(
        source,
        0,
        16,
        16,
        (4, 4),
        None,
    )

    assert torch.allclose(actual, expected, atol=1e-6, rtol=1e-5)
    assert torch.allclose(actual_raw, expected_raw, atol=1e-6, rtol=1e-5)


def test_dlss_block_strategy_uses_allocator_aware_gpu_budget(tmp_path):
    weights = {
        "blocks.0.ffn.expand": torch.zeros(32, 128),
    }
    path = tmp_path / "weights.safetensors"
    save_file(weights, path)
    model = DLSS5NR(path, device="cpu")
    source = torch.empty(4096, 4096, 32, dtype=torch.float16, device="meta")
    expanded_bytes = 4096 * 4096 * 128 * 2
    gib = 1024**3

    a100 = CudaMemorySnapshot(
        free_bytes=1 * gib,
        total_bytes=80 * gib,
        allocated_bytes=72 * gib,
        reserved_bytes=77 * gib,
    )
    h100 = CudaMemorySnapshot(
        free_bytes=15 * gib,
        total_bytes=94 * gib,
        allocated_bytes=72 * gib,
        reserved_bytes=77 * gib,
    )

    assert model._full_block_peak_bytes(source, expanded_bytes) == 12 * gib
    assert model._should_stream_block(source, expanded_bytes, memory=a100)
    assert not model._should_stream_block(source, expanded_bytes, memory=h100)


def test_dlss_full_block_oom_falls_back_to_streaming(monkeypatch, tmp_path):
    weights = {
        "blocks.0.ffn.expand": torch.zeros(32, 128),
    }
    path = tmp_path / "weights.safetensors"
    save_file(weights, path)
    model = DLSS5NR(
        path,
        device="cpu",
        block_stream_threshold_bytes=2**63,
    )
    model.device_ = torch.device("cuda")
    source = torch.zeros(8, 8, 32)
    expected = (source + 1, source + 2)
    calls = []
    failed_buffers = []

    def full(*_args):
        calls.append("full")
        buffer = torch.zeros(16)
        failed_buffers.append(weakref.ref(buffer))
        raise torch.cuda.OutOfMemoryError("allocation failed")

    def streamed(*_args):
        assert failed_buffers[0]() is None
        calls.append("streamed")
        return expected

    def empty_cache():
        assert failed_buffers[0]() is None
        calls.append("empty")

    monkeypatch.setattr(model, "_full_block", full)
    monkeypatch.setattr(model, "_streamed_window_block", streamed)
    monkeypatch.setattr(torch.cuda, "empty_cache", empty_cache)

    actual = model._block(source, 0, 8, 8, (0, 0))

    assert calls == ["full", "empty", "streamed"]
    assert actual is expected


@pytest.mark.parametrize("position", dlss5.POSITIONS)
def test_dlss_retries_after_releasing_completed_enhancement_models(
    monkeypatch, position,
):
    cfg = config(run_dlss5=True, dlss5_position=position)
    calls = []
    failed_buffers = []
    release_finished = workflow._release_finished_enhancement_models

    def enhance(image, **_kwargs):
        calls.append("dlss")
        if calls.count("dlss") == 1:
            buffer = torch.zeros(16)
            failed_buffers.append(weakref.ref(buffer))
            raise torch.cuda.OutOfMemoryError("allocation failed")
        assert failed_buffers[0]() is None
        return image + 0.1

    def release():
        release_finished()
        assert failed_buffers[0]() is None
        calls.append("release")

    monkeypatch.setattr(dlss5, "enhance", enhance)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    monkeypatch.setattr(
        workflow,
        "_release_finished_enhancement_models",
        release,
    )

    result = workflow._run_dlss5(
        cfg,
        torch.zeros(1, 96, 64, 3),
        {},
        {},
        lambda _message: None,
        64,
        96,
        position=position,
    )

    assert calls == ["dlss", "release", "dlss"]
    assert torch.allclose(result, torch.full_like(result, 0.1))


def test_direct_upscale_preserves_ratio_and_configured_device(monkeypatch):
    devices = []
    requested_sizes = []

    def run(_model, image, *, device, output_size=None):
        devices.append(device)
        requested_sizes.append(output_size)
        upscaled = image.repeat_interleave(4, 1).repeat_interleave(4, 2)
        if output_size is not None:
            from imago import image_ops

            return image_ops.resize_bhwc(upscaled, "lanczos", *output_size)
        return upscaled

    monkeypatch.setattr(upscale, "upscale_with_model", run)
    source = torch.rand(1, 96, 64, 3)
    output = upscale.upscale_to_resolution(object(), source, 192, device="cpu")
    assert output.shape == (1, 192, 128, 3)
    assert devices == ["cpu"]
    assert requested_sizes == [(128, 192)]
    assert resolution.expected_output_dimensions(
        64, 96, tiled_redraw_enabled=False, tiled_redraw_upscale_by=2,
        seedvr2_enabled=False, seedvr2_resolution=4096,
        seedvr2_max_resolution=4096, model_upscale_enabled=True,
        model_upscale_resolution=192,
    ) == (128, 192)


def test_dlss_is_last_after_upscale_cleanup_and_tonal_balance(monkeypatch):
    cfg = config(
        run_model_upscale=True, model_upscale_resolution=192,
        run_final_cleanup=True, run_tonal_balance=True, run_dlss5=True,
        dlss5_style=2, dlss5_tone=0.8, dlss5_structure=1.4,
        dlss5_skin=0.2, dlss5_auto_mask=False, dlss5_seed=123,
    )
    plan = resolve_execution_plan(cfg)
    assert [stage.stage_id for stage in plan.finish] == [
        "model-upscale", "cleanup", "tonal-balance", "dlss5",
    ]
    assert "finish.model-upscale" in CAPABILITIES
    assert "finish.dlss5" in CAPABILITIES
    calls = []
    monkeypatch.setattr(workflow, "_cached_upscale_model", lambda *_args: object())

    def direct(_model, image, size, **kwargs):
        calls.append("upscale")
        assert size == 192 and kwargs["device"] == "cpu"
        return torch.zeros(1, 192, 128, 3)

    def finish(name):
        def run(image, *_args, **_kwargs):
            calls.append(name)
            if name == "dlss":
                assert _kwargs == dict(
                    model_root=cfg.model_root, device="cpu", intensity=0.5,
                    style=2, tone=0.8, structure=1.4, skin=0.2,
                    auto_mask=False, seed=123,
                )
            return image + 0.1
        return run

    monkeypatch.setattr(upscale, "upscale_to_resolution", direct)
    monkeypatch.setattr(workflow.final_cleanup, "finish", finish("cleanup"))
    monkeypatch.setattr(workflow.tonal_balance, "finish", finish("tonal"))
    monkeypatch.setattr(dlss5, "enhance", finish("dlss"))
    stages, timings = {}, {}
    result = workflow._run_nondiffusion_enhancements(
        cfg, plan, torch.zeros(1, 96, 64, 3),
        stages, timings, lambda _message: None, 64, 96,
    )
    assert calls == ["upscale", "cleanup", "tonal", "dlss"]
    assert result.shape == (1, 192, 128, 3)
    assert torch.allclose(result, torch.full_like(result, 0.3))
    assert list(stages) == ["model_upscale", "final_cleanup", "tonal_balance", "dlss5"]
    assert list(timings) == list(stages)


@pytest.mark.parametrize("position", dlss5.POSITIONS)
@pytest.mark.parametrize("path", ["none", "model", "seedvr2", "tiled"])
@pytest.mark.parametrize("enabled", [False, True])
def test_dlss_placement_runs_once_at_actual_resolution(
    monkeypatch, position, path, enabled,
):
    from imago import seedvr2

    base = torch.full((1, 96, 64, 3), 0.2)
    calls = []
    dlss_inputs = []

    class Pipeline:
        dit = object()

        def encode_prompt(self, *_args, **_kwargs):
            return torch.zeros(1)

        def empty_latent(self, *_args):
            return torch.zeros(1)

        def sample(self, *_args, **_kwargs):
            return torch.zeros(1)

        def vae_decode(self, _samples):
            return base

    def resize(image):
        calls.append("upscale")
        return image.repeat_interleave(2, 1).repeat_interleave(2, 2) * 0.5

    def blend(_model, image, seed_out, *_args, device="cuda"):
        calls.append("blend")
        assert device == "cpu"
        assert torch.allclose(
            seed_out, image.repeat_interleave(2, 1).repeat_interleave(2, 2) * 0.5,
        )
        return seed_out

    def match(reference, image, *_args):
        calls.append("color_match")
        assert torch.allclose(
            reference, base + (0.1 if enabled and position == "before-upscale" else 0),
        )
        return image

    def finish(name, amount):
        def run(image, *_args, **_kwargs):
            calls.append(name)
            if name == "dlss5":
                dlss_inputs.append(image.clone())
            return image + amount
        return run

    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(workflow, "_cached_pipeline", lambda *_args: Pipeline())
    monkeypatch.setattr(workflow, "_cached_upscale_model", lambda *_args: object())
    monkeypatch.setattr(upscale, "upscale_to_resolution", lambda _model, image, *_args, **_kw: resize(image))
    monkeypatch.setattr(seedvr2, "seedvr2_upscale", lambda image, _cfg: resize(image))
    monkeypatch.setattr(workflow.tiled_redraw, "run_tiled_redraw", lambda _pipe, image, *_args, **_kw: resize(image))
    monkeypatch.setattr(workflow.color_match, "color_match", match)
    monkeypatch.setattr(workflow.blend, "upscale_and_blend", blend)
    monkeypatch.setattr(workflow.final_cleanup, "finish", finish("final_cleanup", 0.02))
    monkeypatch.setattr(workflow.tonal_balance, "finish", finish("tonal_balance", 0.03))
    monkeypatch.setattr(dlss5, "enhance", finish("dlss5", 0.1))
    cfg = replace(
        config(save=False, run_dlss5=enabled, dlss5_position=position),
        run_model_upscale=path == "model", model_upscale_resolution=192,
        run_tiled_redraw=path == "tiled", run_color_match=path == "tiled",
        run_seedvr2=path == "seedvr2", run_blend=path == "seedvr2",
        seedvr2=replace(config().seedvr2, resolution=192, max_resolution=192),
        run_final_cleanup=True, run_tonal_balance=True,
    )
    validate_settings(cfg)
    output = workflow._run_workflow(cfg, inputs=(None, None, None))
    expected = ([] if path == "none" else ["upscale"])
    if path == "seedvr2":
        expected.append("blend")
    if path == "tiled":
        expected.append("color_match")
    expected += ["final_cleanup", "tonal_balance"]
    if enabled:
        expected.insert(0 if position == "before-upscale" else len(expected), "dlss5")
        expected_input = base if position == "before-upscale" else (
            base if path == "none" else base.repeat_interleave(2, 1).repeat_interleave(2, 2) * 0.5
        ) + 0.05
        assert len(dlss_inputs) == 1
        assert dlss_inputs[0].shape == expected_input.shape
        assert torch.allclose(dlss_inputs[0], expected_input)
        assert output.result.stages["dlss5"].shape == expected_input.shape
    else:
        assert dlss_inputs == []
        assert "dlss5" not in output.result.stages
    assert calls == expected
    assert list(output.result.timings).count("dlss5") == int(enabled)
    assert torch.equal(output.result.base_image, base)
    assert output.result.image.shape == (
        base.shape if path == "none" else (1, 192, 128, 3)
    )
    planned = [stage.stage_id for stage in output.plan.finish]
    assert planned.count("dlss5") == int(enabled)
    if enabled:
        assert planned[0 if position == "before-upscale" else -1] == "dlss5"


def test_preset_and_explicit_final_dlss_round_trip():
    base = config()
    preset = JobEnhancement.from_json({"preset": "model-upscale-dlss5"}, base)
    cfg = preset.apply(base, validate_resources=False)
    assert cfg.run_model_upscale and cfg.run_dlss5
    assert preset.preset == "model-upscale"
    assert preset.revision == 1
    assert preset.dlss5.as_json() == dict(
        enabled=True, position="final", intensity=0.5, style=0, tone=1.5, structure=1,
        skin=-1, auto_mask=True, seed=0,
    )
    assert not any((cfg.run_tiled_redraw, cfg.run_color_match, cfg.run_seedvr2, cfg.run_blend))
    assert JobEnhancement.from_config(cfg).as_json() == preset.as_json()
    restored = jobs._restore_config(jobs._snapshot_config(cfg))
    assert restored == cfg
    final = JobEnhancement.from_json(
        {"preset": "seedvr2-blend", "dlss5": {"enabled": True, "intensity": 0.5}},
        base,
    ).apply(base, validate_resources=False)
    assert final.run_dlss5 and final.run_seedvr2 and final.run_blend
    assert final.dlss5_intensity == 0.5


def test_revision_one_keeps_the_original_natural_preset():
    for revision, intensity, tone, seed in [(1, 1, 1, "generation"), (2, 0.5, 1.5, 0)]:
        preset = JobEnhancement.from_json(
            {"preset": "model-upscale-dlss5", "revision": revision}, config(),
        )
        assert (preset.dlss5.intensity, preset.dlss5.tone, preset.dlss5.seed) == (
            intensity, tone, seed,
        )
        profile = resolve_profile("model-upscale-dlss5", revision)
        assert profile["dlss5-intensity"] == intensity
        assert profile["dlss5-tone"] == tone
        assert profile["dlss5-seed"] == seed


def test_visible_processing_presets_do_not_bundle_dlss():
    options = enhancement_preset_options()
    assert "model-upscale" in {item["id"] for item in options}
    assert "model-upscale-dlss5" not in {item["id"] for item in options}
    for option in options:
        plain = JobEnhancement.from_json({"preset": option["id"]}, config())
        assert not plain.dlss5.enabled
        enhanced = JobEnhancement.from_json({
            "preset": option["id"],
            "dlss5": {
                "enabled": True, "position": "before-upscale",
                "intensity": 0.7, "tone": 1.8, "seed": 31,
            },
        }, config())
        assert (enhanced.preset, enhanced.revision) == (plain.preset, plain.revision)
        assert enhanced.dlss5.enabled and enhanced.dlss5.intensity == 0.7
        assert enhanced.dlss5.position == "before-upscale"
        assert enhanced.model_upscale == plain.model_upscale
        assert enhanced.tiled_redraw == plain.tiled_redraw
        assert enhanced.seedvr2 == plain.seedvr2


@pytest.mark.parametrize("stage", [
    {"dlss5": {"enabled": "true"}},
    {"dlss5": {"intensity": float("nan")}},
    {"dlss5": {"intensity": 3}},
    {"dlss5": {"unknown": 1}},
    {"model_upscale": {"enabled": True, "model": "../outside.pth"}},
    {"model_upscale": {"enabled": True, "resolution": 4097}},
    {"model_upscale": {"enabled": True}, "seedvr2": {"enabled": True}},
])
def test_invalid_job_enhancement_is_rejected(stage):
    with pytest.raises(InvalidJobRequest):
        JobEnhancement.from_json(
            {"preset": "base-only", **stage}, config()
        ).apply(config(), validate_resources=False)


def test_dlss_rejects_tiny_final_output_before_generation():
    with pytest.raises(ValueError, match="at least 33"):
        validate_settings(replace(config(run_dlss5=True), width=32))
    validate_settings(replace(
        config(run_dlss5=True, run_model_upscale=True),
        width=32,
    ))
    with pytest.raises(ValueError, match="each input side"):
        validate_settings(replace(
            config(run_dlss5=True, run_model_upscale=True, dlss5_position="before-upscale"),
            width=32,
        ))
    validate_settings(replace(
        config(run_dlss5=True, dlss5_position="before-upscale", dlss5_intensity=0),
        width=32,
    ))


def test_old_custom_recipe_does_not_inherit_new_enabled_stages(tmp_path):
    store = RecipeStore(tmp_path, initial_config=config())
    old = store.get_default().as_json()
    settings = {key: old[key] for key in ("params", "enhancement", "output")}
    settings["enhancement"]["preset"] = "custom"
    settings["enhancement"].pop("revision", None)
    settings["enhancement"].pop("model_upscale")
    settings["enhancement"].pop("dlss5")
    from imago.recipes import normalize_settings

    _, _, enhancement = normalize_settings(
        settings, config(run_dlss5=True, run_model_upscale=True),
    )
    assert enhancement is not None
    assert not enhancement.dlss5.enabled
    assert not enhancement.model_upscale.enabled


@pytest.mark.parametrize("position", dlss5.POSITIONS)
def test_named_recipe_and_queue_keep_dlss_settings_after_restart(tmp_path, monkeypatch, position):
    monkeypatch.setattr(jobs, "validate_enhancement_models", lambda _cfg: None)
    base = config(job_output_dir=str(tmp_path / "output"))
    enhancement = JobEnhancement.from_json(
        {"preset": "model-upscale-dlss5", "dlss5": {
            "position": position,
            "intensity": 0.7, "style": 2, "tone": 1.8, "structure": 0.3,
            "skin": 0.4, "auto_mask": False, "seed": 42,
        }}, base,
    )
    store = RecipeStore(tmp_path / "recipes", initial_config=base)
    original = store.get_default()
    recipe = store.create({
        "name": "Model upscale + DLSS 5",
        "params": original.settings["params"],
        "output": original.settings["output"],
        "enhancement": enhancement.as_json(),
    })
    reopened = RecipeStore(tmp_path / "recipes", initial_config=base)
    assert next(
        item for item in reopened.list() if item.recipe_id == recipe.recipe_id
    ).settings == recipe.settings
    with jobs.SubmittedJobQueue(tmp_path / "queue") as queue:
        submitted = queue.submit({
            "prompt": "synthetic image",
            "enhancement": enhancement.as_json(),
        }, base)
    with jobs.SubmittedJobQueue(tmp_path / "queue") as queue:
        recovered = queue.get(submitted.job_id)
        rendered = recovered.render_config(replace(base, dlss5_intensity=1.9))
        assert rendered.run_dlss5 and rendered.run_model_upscale
        assert rendered.dlss5_intensity == 0.7
        assert rendered.dlss5_position == position
        assert JobEnhancement.from_config(rendered).dlss5 == enhancement.dlss5
        assert recovered.as_json()["effective"]["output"]["width"] == 2731
        assert recovered.as_json()["effective"]["output"]["height"] == 4096


@pytest.mark.parametrize("seed", [17, "generation"])
@pytest.mark.parametrize("position", dlss5.POSITIONS)
def test_metadata_records_dlss_placement_and_direct_model_settings(seed, position):
    cfg = config(
        run_model_upscale=True, run_dlss5=True, dlss5_intensity=0.8,
        dlss5_position=position,
        seed=2**64 - 1,
        dlss5_style=2, dlss5_tone=1.2, dlss5_structure=0.8,
        dlss5_skin=0.3, dlss5_auto_mask=False, dlss5_seed=seed,
    )
    manifest = metadata.build_generation_manifest(
        cfg, "synthetic image", 64, 96,
        execution_plan=resolve_execution_plan(cfg),
    )
    assert manifest["stages"]["dlss5"]["enabled"] is True
    assert manifest["stages"]["dlss5"]["intensity"] == 0.8
    stage = manifest["stages"]["dlss5"]
    assert manifest["schema_version"] == 16
    assert stage["position"] == position
    assert stage["seed"] == (2**32 - 1 if seed == "generation" else seed)
    assert stage["configured_seed"] == seed
    for field in ("style", "tone", "structure", "skin", "auto_mask"):
        assert stage[field] == getattr(cfg, f"dlss5_{field}")
    assert manifest["stages"]["model_upscale"] == {
        "enabled": True, "model": cfg.model_upscale_name, "resolution": 4096,
    }
    index = 0 if position == "before-upscale" else -1
    assert manifest["execution_plan"]["finish"][index] == {"id": "dlss5", "revision": 1}


def test_schema12_queue_does_not_inherit_new_stages(tmp_path):
    base = config(job_output_dir=str(tmp_path / "output"))
    with jobs.SubmittedJobQueue(tmp_path / "queue") as queue:
        submitted = queue.submit({"prompt": "old job"}, base)
        request = json.loads(queue._db.execute(
            "SELECT request_json FROM submitted_jobs WHERE job_id = ?",
            (submitted.job_id,),
        ).fetchone()["request_json"])
        request["schema_version"] = 12
        for key in (
            "run_dlss5", "dlss5_intensity", "run_model_upscale",
            "model_upscale_name", "model_upscale_resolution",
        ):
            request["config"].pop(key)
        request["enhancement"].pop("dlss5")
        request["enhancement"].pop("model_upscale")
        queue._db.execute(
            "UPDATE submitted_jobs SET request_json = ? WHERE job_id = ?",
            (json.dumps(request), submitted.job_id),
        )
        queue._db.commit()
    with jobs.SubmittedJobQueue(tmp_path / "queue") as queue:
        recovered = queue.get(submitted.job_id)
        rendered = recovered.render_config(replace(
            base, run_dlss5=True, run_model_upscale=True,
        ))
        assert not rendered.run_dlss5 and not rendered.run_model_upscale
        assert recovered.request_schema_version == 12


def test_schema14_queue_and_recipe_keep_final_placement(tmp_path, monkeypatch):
    from imago.recipes import normalize_settings

    monkeypatch.setattr(jobs, "validate_enhancement_models", lambda _cfg: None)
    base = config(run_dlss5=True, job_output_dir=str(tmp_path / "output"))
    settings = RecipeStore(tmp_path / "recipes", initial_config=base).get_default().settings
    settings["enhancement"]["dlss5"].pop("position")
    _, _, recipe = normalize_settings(
        settings, replace(base, dlss5_position="before-upscale"),
    )
    assert recipe.dlss5.position == "final"
    assert recipe.dlss5.tone == base.dlss5_tone
    with jobs.SubmittedJobQueue(tmp_path / "queue") as queue:
        submitted = queue.submit({"prompt": "old DLSS job"}, base)
        request = json.loads(queue._db.execute(
            "SELECT request_json FROM submitted_jobs WHERE job_id = ?",
            (submitted.job_id,),
        ).fetchone()["request_json"])
        request["schema_version"] = 14
        request["config"].pop("dlss5_position")
        request["enhancement"]["dlss5"].pop("position")
        queue._db.execute(
            "UPDATE submitted_jobs SET request_json = ? WHERE job_id = ?",
            (json.dumps(request), submitted.job_id),
        )
        queue._db.commit()
    with jobs.SubmittedJobQueue(tmp_path / "queue") as queue:
        recovered = queue.get(submitted.job_id)
        rendered = recovered.render_config(replace(base, dlss5_position="before-upscale"))
        assert recovered.request_schema_version == 14
        assert recovered.enhancement.dlss5.position == "final"
        assert rendered.dlss5_position == "final"
        assert rendered.dlss5_tone == base.dlss5_tone
        assert rendered.dlss5_seed == base.dlss5_seed


def test_schema13_queue_and_saved_recipe_keep_legacy_controls(tmp_path, monkeypatch):
    monkeypatch.setattr(jobs, "validate_enhancement_models", lambda _cfg: None)
    base = config(job_output_dir=str(tmp_path / "output"), seed=12345)
    legacy = JobEnhancement.from_json(
        {"preset": "model-upscale-dlss5", "revision": 1}, base,
    ).as_json()
    legacy["dlss5"] = {"enabled": True, "intensity": 0.7}
    legacy["preset"] = "custom"
    legacy.pop("revision", None)
    from imago.recipes import normalize_settings

    params = RecipeStore(tmp_path / "recipes", initial_config=base).get_default().settings["params"]
    _, _, restored_recipe = normalize_settings({
        "params": {**params, "seed": "random"}, "enhancement": legacy,
    }, base)
    assert restored_recipe.dlss5.as_json() == {
        "enabled": True, **dlss5.LEGACY_CONTROLS, "intensity": 0.7,
    }
    with jobs.SubmittedJobQueue(tmp_path / "queue") as queue:
        submitted = queue.submit({"prompt": "old DLSS job", "enhancement": legacy}, base)
        request = json.loads(queue._db.execute(
            "SELECT request_json FROM submitted_jobs WHERE job_id = ?",
            (submitted.job_id,),
        ).fetchone()["request_json"])
        request["schema_version"] = 13
        request["enhancement"]["dlss5"] = legacy["dlss5"]
        for field in dlss5.LEGACY_CONTROLS:
            if field != "intensity":
                request["config"].pop(f"dlss5_{field}")
        queue._db.execute(
            "UPDATE submitted_jobs SET request_json = ? WHERE job_id = ?",
            (json.dumps(request), submitted.job_id),
        )
        queue._db.commit()
    with jobs.SubmittedJobQueue(tmp_path / "queue") as queue:
        recovered = queue.get(submitted.job_id)
        rendered = recovered.render_config(base)
        assert recovered.request_schema_version == 13
        assert rendered.dlss5_intensity == 0.7
        assert rendered.dlss5_tone == 1
        assert rendered.dlss5_seed == "generation"
        assert rendered.resolve_dlss5_seed() == 12345


@pytest.mark.skipif(
    not os.environ.get("IMAGO_DLSS5_MODEL_ROOT"),
    reason="explicit local DLSS5NR weights required",
)
@pytest.mark.parametrize("controls", [
    dict(style=0, intensity=0.5, tone=1.5, structure=1, skin=-1, auto_mask=True, seed=0),
    dict(style=2, intensity=0.8, tone=0.7, structure=1.6, skin=0.4, auto_mask=False, seed=42),
])
def test_real_weights_cuda_full_graph(controls):
    assert torch.cuda.is_available()
    root = os.environ["IMAGO_DLSS5_MODEL_ROOT"]
    image = torch.rand(1, 97, 65, 4, generator=torch.Generator().manual_seed(7))
    output = dlss5.enhance(image, model_root=root, device="cuda", **controls)
    repeated = dlss5.enhance(image, model_root=root, device="cuda", **controls)
    assert output.shape == image.shape
    assert torch.isfinite(output).all()
    assert 0 <= output.min() <= output.max() <= 1
    assert torch.equal(output[..., 3], image[..., 3])
    assert torch.equal(output, repeated)
    assert not torch.equal(output[..., :3], image[..., :3])
    dlss5._load_model.cache_clear()
