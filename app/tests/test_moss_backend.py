import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from imago import restoration, workflow
from imago.backends import registry
from imago.backends.configuration import RuntimeEnvironment
from imago.backends.moss_image import MossBackend, MossRuntime, apply_adapter, model_config
from imago.bundles import declared_bundle, generate
from imago.metadata import PNG_KEY, build_generation_manifest
from imago.planning import resolve_execution_plan


def config(**updates):
    return replace(
        workflow.WorkflowConfig(
            dit_model_name="moss_image_sft", loras=[], steps=50, cfg=3,
            sampler_name="euler", scheduler="moss", width=32, height=32,
            run_seedvr2=False, run_blend=False, device="cpu", dtype=torch.float32,
            prompt="A simple geometric poster", seed=42,
        ),
        **updates,
    )


def runtime(cfg):
    return MossRuntime(model_config(
        RuntimeEnvironment.from_config(cfg), resolve_execution_plan(cfg),
    ))


def two_pass_config(**updates):
    return config(
        moss_workflow="two-pass", steps=25, sampler_name="er_sde",
        scheduler="simple", width=64, height=96, **updates,
    )


def test_two_pass_plan_is_explicit_and_does_not_change_standard_or_dmd():
    cfg = two_pass_config()
    plan = resolve_execution_plan(cfg)
    assert plan.render.strategy == "moss-two-pass"
    assert plan.render.denoise.program_id == "moss-image-two-pass"
    assert [(p.width, p.height, p.steps, p.start_step, p.end_step, p.seed_offset)
            for p in plan.render.denoise.passes] == [
        (48, 64, 18, 0, 15, 0), (64, 96, 25, 5, 25, 0),
    ]
    assert not plan.render.denoise.passes[0].force_full_denoise
    assert plan.render.denoise.passes[1].force_full_denoise
    protocol = build_generation_manifest(cfg, cfg.prompt, 64, 96, execution_plan=plan)["base"]["moss_image"]
    assert protocol["workflow"] == "two-pass"
    assert protocol["uncond_skip_layers"] == []
    assert protocol["latent_upscale"] == {"method": "bicubic", "scale": 1.5}
    assert protocol["passes"] == plan.render.denoise.as_json()["passes"]
    standard = resolve_execution_plan(config())
    assert standard.render.denoise.steps == 50
    assert not standard.render.denoise.passes
    with pytest.raises(ValueError, match="requires a MOSS SFT"):
        resolve_execution_plan(replace(cfg, dit_model_name="moss_image_sft_dmd", steps=8, cfg=1))


@pytest.mark.parametrize("updates, message", [
    ({"steps": 50}, "25 steps"), ({"scheduler": "moss"}, "scheduler=simple"),
    ({"sampler_name": "euler"}, "sampler=er_sde"),
    ({"height": 80}, "multiples of 32"),
    ({"moss_workflow": "unknown"}, "moss-workflow must be one of"),
])
def test_two_pass_rejects_incompatible_settings(updates, message):
    with pytest.raises(ValueError, match=message):
        resolve_execution_plan(replace(two_pass_config(), **updates))


@pytest.mark.parametrize("seed", [42, (1 << 64) - 1])
def test_two_pass_uses_partial_schedules_bicubic_latents_and_independent_noise(monkeypatch, seed):
    from imago import sampling

    cfg = two_pass_config()
    pipe = runtime(cfg)
    passes = resolve_execution_plan(cfg).render.denoise.passes
    calls = []

    def sample(velocity, noise, latent, sigmas, sampler, model_sampling, **kwargs):
        calls.append((noise.clone(), latent.clone(), sigmas.clone(), kwargs["seed"]))
        if len(calls) == 1:
            assert noise.shape == (1, 128, 4, 3)
            return torch.arange(noise.numel(), dtype=torch.float32).reshape(noise.shape) / 100
        return latent

    monkeypatch.setattr(sampling, "sample", sample)
    positive = negative = torch.zeros(1, 3, 16)
    result = pipe._sample_passes(positive, negative, 3, seed, 1, passes)
    assert result.shape == (1, 128, 6, 4)
    assert [len(c[2]) - 1 for c in calls] == [15, 20]
    assert calls[1][2][-1] == 0
    assert [c[3] for c in calls] == [seed, seed]
    for noise, _latent, _sigmas, pass_seed in calls:
        expected = torch.randn(noise.shape, generator=torch.Generator("cpu").manual_seed(pass_seed))
        torch.testing.assert_close(noise, expected)
    coarse = torch.arange(calls[0][0].numel(), dtype=torch.float32).reshape(calls[0][0].shape) / 100
    torch.testing.assert_close(
        calls[1][1], torch.nn.functional.interpolate(coarse, size=(6, 4), mode="bicubic", align_corners=False),
    )


@pytest.mark.parametrize("cfg_scale", [1, 3])
@pytest.mark.parametrize("seed", [42, (1 << 64) - 1])
def test_two_pass_real_solver_is_finite_deterministic_batched_and_uses_full_cfg(cfg_scale, seed):
    cfg = two_pass_config(cfg=cfg_scale, batch_size=2)
    pipe = runtime(cfg)
    calls = []

    def dit(latent, timestep, conditioning, *, skip_layers=()):
        assert skip_layers == ()
        assert latent.dtype == torch.float32
        calls.append(latent.shape[-2:])
        return latent * 0.15 + conditioning.mean()

    pipe._dit = dit
    passes = resolve_execution_plan(cfg).render.denoise.passes
    positive, negative = torch.ones(2, 3, 16), torch.zeros(2, 3, 16)
    first = pipe._sample_passes(positive, negative, cfg_scale, seed, 2, passes)
    count = 2 if cfg_scale != 1 else 1
    assert calls.count((4, 3)) == 15 * count
    assert calls.count((6, 4)) == 20 * count
    assert torch.isfinite(first).all()
    second = pipe._sample_passes(positive, negative, cfg_scale, seed, 2, passes)
    torch.testing.assert_close(first, second, rtol=0, atol=0)


def test_two_pass_job_switch_and_recipe_snapshot_roundtrip(tmp_path):
    from imago.jobs import JobParameters
    from imago.recipes import RecipeStore

    base = config()
    selected = JobParameters.from_json({"moss_workflow": "two-pass"}).apply_recipe(base, "poster")
    assert (selected.steps, selected.sampler_name, selected.scheduler) == (25, "er_sde", "simple")
    assert (base.steps, base.moss_workflow) == (50, "standard")
    saved = JobParameters.effective_json(selected)
    assert saved["moss_workflow"] == "two-pass"
    restored = JobParameters.from_json(saved).apply_recipe(base, "poster")
    assert resolve_execution_plan(restored).as_json(include_fingerprint=False) == resolve_execution_plan(selected).as_json(include_fingerprint=False)
    store = RecipeStore(tmp_path, initial_config=base)
    recipe = store.create({
        "name": "MOSS two-pass", "params": saved,
        "enhancement": {"preset": "base-only", "revision": 1},
        "output": {"format": "png"},
    })
    reloaded = RecipeStore(tmp_path, initial_config=base)
    assert next(item for item in reloaded.list() if item.recipe_id == recipe.recipe_id).settings["params"]["moss_workflow"] == "two-pass"
    standard = JobParameters.from_json({"moss_workflow": "standard"}).apply_recipe(selected, "poster")
    assert (standard.steps, standard.sampler_name, standard.scheduler) == (25, "er_sde", "beta")
    fast = JobParameters.from_json({"moss_workflow": "fast"}).apply_recipe(standard, "poster")
    assert (fast.steps, fast.cfg, fast.sampler_name, fast.scheduler) == (12, 3.0, "er_sde", "simple")
    fast_plan = resolve_execution_plan(fast)
    assert fast_plan.render.denoise.program_id == "moss-image-fast-dmd"
    assert len(fast_plan.render.foundation.static_adapters) == 1
    assert fast_plan.render.foundation.static_adapters[0].strength == 0.5
    from imago.recipes import normalize_settings

    legacy = JobParameters.effective_json(base)
    del legacy["moss_workflow"]
    normalized, parsed, _ = normalize_settings({"params": legacy}, selected)
    assert normalized["params"]["moss_workflow"] == "standard"
    assert parsed.apply_recipe(selected, "poster").moss_workflow == "standard"


def test_two_pass_profile_keeps_existing_profiles_and_service_defaults(tmp_path):
    from imago.cli import config_from_args, main, parse_args

    path = str(tmp_path / "two-pass.toml")
    assert main(["--generate-config", path]) == 0
    assert main(["--config", path, "--apply-profile", "moss-image-sft-two-pass"]) == 0
    cfg = config_from_args(parse_args(["--config", path]))
    assert cfg.moss_workflow == "two-pass"
    assert cfg.resolve_size() == (2048, 2048)
    assert (cfg.steps, cfg.cfg, cfg.sampler_name, cfg.scheduler) == (25, 3, "er_sde", "simple")
    assert cfg.run_seedvr2 and cfg.run_blend
    assert resolve_execution_plan(cfg).render.denoise.passes[0].width == 1360


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("dmd", [False, True])
def test_native_runtime_matches_official_euler_cfg_noise_and_latent_unpack(batch_size, dmd):
    cfg = config(
        dit_model_name="moss_image_sft_dmd" if dmd else "moss_image_sft",
        steps=8 if dmd else 1, cfg=1 if dmd else 3, batch_size=batch_size,
    )
    pipe = runtime(cfg)
    calls = []

    def dit(latent, timestep, conditioning, *, skip_layers=()):
        assert latent.shape[0] == conditioning.shape[0] == batch_size
        calls.append(skip_layers)
        return torch.full_like(latent, 1 if skip_layers else 2)

    class VAE:
        config = SimpleNamespace(batch_norm_eps=1)
        bn = SimpleNamespace(running_var=torch.zeros(128), running_mean=torch.zeros(128))

        def decode(self, latent, *, return_dict):
            self.latent = latent
            return (torch.zeros(batch_size, 3, 32, 32),)

    pipe._dit, pipe._vae = dit, VAE()
    conditioning = torch.zeros(1, 3, 16)
    images = pipe.sample(
        conditioning, None if dmd else conditioning,
        width=32, height=32, steps=cfg.steps, cfg=cfg.cfg, seed=42,
        batch_size=batch_size,
    )
    noise = torch.randn(
        batch_size, 128, 2, 2,
        generator=torch.Generator("cpu").manual_seed(42), dtype=torch.float32,
    )
    expected = torch.nn.functional.pixel_shuffle(noise - (2 if dmd else 4), 2)
    torch.testing.assert_close(pipe._vae.latent, expected)
    assert calls == ([()] * 8 if dmd else [(), (22,)])
    assert images.shape == (batch_size, 32, 32, 3)
    assert images.dtype == torch.float32 and torch.all(images == 0.5)


def test_native_adapter_validates_before_mutation_and_preserves_fp32_updates():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.ModuleDict({
                "q": torch.nn.Linear(2, 2, bias=False),
            })])

    model = Model().to(torch.bfloat16)
    projection = model.layers[0]["q"]
    with torch.no_grad():
        projection.weight.fill_(1)
    weights = {
        "diffusion_model.layers.0.q.lora_down.weight": torch.tensor([[1.0, 0.0]]),
        "diffusion_model.layers.0.q.lora_up.weight": torch.full((2, 1), 0.0001),
    }
    invalid = {**weights, "unknown.weight": torch.ones(1)}
    with pytest.raises(ValueError, match="matching native projection"):
        apply_adapter(model, invalid, complete=True)
    assert not hasattr(model.layers[0]["q"], "adapters")
    original = projection.weight.detach().clone()
    assert apply_adapter(model, weights, complete=True) == 1
    adapted = model.layers[0]["q"]
    output = adapted(torch.tensor([[1.0, -1.0]], dtype=torch.bfloat16))
    torch.testing.assert_close(output, torch.full_like(output, 0.0001))
    torch.testing.assert_close(adapted.weight, original)
    assert adapted.adapters[0].down.dtype == torch.float32


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("model", ["moss_image_sft", "moss_image_sft_dmd"])
def test_both_native_backends_keep_main_pixel_finishing(model, direct):
    cfg = config(
        dit_model_name=model, steps=8 if model.endswith("_dmd") else 50,
        cfg=1 if model.endswith("_dmd") else 3,
        run_seedvr2=not direct, run_blend=not direct,
        run_model_upscale=direct, run_final_cleanup=True, run_tonal_balance=True,
        run_dlss5=True,
        restoration_mode=next(mode for mode in restoration.MODES if mode != "off"),
    )
    stages = {stage.stage_id for stage in resolve_execution_plan(cfg).finish}
    assert {"cleanup", "restoration", "tonal-balance", "dlss5"} <= stages
    assert ({"model-upscale"} if direct else {"seedvr2", "blend"}) <= stages


def test_managed_adapter_and_every_shard_are_recorded_in_common_provenance():
    cfg = config(dit_model_name="moss_image_sft_dmd", steps=8, cfg=1)
    plan = resolve_execution_plan(cfg)
    manifest = build_generation_manifest(cfg, cfg.prompt, 32, 32, execution_plan=plan)
    assert manifest["backend"]["id"] == "moss_image_dmd"
    components = {component["role"]: component for component in manifest["model_bundle"]["components"]}
    assert len([name for name in components["dit"]["files"] if name.endswith(".safetensors")]) == 3
    assert len([name for name in components["text_encoder"]["files"] if name.endswith(".safetensors")]) == 4
    adapter = components["adapter"]["asset"]
    assert adapter.startswith("loras/_internal/")
    assert adapter.endswith("__v1.0.0.safetensors")
    assert manifest["base"]["moss_image"]["distillation"]["asset"] == adapter
    assert plan.render.foundation.static_adapters[0].lifecycle == "runtime-unmerged"
    assert not manifest["models"]["loras"]


def test_native_backend_uses_common_batched_image_output_and_metadata(tmp_path, monkeypatch):
    class Runtime(MossRuntime):
        def encode(self, prompt):
            return torch.zeros(1, 3, 16)

        def sample(self, positive, negative, **kwargs):
            return torch.full(
                (kwargs["batch_size"], kwargs["height"], kwargs["width"], 3), 0.5,
            )

    backend = MossBackend(runtime_factory=Runtime)
    monkeypatch.setitem(registry._INSTANCES, "moss_image", backend)
    monkeypatch.setattr(workflow, "preflight", lambda cfg: None)
    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    cfg = config(
        model_root=str(tmp_path / "models"), output_dir=str(tmp_path / "output"),
        subdir="shared", save=True, extension="png", batch_size=2,
    )
    workflow.run_workflow(cfg)
    images = list((tmp_path / "output" / "shared").rglob("*.png"))
    assert len(images) == 2
    for path in images:
        with Image.open(path) as image:
            manifest = json.loads(image.info[PNG_KEY])
            assert image.size == (32, 32)
        assert manifest["backend"]["id"] == "moss_image"
        assert manifest["models"]["diffusion"] == "moss_image_sft"
        assert manifest["base"]["batch_size"] == 2
    backend.release()


@pytest.mark.parametrize("deny_retry", [False, True])
def test_admission_retries_after_releasing_only_completed_enhancement_caches(monkeypatch, deny_retry):
    from imago.residency import MemoryAdmissionError, ResidencyManager

    cfg = config()
    plan = resolve_execution_plan(cfg)
    backend = MossBackend(residency=ResidencyManager())
    pipe = backend.runtime(cfg, plan)
    pipe._dit = torch.nn.Linear(1, 1)
    dit = pipe._dit
    events = []

    def admit(*args):
        events.append("admit")
        if events.count("admit") == 1 or deny_retry:
            raise MemoryAdmissionError("incoming model needs more room")

    monkeypatch.setattr(workflow, "resolve_backend", lambda plan: backend)
    monkeypatch.setattr(workflow, "admit_render", admit)
    monkeypatch.setattr(workflow, "_release_finished_enhancement_models", lambda: events.append("finish"))
    monkeypatch.setattr(workflow.dlss5, "release_model", lambda: events.append("dlss"))
    if deny_retry:
        with pytest.raises(MemoryAdmissionError, match="incoming model"):
            workflow._cached_pipeline(cfg, plan)
    else:
        assert workflow._cached_pipeline(cfg, plan) is pipe
    assert events == ["admit", "finish", "dlss", "admit"]
    assert pipe._dit is dit
    backend.release()


def test_bundle_generator_rejects_undeclared_directory_and_missing_native_roles():
    with pytest.raises(ValueError, match="unknown asset"):
        generate("""
model_bundles:
  - id: missing
    name: Missing
    backend: moss_image
    family: moss_image
    components:
      - {role: dit, asset: diffusion_models/arbitrary}
""")
    with pytest.raises(ValueError, match="lacks text_encoder"):
        generate("""
comfyui_model_assets:
  - destination: diffusion_models/dit.safetensors
    size_bytes: 1
    sha256: pinned
model_bundles:
  - id: incomplete
    name: Incomplete
    backend: moss_image
    family: moss_image
    components:
      - {role: dit, asset: diffusion_models/dit.safetensors}
""")
    bundle = declared_bundle("moss-image-sft-dmd")
    assert bundle.model == "moss_image_sft_dmd"
    assert bundle.component("dit") == declared_bundle("moss-image-sft").component("dit")


def test_catalog_model_ids_are_required_unique_and_independent_of_checkpoint_paths():
    manifest = {
        "comfyui_model_assets": [{
            "destination": "diffusion_models/shared.safetensors",
            "size_bytes": 1, "sha256": "pinned",
        }],
        "model_bundles": [{
            "id": f"variant-{index}", "name": model, "model": model,
            "backend": "custom", "family": "custom",
            "components": [{"role": "dit", "asset": "diffusion_models/shared.safetensors"}],
        } for index, model in enumerate(("base", "adapted"))],
    }
    catalog = generate(json.dumps(manifest))
    assert [bundle["model"] for bundle in catalog["bundles"]] == ["base", "adapted"]
    assert all(
        bundle["components"][0]["asset"] == "diffusion_models/shared.safetensors"
        for bundle in catalog["bundles"]
    )
    manifest["model_bundles"][1]["model"] = "base"
    with pytest.raises(ValueError, match="duplicate model ID"):
        generate(json.dumps(manifest))
    del manifest["model_bundles"][1]["model"]
    with pytest.raises(ValueError, match="non-empty model ID"):
        generate(json.dumps(manifest))


def test_moody_profile_matches_v4_v6_and_v7_checkpoints():
    from imago.moss_profiles import is_moody_v2_model, standard_moss_profile

    for name in (
        "moss_image/moss-moody-mix__v4.1-fp8.safetensors",
        "moss_image/moss-moody-mix__v6-int8_convrot.safetensors",
        "moss_image/moss-moody-mix__v7.2-fp8.safetensors",
    ):
        assert is_moody_v2_model(name)
        assert standard_moss_profile(name).profile_id == "universal"
    assert not is_moody_v2_model("custom_moss.safetensors")


def test_moss_backend_native_redraw_whole_frame_and_tiled():
    from imago.backends.base import RedrawBackend
    from imago.backends.moss_image import MossBackend, MossRuntime
    from imago.tiled_redraw import TiledRedrawParams

    cfg = config(steps=25, sampler_name="er_sde", scheduler="beta", run_tiled_redraw=True)
    plan = resolve_execution_plan(cfg)
    assert any(stage.stage_id == "tiled-redraw" for stage in plan.finish)
    backend = MossBackend()
    assert isinstance(backend, RedrawBackend)

    pipe = runtime(cfg)
    dit_calls = []

    def dit(latent, timestep, conditioning, *, skip_layers=()):
        dit_calls.append(tuple(latent.shape))
        return torch.zeros_like(latent)

    class FakeVAE:
        bn = SimpleNamespace(running_var=torch.ones(128), running_mean=torch.zeros(128))
        config = SimpleNamespace(batch_norm_eps=0.0)

        def encode(self, x):
            b, _c, h, w = x.shape
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: torch.zeros(b, 32, h // 8, w // 8)))

        def decode(self, z, return_dict=False):
            b, _c, h, w = z.shape
            return (torch.zeros(b, 3, h * 8, w * 8),)

    pipe._dit = dit
    pipe._vae = FakeVAE()
    img = torch.full((1, 64, 64, 3), 0.5)
    pos = neg = torch.zeros(1, 3, 16)
    params = TiledRedrawParams(
        upscale_by=1.5, seed=7, steps=25, cfg=1.0,
        sampler_name="er_sde", scheduler="beta", denoise=0.2,
    )
    from imago.backends.base import RedrawRequest

    out = backend.redraw(
        pipe,
        RedrawRequest(
            image=img,
            conditioning=pos,
            negative=neg,
            upscale_model=None,
            params=params,
        ),
    )
    assert out.shape == (1, 96, 96, 3)
    # 5 active denoising steps x 2 (CFG auto-lifted from 1.0 to 2.5 for non-DMD MOSS)
    assert len(dit_calls) == 10
    assert all(shape == (1, 128, 6, 6) for shape in dit_calls)


def test_moss_forward_features_and_head_match_forward():
    from imago.models.moss_image import MOSSImageTransformer

    torch.manual_seed(0)
    model = MOSSImageTransformer(
        dim=32, ffn_dim=64, num_heads=2, num_layers=2, text_dim=16, freq_dim=8, latent_channels=8,
    ).eval()
    x = torch.randn(1, 8, 2, 2)
    t = torch.tensor([500.0])
    ctx = torch.randn(1, 4, 16)
    with torch.no_grad():
        full = model(x, t, ctx)
        feat_out, hidden = model.forward_features(x, t, ctx)
        head_out = model.forward_head(hidden, t, 2, 2)
    torch.testing.assert_close(full, feat_out)
    torch.testing.assert_close(full, head_out)


def test_moss_apply_adapter_supports_peft_proj_fused_qkv_and_default_alpha():
    from imago.backends.moss_image import apply_adapter
    from imago.models.moss_image import MOSSImageTransformer

    torch.manual_seed(0)
    dim, ffn_dim, rank = 32, 64, 4
    # Build two identical models: one unfused, one with fused _qkv_fused.
    unfused = MOSSImageTransformer(
        dim=dim, ffn_dim=ffn_dim, num_heads=2, num_layers=2, text_dim=16, freq_dim=8, latent_channels=8,
    ).eval()
    fused = MOSSImageTransformer(
        dim=dim, ffn_dim=ffn_dim, num_heads=2, num_layers=2, text_dim=16, freq_dim=8, latent_channels=8,
    ).eval()
    fused.load_state_dict(unfused.state_dict())
    fused.optimize_for_inference(int8_turbo=False)
    assert fused.layers[0]._qkv_fused is not None

    lora = {
        "diffusion_model.layers.0.proj.qkv.lora_A.weight": torch.randn(rank, dim) * 0.1,
        "diffusion_model.layers.0.proj.qkv.lora_B.weight": torch.randn(3 * dim, rank) * 0.1,
        "diffusion_model.layers.0.proj.o.lora_A.weight": torch.randn(rank, dim) * 0.1,
        "diffusion_model.layers.0.proj.o.lora_B.weight": torch.randn(dim, rank) * 0.1,
        "diffusion_model.layers.0.proj.ffn_up_gate.lora_A.weight": torch.randn(rank, dim) * 0.1,
        "diffusion_model.layers.0.proj.ffn_up_gate.lora_B.weight": torch.randn(2 * ffn_dim, rank) * 0.1,
        "diffusion_model.layers.0.proj.ffn_down.lora_A.weight": torch.randn(rank, ffn_dim) * 0.1,
        "diffusion_model.layers.0.proj.ffn_down.lora_B.weight": torch.randn(dim, rank) * 0.1,
    }
    assert apply_adapter(unfused, lora, strength=0.8, default_alpha=2.0) == 6
    assert apply_adapter(fused, lora, strength=0.8, default_alpha=2.0) == 4

    x = torch.randn(1, 8, 2, 2)
    t = torch.tensor([500.0])
    ctx = torch.randn(1, 4, 16)
    with torch.no_grad():
        torch.testing.assert_close(unfused(x, t, ctx), fused(x, t, ctx), atol=1e-4, rtol=1e-4)


def test_spectrum_chebyshev_forecaster_and_er_sde_bridge():
    from imago import sampling
    from imago.backends.moss_image.sampling import MossFlowSampling
    from imago.backends.moss_image.spectrum import (
        ChebyshevFeatureForecaster,
        ErSdeSpectrumBridge,
        SpectrumConfig,
    )

    # Linear trajectory should be extrapolated accurately by Chebyshev + linear blend.
    fc = ChebyshevFeatureForecaster(SpectrumConfig())
    base = torch.ones(1, 16, 8)
    slope = torch.linspace(-1.0, 1.0, 8).view(1, 1, 8)
    for step in range(4):
        fc.record(step, base + step * slope)
    pred4 = fc.predict(4)
    torch.testing.assert_close(pred4, base + 4 * slope, atol=1e-2, rtol=1e-2)

    # ER-SDE bridge skips model evaluations on forecast steps while keeping output finite.
    ms = MossFlowSampling()
    sigmas = sampling.calculate_sigmas(ms, "simple", 15)
    calls = 0

    def model_fn(x, sigma):
        nonlocal calls
        calls += 1
        return x * 0.1

    bridge = ErSdeSpectrumBridge(15)
    x0 = torch.randn(1, 8, 4, 4)
    out = sampling.sample(
        model_fn, x0, torch.zeros_like(x0), sigmas, "er_sde", ms,
        seed=42, spectrum_bridge=bridge,
    )
    assert torch.isfinite(out).all()
    assert bridge.schedule.forecast_steps > 0
    assert calls == bridge.schedule.actual_steps < 15

