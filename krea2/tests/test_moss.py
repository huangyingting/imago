import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch

from krea2pipe import loaders, moss, workflow
from krea2pipe.backends.configuration import RuntimeEnvironment
from krea2pipe.backends.moss_image import MossBackend, MossRuntime, model_config
from krea2pipe.bundles import declared_bundle
from krea2pipe.jobs import InvalidJobRequest, JobParameters
from krea2pipe.metadata import build_generation_manifest
from krea2pipe.models.moss_image import MOSSImageTransformer, moss_sigmas
from krea2pipe.pipeline import Krea2Models
from krea2pipe.planning import resolve_execution_plan
from krea2pipe.recipes import InvalidRecipeRequest, RecipeStore, normalize_settings
from krea2pipe.validation import validate_models, validate_settings


def install_shared_bundle(root, bundle_id):
    selected = declared_bundle(bundle_id)
    configs = {
        "dit": {"_class_name": "MOSSImageTransformer"},
        "text_encoder": {"model_type": "qwen3_5"},
        "vae": {"_class_name": "AutoencoderKLFlux2"},
    }
    for component in selected.components:
        for path in component.paths(str(root)):
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.name == "config.json":
                path.write_text(json.dumps(configs[component.role]))
            elif path.name.endswith(".index.json"):
                path.write_text(json.dumps({
                    "weight_map": {
                        f"weight.{index}": filename
                        for index, filename in enumerate(component.files)
                        if filename.endswith(".safetensors")
                    },
                }))
            else:
                path.write_bytes(b"test asset")
    return root / selected.component("dit").asset


@pytest.fixture
def shared_bundle(tmp_path):
    return install_shared_bundle(tmp_path, "moss-image-sft")


@pytest.fixture
def shared_dmd_bundle(shared_bundle):
    return install_shared_bundle(shared_bundle.parents[1], "moss-image-sft-dmd")


def moss_config(**updates):
    return replace(
        workflow.WorkflowConfig(
            dit_model_name=moss.MODEL_NAME, loras=[], steps=50, cfg=3,
            sampler_name="euler", scheduler="moss", width=1024, height=1024,
            run_seedvr2=False, run_blend=False, device="cpu", dtype=torch.float32,
        ),
        **updates,
    )


@pytest.fixture
def bundle(tmp_path):
    root = tmp_path / "diffusion_models" / moss.MODEL_NAME
    root.mkdir(parents=True)
    (root / "model_index.json").write_text(json.dumps({"_class_name": "MOSSImagePipeline"}))
    for component, config in (
        ("transformer", {"_class_name": "MOSSImageTransformer"}),
        ("text_encoder", {"model_type": "qwen3_5"}),
        ("vae", {"_class_name": "AutoencoderKLFlux2"}),
    ):
        directory = root / component
        directory.mkdir()
        (directory / "config.json").write_text(json.dumps(config))
        filename = "model.safetensors" if component == "text_encoder" else "diffusion_pytorch_model.safetensors"
        (directory / filename).write_bytes(b"test weight")
    (root / "tokenizer").mkdir()
    for filename in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        (root / "tokenizer" / filename).write_text("{}")
    return root


def test_moss_bundle_catalog_and_preflight_do_not_require_krea_weights(shared_bundle):
    root = str(shared_bundle.parents[1])
    cfg = moss_config(model_root=root)
    assert loaders.available_generation_models(root) == [moss.SHARED_MODEL_NAME]
    assert loaders.require_generation_model(moss.MODEL_NAME, root) == str(shared_bundle)
    assert loaders.require_generation_model(moss.SHARED_MODEL_NAME, root) == str(shared_bundle)
    validate_settings(cfg)
    validate_models(cfg)
    (shared_bundle.parents[1] / "vae/moss_image_flux2/diffusion_pytorch_model.safetensors").unlink()
    assert loaders.available_generation_models(root) == []
    with pytest.raises(FileNotFoundError, match="MOSS model bundle is incomplete"):
        validate_models(cfg)


def test_moss_rejects_invalid_or_missing_shards(bundle):
    index = bundle / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"x": "../outside.safetensors"}}))
    with pytest.raises(ValueError, match="shard path"):
        moss.require_bundle(moss.MODEL_NAME, str(bundle.parents[1]))
    index.write_text(json.dumps({"weight_map": {"x": "missing.safetensors"}}))
    with pytest.raises(FileNotFoundError, match="missing.safetensors"):
        moss.require_bundle(moss.MODEL_NAME, str(bundle.parents[1]))


@pytest.mark.parametrize(
    ("updates", "feature"),
    [
        ({"loras": [("krea.safetensors", 1)]}, "LoRAs"),
        ({"edit_subject_image": "subject.png"}, "Identity Edit"),
        ({"style_reference_images": ("style.png",)}, "Style Reference"),
        ({"structure_control_image": "depth.png"}, "structure control"),
        ({"visual_relay_mode": "fast"}, "visual relay"),
        ({"performance_mode": "fast"}, "Fast performance"),
        ({"variation_mode": "explore"}, "Explore variation"),
        ({"run_tiled_redraw": True}, "tiled redraw"),
        ({"anatomy_review": True}, "anatomy review"),
        ({"negative_guidance_strength": 0.5}, "negative-conditioning guidance"),
        ({"decode_vae_name": "qwen.safetensors"}, "separate decode VAE"),
        ({"sampler_name": "er_sde"}, "sampler=euler"),
        ({"scheduler": "simple"}, "scheduler=moss"),
        ({"width": 1016}, "multiples of 16"),
    ],
)
def test_moss_plan_rejects_krea_features(updates, feature):
    with pytest.raises(ValueError, match=feature):
        resolve_execution_plan(moss_config(**updates))


def test_moss_plan_and_job_defaults_are_model_specific():
    cfg = JobParameters(model=moss.MODEL_NAME).apply_recipe(
        workflow.WorkflowConfig(), '{"summary":{"caption":"A poster"}}',
    )
    validate_settings(cfg)
    plan = resolve_execution_plan(cfg)
    assert (plan.render.denoise.steps, plan.render.denoise.cfg) == (50, 3)
    assert plan.render.denoise.program_id == "moss-image"
    assert plan.render.foundation.model == moss.SHARED_MODEL_NAME
    assert plan.render.foundation.text_encoder == "moss_image_qwen35_9b"
    assert plan.render.foundation.vae == plan.render.foundation.decode_vae == "moss_image_flux2"
    assert not plan.render.foundation.static_adapters
    assert "decode_vae" not in JobParameters.effective_json(cfg)
    with pytest.raises(InvalidJobRequest, match="sampler=euler"):
        JobParameters(model=moss.MODEL_NAME, sampler="heun").apply_recipe(
            workflow.WorkflowConfig(), "a poster",
        )
    krea = JobParameters(model="base.safetensors").apply_recipe(cfg, "portrait")
    assert (krea.steps, krea.cfg, krea.scheduler) == (8, 1, "simple")


@pytest.fixture
def dmd_bundle(bundle):
    root = bundle.parent / moss.DMD_NAME
    root.mkdir()
    (root / "lora.safetensors").write_bytes(b"test adapter")
    return root


def test_dmd_catalog_requires_adapter_and_complete_official_base(shared_dmd_bundle, shared_bundle):
    root = str(shared_bundle.parents[1])
    assert set(loaders.available_generation_models(root)) == {
        moss.SHARED_MODEL_NAME, moss.SHARED_DMD_NAME,
    }
    cfg = moss_config(dit_model_name=moss.DMD_NAME, model_root=root, steps=8, cfg=1)
    models = model_config(RuntimeEnvironment.from_config(cfg), resolve_execution_plan(cfg))
    assert models.dit == shared_dmd_bundle
    adapter = models.adapters[0][0]
    assert adapter.parent.name == "_internal"
    adapter.unlink()
    assert loaders.available_generation_models(root) == [moss.SHARED_MODEL_NAME]
    adapter.write_bytes(b"test adapter")
    (shared_bundle.parents[1] / "vae/moss_image_flux2/diffusion_pytorch_model.safetensors").unlink()
    assert loaders.available_generation_models(root) == []


def test_dmd_family_switch_defaults_and_metadata():
    original = moss_config(negative_prompt="blur")
    dmd = JobParameters(model=moss.DMD_NAME).apply_recipe(original, "a poster")
    assert (dmd.steps, dmd.cfg, dmd.negative_prompt) == (8, 1, "")
    plan = resolve_execution_plan(dmd)
    assert plan.render.denoise.program_id == "moss-image-dmd-8"
    assert plan.render.foundation.text_encoder == "moss_image_qwen35_9b"
    assert "decode_vae" not in JobParameters.effective_json(dmd)
    manifest = build_generation_manifest(dmd, "a poster", 1024, 1024, execution_plan=plan)
    assert manifest["models"]["decode_vae"] == "moss_image_flux2"
    protocol = manifest["base"]["moss_image"]
    assert protocol["uncond_skip_layers"] == []
    assert protocol["distillation"]["revision"] == moss.DMD_REVISION
    assert protocol["distillation"]["merged"] is False
    restored = JobParameters(model=moss.MODEL_NAME).apply_recipe(dmd, "a poster")
    assert (restored.steps, restored.cfg) == (50, 3)
    normalized, runtime, _ = normalize_settings({"params": JobParameters.effective_json(dmd)})
    assert runtime.steps == 8 and runtime.cfg == 1
    assert "decode_vae" not in normalized["params"]


@pytest.mark.parametrize("updates", [{"steps": 50}, {"cfg": 3}, {"negative_prompt": "blur"}])
def test_dmd_rejects_non_distilled_program(updates):
    cfg = moss_config(dit_model_name=moss.DMD_NAME, steps=8, cfg=1)
    with pytest.raises(ValueError, match="MOSS DMD"):
        validate_settings(replace(cfg, **updates))


def dmd_weights(model):
    weights = {}
    for name, module in model.named_modules():
        if name.startswith("layers.") and isinstance(module, torch.nn.Linear):
            prefix = f"diffusion_model.{name}."
            weights[prefix + "lora_down.weight"] = torch.zeros(2, module.in_features)
            weights[prefix + "lora_up.weight"] = torch.zeros(module.out_features, 2)
            weights[prefix + "alpha"] = torch.tensor(2.0)
    return weights


def test_dmd_preserves_small_fp32_updates_without_merging():
    model = tiny_dit().to(torch.bfloat16)
    linear = model.layers[0].proj["q"]
    with torch.no_grad():
        linear.weight.fill_(1)
    original = linear.weight.detach().clone()
    weights = dmd_weights(model)
    weights["diffusion_model.layers.0.proj.q.lora_down.weight"][0, 0] = 1
    weights["diffusion_model.layers.0.proj.q.lora_up.weight"][:, 0] = 0.0001
    assert moss.apply_distillation(model, weights) == 12
    inputs = torch.zeros(1, 32, dtype=torch.bfloat16)
    inputs[0, :2] = torch.tensor([1, -1])
    with torch.inference_mode():
        output = linear(inputs)
    torch.testing.assert_close(linear.weight, original)
    assert linear._moss_dmd_adapter.down.dtype == torch.float32
    torch.testing.assert_close(output, torch.full_like(output, 0.0001))
    assert torch.count_nonzero(output) == output.numel()


def test_dmd_rejects_incomplete_or_mismatched_adapters_before_mutation():
    model = tiny_dit()
    weights = dmd_weights(model)
    key = "diffusion_model.layers.0.proj.q.lora_down.weight"
    down = weights.pop(key)
    with pytest.raises(ValueError, match="every transformer block"):
        moss.apply_distillation(model, weights)
    weights[key] = down[:, :-1]
    with pytest.raises(ValueError, match="Invalid MOSS DMD adapter"):
        moss.apply_distillation(model, weights)
    assert not any(hasattr(module, "_moss_dmd_adapter") for module in model.modules())


def test_dmd_euler_uses_eight_evaluations_and_no_negative_branch(dmd_bundle):
    pipe = moss.MossPipeline(Krea2Models(
        dit_model_name=moss.DMD_NAME, model_root=str(dmd_bundle.parents[1]), device="cpu",
    ))
    calls = []

    def dit(latent, timestep, cond, *, skip_layers=()):
        calls.append((float(timestep), skip_layers))
        return torch.full_like(latent, 2)

    pipe._dit = dit
    latent, cond = pipe.empty_latent(32, 32), torch.zeros(1, 3, 16)
    output = pipe.sample(cond, latent, 42, 8, 1, "euler", "moss")
    noise = torch.randn(latent.shape, generator=torch.Generator("cpu").manual_seed(42))
    torch.testing.assert_close(output, noise - 2)
    assert len(calls) == 8 and all(skip == () for _, skip in calls)
    with pytest.raises(ValueError, match="no negative conditioning"):
        pipe.sample(cond, latent, 42, 8, 1, "euler", "moss", negative_cond=cond)


def test_moss_metadata_records_actual_components_and_sampling_protocol():
    cfg = moss_config()
    manifest = build_generation_manifest(cfg, "a poster", 1024, 1024)
    assert manifest["models"]["text_encoder"] == "moss_image_qwen35_9b"
    assert manifest["models"]["decode_vae"] == "moss_image_flux2"
    assert manifest["base"]["moss_image"]["uncond_skip_layers"] == [22]
    assert manifest["base"]["moss_image"]["shift"] == 5


@pytest.mark.parametrize(
    ("profile", "model", "steps", "cfg_value"),
    [("moss-image-sft", moss.SHARED_MODEL_NAME, 50, 3), ("moss-image-sft-dmd", moss.SHARED_DMD_NAME, 8, 1)],
)
def test_moss_cli_profile_round_trip(tmp_path, profile, model, steps, cfg_value):
    from krea2pipe.cli import config_from_args, main, parse_args

    path = str(tmp_path / "moss.toml")
    assert main(["--generate-config", path]) == 0
    assert main(["--config", path, "--apply-profile", profile]) == 0
    cfg = config_from_args(parse_args(["--config", path]))
    assert (cfg.dit_model_name, cfg.steps, cfg.cfg, cfg.scheduler) == (
        model, steps, cfg_value, "moss",
    )
    validate_settings(cfg)


def test_moss_recipes_preserve_steps_and_bundled_vae(tmp_path):
    cfg = moss_config()
    settings = {"params": JobParameters.effective_json(cfg)}
    normalized, runtime, _ = normalize_settings(settings)
    assert normalized["params"]["steps"] == runtime.steps == 50
    assert "decode_vae" not in normalized["params"]
    store = RecipeStore(tmp_path, initial_config=cfg)
    assert store.resolve_default(cfg).dit_model_name == moss.SHARED_MODEL_NAME
    created = store.create({
        "name": "MOSS layout",
        **settings,
        "enhancement": {"preset": "base-only", "revision": 1},
        "output": {"format": "png"},
    })
    modified = store.path.stat().st_mtime_ns
    loaded = RecipeStore(tmp_path, initial_config=cfg)
    assert loaded.resolve_default(cfg).steps == 50
    assert any(recipe.recipe_id == created.recipe_id for recipe in loaded.list())
    assert store.path.stat().st_mtime_ns == modified
    for params, error in (
        ({"steps": 101}, "between 1 and 100"),
        ({"decode_vae": "qwen.safetensors"}, "separate decode VAE"),
        ({"performance_mode": "fast"}, "Fast performance"),
    ):
        with pytest.raises(InvalidRecipeRequest, match=error):
            normalize_settings({"params": {**settings["params"], **params}})


def test_moss_cache_preserves_models_until_memory_pressure(shared_bundle):
    from krea2pipe.residency import MemoryReservation, ResidencyManager

    cfg = moss_config(model_root=str(shared_bundle.parents[1]))
    manager = ResidencyManager(budget_bytes=32)
    backend = MossBackend(residency=manager)
    plan = resolve_execution_plan(cfg)
    runtime = backend.runtime(cfg, plan)
    assert backend.runtime(cfg, plan) is runtime
    runtime._dit = torch.nn.Linear(1, 1, bias=False)
    runtime._text_encoder = torch.nn.Linear(1, 1, bias=False)
    manager.activate("other", MemoryReservation("other", "small", 4, 4, keep_foreign=True))
    assert runtime._dit is not None and runtime._text_encoder is not None
    manager.activate("other", MemoryReservation("other", "medium", 28, 0, keep_foreign=True))
    assert runtime._dit is None and runtime._text_encoder is not None
    manager.activate("other", MemoryReservation("other", "large", 29, 0, keep_foreign=True))
    assert runtime._dit is None and runtime._text_encoder is None
    assert backend.runtime(cfg, plan) is runtime
    assert {key.role for key in manager._residents} == {"dit", "text_encoder", "vae"}


def test_native_cache_identity_covers_every_shard_config_and_managed_adapter(shared_dmd_bundle):
    cfg = moss_config(
        dit_model_name=moss.SHARED_DMD_NAME, steps=8, cfg=1,
        model_root=str(shared_dmd_bundle.parents[1]),
    )
    plan = resolve_execution_plan(cfg)
    environment = RuntimeEnvironment.from_config(cfg)
    bundle = declared_bundle(plan.render.foundation.bundle_id)
    for component in bundle.components:
        for path in component.paths(cfg.model_root):
            before = model_config(environment, plan)
            original = path.read_bytes()
            path.write_bytes(original + b"\n")
            assert model_config(environment, plan) != before, path
            path.write_bytes(original)


def test_moss_workflow_loads_dit_after_text_encoder_without_prefetch(monkeypatch):
    calls = []

    class Pipeline:
        @property
        def dit(self):
            assert calls[:2] == ["a poster", ""]
            calls.append("dit")
            return object()

        def encode(self, prompt):
            calls.append(prompt)
            return torch.zeros(1, 3, 16)

        def sample(self, *_args, **_kwargs):
            self.dit
            return torch.zeros(1, 32, 32, 3)

    monkeypatch.setattr(workflow, "preflight", lambda _cfg: None)
    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(workflow, "_cached_pipeline", lambda *_args: Pipeline())
    monkeypatch.setattr(
        workflow, "_prefetch",
        lambda _load: pytest.fail("MOSS loaders must not run in parallel"),
    )
    result = workflow.run_workflow(moss_config(
        prompt="a poster", width=32, height=32, save=False,
    ))
    assert calls == ["a poster", "", "dit"]
    assert (result.width, result.height) == (32, 32)


def test_moss_token_limit_rejects_instead_of_truncating_layout(bundle):
    class Tokens(dict):
        @property
        def input_ids(self):
            return self["input_ids"]

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert messages[0]["content"] == '{"items":[{"text":"KEEP ME"}]}'
            assert kwargs["enable_thinking"] is True
            return "rendered"

        def __call__(self, formatted, **kwargs):
            assert formatted == "rendered"
            assert "truncation" not in kwargs
            return Tokens(input_ids=torch.ones(1, 4097))

    cfg = moss_config(model_root=str(bundle.parents[1]))
    pipe = MossRuntime(model_config(RuntimeEnvironment.from_config(cfg), resolve_execution_plan(cfg)))
    pipe._tokenizer = Tokenizer()
    pipe._text_encoder = object()
    with pytest.raises(ValueError, match="4096 tokens"):
        pipe.encode('{"items":[{"text":"KEEP ME"}]}')


def tiny_dit():
    return MOSSImageTransformer(
        dim=32, ffn_dim=48, num_heads=2, num_layers=2,
        text_dim=16, freq_dim=8, latent_channels=8,
    ).eval()


def test_native_moss_padding_mask_batch_and_skipping():
    torch.manual_seed(4)
    model = tiny_dit()
    latent, cond = torch.randn(2, 8, 2, 3), torch.randn(2, 5, 16)
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    with torch.inference_mode():
        output = model(latent, torch.tensor(800), cond, mask)
        single = model(latent[:1], torch.tensor(800), cond[:1, :3])
        cond[0, 3:] = 1e8
        padded = model(latent, torch.tensor(800), cond, mask)
        skipped = model(latent, torch.tensor(800), cond, mask, skip_layers=(1,))
    torch.testing.assert_close(output[:1], single)
    torch.testing.assert_close(output, padded)
    assert torch.isfinite(output).all()
    assert not torch.allclose(output, skipped)
    with pytest.raises(ValueError, match="invalid layer"):
        model(latent, torch.tensor(800), cond, skip_layers=(22,))
    with pytest.raises(ValueError, match="valid text token"):
        model(latent, torch.tensor(800), cond, torch.zeros_like(mask))


def test_native_moss_rope_preserves_fp32_and_checkpoint_keys(tmp_path):
    model = tiny_dit().to(dtype=torch.bfloat16)
    assert model.rope.bands.dtype == torch.float32
    assert {"rope.bands", "layers.0.proj.q.weight", "text_embedder.blocks.0.qkv.weight"} <= model.state_dict().keys()
    model.save_pretrained(tmp_path)
    loaded = MOSSImageTransformer.from_pretrained(tmp_path, torch_dtype=torch.bfloat16)
    assert loaded.rope.bands.dtype == torch.float32
    assert model.state_dict().keys() == loaded.state_dict().keys()


def test_moss_schedule_matches_official_v2_grid():
    sigmas = moss_sigmas(50)
    assert sigmas[0] == 1 and sigmas[-1] == 0
    assert len(sigmas) == 51
    assert torch.all(sigmas[:-1] > sigmas[1:])
    # Upstream snaps the shifted grid to the nearest 1/1000 training sigma.
    torch.testing.assert_close(sigmas * 1000, (sigmas * 1000).round(), atol=1e-4, rtol=0)
    assert sigmas[-2] == pytest.approx(0.024, abs=1e-6)


def test_moss_sampler_uses_fp32_noise_cfg_and_negative_block_22(bundle):
    pipe = moss.MossPipeline(Krea2Models(
        dit_model_name=moss.MODEL_NAME, model_root=str(bundle.parents[1]),
        device="cpu", dtype=torch.bfloat16,
    ))
    calls = []

    def dit(latent, timestep, cond, *, skip_layers=()):
        calls.append((latent.dtype, float(timestep), skip_layers, cond.shape[0]))
        return torch.full_like(latent, 1 if skip_layers else 2, dtype=torch.bfloat16)

    pipe._dit = dit
    latent = pipe.empty_latent(32, 48, 2)
    cond = torch.zeros(1, 3, 16)
    output = pipe.sample(cond, latent, 42, 2, 3, "euler", "moss", negative_cond=cond)
    noise = torch.randn(latent.shape, generator=torch.Generator("cpu").manual_seed(42))
    torch.testing.assert_close(output, noise - 4)
    assert output.dtype == torch.float32
    assert [call[2] for call in calls] == [(), (22,), (), (22,)]
    assert all(call[0] == torch.float32 and call[3] == 2 for call in calls)
    assert calls[0][1] == 1000


def test_moss_decode_undoes_flux2_normalization_and_patch_packing(bundle):
    pipe = moss.MossPipeline(Krea2Models(
        dit_model_name=moss.MODEL_NAME, model_root=str(bundle.parents[1]), device="cpu",
    ))
    packed = torch.arange(128 * 2 * 3, dtype=torch.float32).reshape(1, 128, 2, 3)
    decoded = []

    def decode(z, return_dict):
        decoded.append(z)
        return (torch.zeros(1, 3, 32, 48),)

    pipe._vae = SimpleNamespace(
        bn=SimpleNamespace(running_var=torch.ones(128) * 4, running_mean=torch.ones(128)),
        config=SimpleNamespace(batch_norm_eps=0),
        decode=decode,
    )
    output = pipe.vae_decode(packed)
    expected = (packed * 2 + 1).reshape(1, 32, 2, 2, 2, 3).permute(
        0, 1, 4, 2, 5, 3,
    ).reshape(1, 32, 4, 6)
    torch.testing.assert_close(decoded[0], expected)
    assert output.shape == (1, 32, 48, 3)
    assert torch.all(output == 0.5)
