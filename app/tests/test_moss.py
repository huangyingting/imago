import json
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from imago import http_api, loaders, workflow
from imago.backends.configuration import RuntimeEnvironment
from imago.backends.moss_image import MossBackend, MossRuntime, apply_adapter, model_config
from imago.bundles import declared_bundle
from imago.jobs import InvalidJobRequest, JobParameters
from imago.metadata import build_generation_manifest
from imago.models.moss_image import MOSSImageTransformer, moss_sigmas
from imago.moss_profiles import is_moody_v2_model, is_pornmaster_v2_model
from imago.planning import resolve_execution_plan
from imago.recipes import InvalidRecipeRequest, RecipeStore, normalize_settings
from imago.validation import validate_models, validate_settings

MODEL_NAME = "moss_image_sft"
DMD_NAME = "moss_image_sft_dmd"
MOODY_V2_NAME = "moss_image/moss-moody-mix__v4.1-fp8.safetensors"
PORNMASTER_V2_NAME = "moss_image/moss-pornmaster__v2-int8_convrot.safetensors"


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
    return install_shared_bundle(shared_bundle.parents[2], "moss-image-sft-dmd")


def moss_config(**updates):
    return replace(
        workflow.WorkflowConfig(
            dit_model_name=MODEL_NAME, loras=[], steps=50, cfg=3,
            sampler_name="euler", scheduler="moss", width=1024, height=1024,
            run_seedvr2=False, run_blend=False, device="cpu", dtype=torch.float32,
        ),
        **updates,
    )


def test_moss_bundle_catalog_and_preflight_do_not_require_krea_weights(shared_bundle):
    root = str(shared_bundle.parents[2])
    cfg = moss_config(model_root=root)
    assert loaders.available_generation_models(root) == [MODEL_NAME]
    assert loaders.require_generation_model(MODEL_NAME, root) == str(shared_bundle)
    validate_settings(cfg)
    validate_models(cfg)
    (shared_bundle.parents[2] / "vae/flux2-vae__f32.safetensors").unlink()
    assert loaders.available_generation_models(root) == []
    with pytest.raises(FileNotFoundError, match="MOSS model bundle is incomplete"):
        validate_models(cfg)


@pytest.mark.parametrize("name", ["MOSS-Image-SFT", "MOSS-Image-SFT-8-steps-dmd"])
def test_old_model_names_are_not_supported_aliases(shared_dmd_bundle, name):
    with pytest.raises(FileNotFoundError):
        loaders.require_generation_model(name, str(shared_dmd_bundle.parents[2]))


@pytest.mark.parametrize("shard", ["../outside.safetensors", "missing.safetensors"])
def test_moss_rejects_undeclared_shards(shared_bundle, shard):
    index = shared_bundle / "diffusion_pytorch_model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {"x": shard}}))
    with pytest.raises(ValueError, match="shard path"):
        loaders.require_generation_model(MODEL_NAME, str(shared_bundle.parents[2]))


@pytest.mark.parametrize(
    ("updates", "feature"),
    [
        ({"dit_model_name": "moss_image_sft_dmd", "steps": 8, "cfg": 1, "loras": [("krea.safetensors", 1)]}, "LoRAs"),
        ({"edit_subject_image": "subject.png"}, "Identity Edit"),
        ({"style_reference_images": ("style.png",)}, "Style Reference"),
        ({"structure_control_image": "depth.png"}, "structure control"),
        ({"visual_relay_mode": "fast"}, "visual relay"),
        ({"performance_mode": "fast"}, "Fast performance"),
        ({"variation_mode": "explore"}, "Explore variation"),
        ({"anatomy_review": True}, "anatomy review"),
        ({"negative_guidance_strength": 0.5}, "negative-conditioning guidance"),
        ({"decode_vae_name": "qwen.safetensors"}, "separate decode VAE"),
        ({"sampler_name": "heun"}, "sampler must be one of"),
        ({"scheduler": "normal"}, "scheduler must be one of"),
        ({"width": 1016}, "multiples of 16"),
    ],
)
def test_moss_plan_rejects_krea_features(updates, feature):
    with pytest.raises(ValueError, match=feature):
        resolve_execution_plan(moss_config(**updates))


def test_moss_plan_and_job_defaults_are_model_specific():
    cfg = JobParameters(model=MODEL_NAME).apply_recipe(
        workflow.WorkflowConfig(), '{"summary":{"caption":"A poster"}}',
    )
    validate_settings(cfg)
    plan = resolve_execution_plan(cfg)
    assert (plan.render.denoise.steps, plan.render.denoise.cfg) == (25, 3)
    assert (plan.render.denoise.sampler, plan.render.denoise.scheduler) == ("er_sde", "beta")
    assert plan.render.denoise.program_id == "moss-image"
    assert plan.render.foundation.model == MODEL_NAME
    assert plan.render.foundation.text_encoder == "qwen3.5-9b__bf16"
    assert plan.render.foundation.vae == plan.render.foundation.decode_vae == "flux2-vae__f32.safetensors"
    assert not plan.render.foundation.static_adapters
    assert "decode_vae" not in JobParameters.effective_json(cfg)
    with pytest.raises(InvalidJobRequest, match="sampler must be one of"):
        JobParameters(model=MODEL_NAME, sampler="heun").apply_recipe(
            workflow.WorkflowConfig(), "a poster",
        )
    krea = JobParameters(model="base.safetensors").apply_recipe(cfg, "portrait")
    assert (krea.steps, krea.cfg, krea.scheduler) == (8, 1, "simple")
    assert krea.negative_prompt == ""
    from imago.moss_profiles import DEFAULT_MOSS_NEGATIVE_PROMPT
    assert cfg.negative_prompt == DEFAULT_MOSS_NEGATIVE_PROMPT


def test_dmd_catalog_requires_adapter_and_complete_official_base(shared_dmd_bundle, shared_bundle):
    root = str(shared_bundle.parents[2])
    assert set(loaders.available_generation_models(root)) == {
        MODEL_NAME, DMD_NAME,
    }
    cfg = moss_config(dit_model_name=DMD_NAME, model_root=root, steps=8, cfg=1)
    models = model_config(RuntimeEnvironment.from_config(cfg), resolve_execution_plan(cfg))
    assert models.dit == shared_dmd_bundle
    assert models.dit == shared_bundle
    assert not (shared_bundle.parent / DMD_NAME).exists()
    assert loaders.require_generation_model(DMD_NAME, root) == str(shared_bundle)
    adapter = models.adapters[0][0]
    assert adapter.parent.parent.name == "_internal"
    assert adapter.parent.name == "moss_image"
    adapter.unlink()
    assert loaders.available_generation_models(root) == [MODEL_NAME]
    adapter.write_bytes(b"test adapter")
    (shared_bundle.parents[2] / "vae/flux2-vae__f32.safetensors").unlink()
    assert loaders.available_generation_models(root) == []


def test_dmd_family_switch_defaults_and_metadata():
    original = moss_config(negative_prompt="blur")
    dmd = JobParameters(model=DMD_NAME).apply_recipe(original, "a poster")
    assert (dmd.steps, dmd.cfg, dmd.negative_prompt) == (8, 1, "")
    plan = resolve_execution_plan(dmd)
    assert plan.render.denoise.program_id == "moss-image-dmd-8"
    assert plan.render.foundation.text_encoder == "qwen3.5-9b__bf16"
    assert "decode_vae" not in JobParameters.effective_json(dmd)
    manifest = build_generation_manifest(dmd, "a poster", 1024, 1024, execution_plan=plan)
    assert manifest["models"]["decode_vae"] == "flux2-vae__f32.safetensors"
    protocol = manifest["base"]["moss_image"]
    assert protocol["uncond_skip_layers"] == []
    assert protocol["distillation"]["revision"] == "f95df83b5e90ae91ea412434b3f9b7f1c8c6314f"
    assert protocol["distillation"]["merged"] is False
    restored = JobParameters(model=MODEL_NAME).apply_recipe(dmd, "a poster")
    assert (restored.steps, restored.cfg) == (25, 3)
    normalized, runtime, _ = normalize_settings({"params": JobParameters.effective_json(dmd)})
    assert runtime.steps == 8 and runtime.cfg == 1
    assert "decode_vae" not in normalized["params"]


@pytest.mark.parametrize("updates", [{"steps": 50}, {"cfg": 3}, {"negative_prompt": "blur"}])
def test_dmd_rejects_non_distilled_program(updates):
    cfg = moss_config(dit_model_name=DMD_NAME, steps=8, cfg=1)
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
    assert apply_adapter(model, weights, complete=True) == 12
    adapted = model.layers[0].proj["q"]
    inputs = torch.zeros(1, 32, dtype=torch.bfloat16)
    inputs[0, :2] = torch.tensor([1, -1])
    with torch.inference_mode():
        output = adapted(inputs)
    torch.testing.assert_close(adapted.weight, original)
    assert adapted.adapters[0].down.dtype == torch.float32
    torch.testing.assert_close(output, torch.full_like(output, 0.0001))
    assert torch.count_nonzero(output) == output.numel()


def test_dmd_rejects_incomplete_or_mismatched_adapters_before_mutation():
    model = tiny_dit()
    weights = dmd_weights(model)
    key = "diffusion_model.layers.0.proj.q.lora_down.weight"
    down = weights.pop(key)
    with pytest.raises(ValueError, match="matching native projection"):
        apply_adapter(model, weights, complete=True)
    weights[key] = down[:, :-1]
    with pytest.raises(ValueError, match="Invalid MOSS adapter"):
        apply_adapter(model, weights, complete=True)
    assert not any(hasattr(module, "_moss_adapters") for module in model.modules())


def test_moss_metadata_records_actual_components_and_sampling_protocol():
    cfg = moss_config(prompt="a poster", prompt_style="period-cinema")
    effective = cfg.resolve_effective_prompt()
    assert effective.startswith("Cinematic period film still: a photorealistic frame shot on ARRI Alexa 65")
    assert effective.endswith("a poster")
    manifest = build_generation_manifest(cfg, effective, 1024, 1024)
    assert manifest["prompt"]["style"] == "period-cinema"
    assert manifest["models"]["text_encoder"] == "qwen3.5-9b__bf16"
    assert manifest["models"]["decode_vae"] == "flux2-vae__f32.safetensors"
    assert manifest["base"]["moss_image"]["uncond_skip_layers"] == []
    assert manifest["base"]["moss_image"]["sampling_profile"] == "universal"
    assert manifest["base"]["moss_image"]["shift"] == 5


@pytest.mark.parametrize(
    ("profile", "model", "steps", "cfg_value"),
    [("moss-image-sft", MODEL_NAME, 50, 3), ("moss-image-sft-dmd", DMD_NAME, 8, 1)],
)
def test_moss_cli_profile_round_trip(tmp_path, profile, model, steps, cfg_value):
    from imago.cli import config_from_args, main, parse_args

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
    assert store.resolve_default(cfg).dit_model_name == MODEL_NAME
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


def test_recipes_report_ambiguous_moss_variants_as_invalid_settings(shared_bundle):
    directory = shared_bundle.parent / "undeclared_variant"
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps({"_class_name": "MOSSImageTransformer"}))
    cfg = moss_config(model_root=str(shared_bundle.parents[2]))
    params = {**JobParameters.effective_json(cfg), "model": f"moss_image/{directory.name}"}
    with pytest.raises(InvalidRecipeRequest, match="variant is unknown"):
        normalize_settings({"params": params}, cfg)


def test_moss_cache_preserves_models_until_memory_pressure(shared_bundle):
    from imago.residency import MemoryReservation, ResidencyManager

    cfg = moss_config(model_root=str(shared_bundle.parents[2]))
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
        dit_model_name=DMD_NAME, steps=8, cfg=1,
        model_root=str(shared_dmd_bundle.parents[2]),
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


def test_moss_token_limit_rejects_instead_of_truncating_layout(shared_bundle):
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

    cfg = moss_config(model_root=str(shared_bundle.parents[2]))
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


def test_moss_and_seedvr2_can_import_concurrently_from_a_cold_process():
    import subprocess
    import sys
    import textwrap

    script = textwrap.dedent("""
        import builtins
        import importlib
        import threading
        from concurrent.futures import ThreadPoolExecutor
        import torch

        original_import = builtins.__import__
        barrier = threading.Barrier(2, timeout=20)
        entered = threading.local()

        def synchronized_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name.startswith("diffusers") and not getattr(entered, "diffusers", False):
                entered.diffusers = True
                barrier.wait()
            return original_import(name, globals, locals, fromlist, level)

        builtins.__import__ = synchronized_import
        with ThreadPoolExecutor(max_workers=2) as executor:
            tasks = [
                executor.submit(importlib.import_module, name)
                for name in (
                    "imago.models.moss_image",
                    "imago.seedvr2.dit.embedding",
                )
            ]
            for task in tasks:
                task.result(timeout=40)
    """)
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def single_file_checkpoint(path, *, fused=True, quantized=False, fp8=None, prefix="model.diffusion_model.", shared=False):
    from imago.int8 import regular_hadamard

    torch.manual_seed(91)
    model = (
        MOSSImageTransformer(
            dim=32, ffn_dim=48, num_heads=2, num_layers=24,
            text_dim=4096, freq_dim=8, latent_channels=128,
        ).eval()
        if shared else tiny_dit()
    )
    state = dict(model.state_dict())
    state.pop("rope.bands")
    for index in range(len(model.layers)):
        base = f"layers.{index}.proj."
        if fused:
            state[base + "qkv.weight"] = torch.cat([
                state.pop(base + name + ".weight") for name in ("q", "k", "v")
            ])
        if quantized:
            for name in ("qkv", "o", "ffn_up_gate", "ffn_down"):
                key = base + name + ".weight"
                weight = state[key]
                hadamard = regular_hadamard(4, device=torch.device("cpu"), dtype=torch.float32)
                rotated = (weight.reshape(weight.shape[0], -1, 4) @ hadamard).reshape_as(weight)
                scale = rotated.abs().amax(1, keepdim=True).clamp_min(1e-8) / 127
                state[key] = (rotated / scale).round().clamp(-127, 127).to(torch.int8)
                state[base + name + ".weight_scale"] = scale
                state[base + name + ".comfy_quant"] = torch.tensor(list(json.dumps({
                    "format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 4,
                }).encode()), dtype=torch.uint8)
    if fp8:
        expected = dict(model.state_dict())
        for key, weight in tuple(state.items()):
            if not key.endswith(".weight") or weight.ndim != 2:
                continue
            if fp8 == "unscaled":
                state[key] = weight.to(torch.float8_e4m3fn)
                dequantized = state[key].float()
            else:
                if fp8 == "scalar":
                    scale = weight.abs().amax() / 448
                elif fp8 == "row":
                    scale = weight.abs().amax(1) / 448
                else:
                    assert fp8 == "block"
                    scale = weight.reshape(-1, 8, weight.shape[1]).abs().amax((1, 2)).reshape(-1, 1) / 448
                scale = scale.clamp_min(1e-8).to(torch.bfloat16)
                expanded = (
                    scale.reshape(-1, 1) if fp8 == "row"
                    else scale.repeat_interleave(8, dim=0) if fp8 == "block"
                    else scale
                )
                state[key] = (weight / expanded).clamp(-448, 448).to(torch.float8_e4m3fn)
                state[key.removesuffix(".weight") + ".weight_scale"] = scale
                dequantized = state[key].float() * expanded.float()
            if key in expected:
                expected[key] = dequantized
            else:
                for name, part in zip(("q", "k", "v"), dequantized.chunk(3)):
                    expected[key.replace(".qkv.", f".{name}.")] = part
        model.load_state_dict(expected)
    path.parent.mkdir(parents=True, exist_ok=True)
    save_file({prefix + key: value.contiguous() for key, value in state.items()}, path)
    return model


def test_moody_v2_profile_is_filename_specific_and_keeps_other_finetunes_official(shared_bundle):
    assert is_moody_v2_model(MOODY_V2_NAME)
    assert is_moody_v2_model(
        r"converted\moss_image/moss-moody-mix__v4.1-int8_convrot.safetensors"
    )
    assert not is_moody_v2_model("custom_checkpoint.safetensors")

    path = shared_bundle.parents[1] / MOODY_V2_NAME
    single_file_checkpoint(path, shared=True)
    cfg = moss_config(
        model_root=str(shared_bundle.parents[2]),
        dit_model_name=MOODY_V2_NAME,
        steps=25,
        sampler_name="er_sde",
        scheduler="beta",
        width=1_440,
        height=1_440,
    )
    plan = resolve_execution_plan(cfg)
    assert plan.render.denoise.program_id == "moss-image"
    assert (
        plan.render.denoise.steps,
        plan.render.denoise.sampler,
        plan.render.denoise.scheduler,
    ) == (25, "er_sde", "beta")
    manifest = build_generation_manifest(
        cfg, cfg.prompt, 1_440, 1_440, execution_plan=plan,
    )
    assert manifest["base"]["moss_image"]["sampling_profile"] == "universal"
    assert manifest["base"]["moss_image"]["uncond_skip_layers"] == []

    options = http_api._composer_options(cfg)
    backend = options["model_backends"][MOODY_V2_NAME]
    assert (
        backend["sampling_profile"],
        backend["default_steps"],
        backend["default_sampler"],
        backend["default_scheduler"],
        backend["fixed_steps"],
        backend["resolution"]["multiple"],
    ) == ("universal", 25, "er_sde", "beta", None, 16)
    square = next(item for item in backend["sizes"] if item["ratio"] == "1:1")
    assert (square["width"], square["height"]) == (1_440, 1_440)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"scheduler": "normal"}, "scheduler must be one of"),
        ({"sampler_name": "heun"}, "sampler must be one of"),
        ({"width": 1_320}, "multiples of 16"),
    ],
)
def test_moody_v2_rejects_settings_from_the_official_moss_profile(
    shared_bundle, updates, message,
):
    path = shared_bundle.parents[1] / MOODY_V2_NAME
    single_file_checkpoint(path, shared=True)
    cfg = moss_config(
        model_root=str(shared_bundle.parents[2]),
        dit_model_name=MOODY_V2_NAME,
        steps=25,
        sampler_name="er_sde",
        scheduler="beta",
        width=1_440,
        height=1_440,
    )
    with pytest.raises(ValueError, match=message):
        resolve_execution_plan(replace(cfg, **updates))


def test_selecting_moody_v2_applies_its_defaults_and_restores_them_after_two_pass(shared_bundle):
    path = shared_bundle.parents[1] / MOODY_V2_NAME
    single_file_checkpoint(path, shared=True)
    base = moss_config(model_root=str(shared_bundle.parents[2]), steps=50, sampler_name="euler", scheduler="moss")
    selected = JobParameters(model=MOODY_V2_NAME).apply_recipe(base, "portrait")
    assert (
        selected.steps,
        selected.cfg,
        selected.sampler_name,
        selected.scheduler,
    ) == (50, 3, "euler", "moss")
    two_pass = JobParameters(moss_workflow="two-pass").apply_recipe(
        selected, "portrait",
    )
    assert (
        two_pass.steps,
        two_pass.sampler_name,
        two_pass.scheduler,
    ) == (25, "er_sde", "simple")
    fast = JobParameters(moss_workflow="fast").apply_recipe(
        selected, "portrait",
    )
    assert (
        fast.steps,
        fast.cfg,
        fast.sampler_name,
        fast.scheduler,
    ) == (12, 3.0, "er_sde", "simple")
    restored = JobParameters(moss_workflow="standard").apply_recipe(
        fast, "portrait",
    )
    assert (
        restored.steps,
        restored.sampler_name,
        restored.scheduler,
    ) == (25, "er_sde", "beta")


def test_moody_v2_single_pass_uses_beta_sigmas_and_full_model_cfg(shared_bundle):
    cfg = moss_config(model_root=str(shared_bundle.parents[2]))
    pipe = MossRuntime(model_config(
        RuntimeEnvironment.from_config(cfg),
        resolve_execution_plan(cfg),
    ))
    calls = []

    def dit(latent, timestep, cond, *, skip_layers=()):
        calls.append((float(timestep), skip_layers))
        return torch.zeros_like(latent)

    pipe._dit = dit
    pipe._vae = SimpleNamespace(
        bn=SimpleNamespace(
            running_var=torch.ones(128),
            running_mean=torch.zeros(128),
        ),
        config=SimpleNamespace(batch_norm_eps=0),
        decode=lambda z, **kwargs: (torch.zeros(1, 3, 32, 32),),
    )
    conditioning = torch.zeros(1, 3, 16)
    pipe.sample(
        conditioning,
        conditioning,
        width=32,
        height=32,
        steps=25,
        cfg=3,
        seed=42,
        scheduler="beta",
        uncond_skip_layers=(),
    )
    assert len(calls) == 50
    assert calls[0] == (1_000.0, ())
    assert calls[1] == (1_000.0, ())
    assert calls[2][0] == pytest.approx(998.1868, abs=1e-3)
    assert calls[3][0] == pytest.approx(998.1868, abs=1e-3)
    assert {skip_layers for _timestep, skip_layers in calls} == {()}


def test_pornmaster_v2_profile_matches_easy_t2i_workflow(shared_bundle):
    assert is_pornmaster_v2_model(PORNMASTER_V2_NAME)
    assert is_pornmaster_v2_model(
        r"moss\moss_image/moss-pornmaster__v2-int8_convrot.safetensors"
    )
    assert not is_pornmaster_v2_model("pornmasterKrea2_v25Turbo_bf16.safetensors")

    path = shared_bundle.parents[1] / PORNMASTER_V2_NAME
    single_file_checkpoint(path, quantized=True, shared=True)
    cfg = moss_config(
        model_root=str(shared_bundle.parents[2]),
        dit_model_name=PORNMASTER_V2_NAME,
        steps=25,
        cfg=2.5,
        sampler_name="er_sde",
        scheduler="simple",
        width=832,
        height=1_248,
    )
    plan = resolve_execution_plan(cfg)
    assert plan.render.denoise.program_id == "moss-image"
    assert (
        plan.render.denoise.steps,
        plan.render.denoise.cfg,
        plan.render.denoise.sampler,
        plan.render.denoise.scheduler,
    ) == (25, 2.5, "er_sde", "simple")
    manifest = build_generation_manifest(
        cfg, cfg.prompt, 832, 1_248, execution_plan=plan,
    )
    protocol = manifest["base"]["moss_image"]
    assert protocol["sampling_profile"] == "universal"
    assert protocol["uncond_skip_layers"] == []

    backend = http_api._composer_options(cfg)["model_backends"][PORNMASTER_V2_NAME]
    assert (
        backend["sampling_profile"],
        backend["default_steps"],
        backend["default_cfg"],
        backend["default_sampler"],
        backend["default_scheduler"],
        backend["fixed_steps"],
        backend["resolution"]["multiple"],
    ) == ("universal", 25, 3.0, "er_sde", "beta", None, 16)
    assert "finish.tiled-redraw" in backend["capabilities"]
    assert "refine" in backend["tasks"]
    portrait = next(item for item in backend["sizes"] if item["ratio"] == "2:3")
    assert (portrait["width"], portrait["height"]) == (1_184, 1_760)


@pytest.mark.parametrize(
    ("updates", "message"),
    [
        ({"scheduler": "normal"}, "scheduler must be one of"),
        ({"sampler_name": "heun"}, "sampler must be one of"),
        ({"width": 824}, "multiples of 16"),
    ],
)
def test_pornmaster_v2_rejects_incompatible_sampling(
    shared_bundle, updates, message,
):
    path = shared_bundle.parents[1] / PORNMASTER_V2_NAME
    single_file_checkpoint(path, quantized=True, shared=True)
    cfg = moss_config(
        model_root=str(shared_bundle.parents[2]),
        dit_model_name=PORNMASTER_V2_NAME,
        steps=25,
        cfg=2.5,
        sampler_name="er_sde",
        scheduler="simple",
        width=832,
        height=1_248,
    )
    with pytest.raises(ValueError, match=message):
        resolve_execution_plan(replace(cfg, **updates))


def test_pornmaster_v2_uses_simple_sigmas_er_sde_and_early_negative_skip(shared_bundle, monkeypatch):
    from imago import sampling

    cfg = moss_config(model_root=str(shared_bundle.parents[2]))
    pipe = MossRuntime(model_config(
        RuntimeEnvironment.from_config(cfg),
        resolve_execution_plan(cfg),
    ))
    calls = []

    def dit(latent, timestep, cond, *, skip_layers=()):
        calls.append((float(timestep.reshape(-1)[0]), skip_layers))
        return torch.zeros_like(latent)

    def sample(velocity, noise, latent, sigmas, sampler, model_sampling, **kwargs):
        assert sampler == "er_sde"
        assert len(sigmas) == 26
        assert float(sigmas[13]) == pytest.approx(0.8219178)
        for sigma in sigmas[:-1]:
            velocity(noise, sigma.reshape(1))
        return latent

    monkeypatch.setattr(sampling, "sample", sample)
    pipe._dit = dit
    pipe._vae = SimpleNamespace(
        bn=SimpleNamespace(
            running_var=torch.ones(128),
            running_mean=torch.zeros(128),
        ),
        config=SimpleNamespace(batch_norm_eps=0),
        decode=lambda z, **kwargs: (torch.zeros(1, 3, 32, 32),),
    )
    conditioning = torch.zeros(1, 3, 16)
    pipe.sample(
        conditioning,
        conditioning,
        width=32,
        height=32,
        steps=25,
        cfg=2.5,
        seed=42,
        sampler="er_sde",
        scheduler="simple",
        uncond_skip_layers=(22,),
        uncond_skip_start_percent=0.0,
        uncond_skip_end_percent=0.5,
    )
    negative_calls = calls[1::2]
    assert len(negative_calls) == 25
    assert [skip for _sigma, skip in negative_calls].count((22,)) == 13
    assert [skip for _sigma, skip in negative_calls].count(()) == 12


@pytest.mark.parametrize("prefix", ["", "diffusion_model.", "model.diffusion_model."])
@pytest.mark.parametrize("fused", [False, True])
def test_single_file_native_and_fused_checkpoints_match_native_forward(tmp_path, prefix, fused):
    from imago.backends.moss_image.checkpoint import load_checkpoint, validate_checkpoint

    path = tmp_path / "finetune.safetensors"
    reference = single_file_checkpoint(path, prefix=prefix, fused=fused)
    validate_checkpoint(path)
    loaded = load_checkpoint(path, device="cpu", dtype=torch.float32)
    latent, conditioning = torch.randn(1, 8, 2, 3), torch.randn(1, 5, 16)
    with torch.inference_mode():
        expected = reference(latent, torch.tensor(800), conditioning)
        actual = loaded(latent, torch.tensor(800), conditioning)
    torch.testing.assert_close(actual, expected)
    assert loaded.rope.bands.dtype == torch.float32


def test_quantized_single_file_qkv_splits_scales_and_converts_on_cpu(tmp_path):
    from imago.backends.moss_image.checkpoint import load_checkpoint, validate_checkpoint

    path = tmp_path / "finetune.safetensors"
    reference = single_file_checkpoint(path, quantized=True)
    validate_checkpoint(path)
    loaded = load_checkpoint(path, device="cpu", dtype=torch.float32)
    for name, weight in reference.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], weight, atol=0.004, rtol=0.02)
    with torch.inference_mode():
        actual = loaded(torch.randn(1, 8, 2, 3), torch.tensor(800), torch.randn(1, 5, 16))
    assert torch.isfinite(actual).all()


def test_quantized_native_path_keeps_int8_weights_and_compute_dtype_activations(tmp_path, monkeypatch):
    from imago.backends.moss_image import checkpoint
    from imago.int8 import dequantize_int8_convrot

    path = tmp_path / "finetune.safetensors"
    single_file_checkpoint(path, quantized=True)
    monkeypatch.setattr(checkpoint, "resolve_int8_backend", lambda *args: "kernel")
    monkeypatch.setattr(
        checkpoint, "dequantize_int8_convrot",
        lambda *args: pytest.fail("kernel path must not expand checkpoint weights"),
    )
    calls = []

    class PackedLinear(torch.nn.Module):
        def __init__(self, linear, spec):
            super().__init__()
            self.register_buffer("qweight", linear.weight.detach())
            self.spec = spec

        def forward(self, inputs):
            calls.append((self.qweight.dtype, inputs.dtype))
            weight = dequantize_int8_convrot(self.qweight, self.spec, inputs.dtype, "cpu")
            return torch.nn.functional.linear(inputs, weight)

    def convert(model, specs, dtype):
        for key, spec in specs.items():
            name = key.removesuffix(".weight")
            parent_name, child = name.rsplit(".", 1)
            parent = model.get_submodule(parent_name)
            setattr(parent, child, PackedLinear(getattr(parent, child), spec))
        return len(specs)

    monkeypatch.setattr(checkpoint, "convert_int8_linears", convert)
    loaded = checkpoint.load_checkpoint(path, device="cpu", dtype=torch.bfloat16)
    with torch.inference_mode():
        actual = loaded(torch.randn(1, 8, 2, 3), torch.tensor(800), torch.randn(1, 5, 16))
    assert torch.isfinite(actual).all()
    assert len(calls) == 12 and set(calls) == {(torch.int8, torch.bfloat16)}


@pytest.mark.parametrize("fused", [True, False])
@pytest.mark.parametrize("scales", ["scalar", "row", "block", "unscaled"])
def test_fp8_single_file_preserves_scales_and_converts_on_cpu(tmp_path, fused, scales):
    from imago.backends.moss_image.checkpoint import load_checkpoint, validate_checkpoint

    path = tmp_path / "fp8.safetensors"
    reference = single_file_checkpoint(path, fp8=scales, fused=fused)
    validate_checkpoint(path)
    loaded = load_checkpoint(path, device="cpu", dtype=torch.float32)
    for name, weight in reference.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[name], weight)
    with torch.inference_mode():
        latent, conditioning = torch.randn(1, 8, 2, 3), torch.randn(1, 5, 16)
        output = loaded(latent, torch.tensor(800), conditioning)
        torch.testing.assert_close(output, reference(latent, torch.tensor(800), conditioning))
    assert torch.isfinite(output).all()


def test_fp8_native_path_preserves_weights_and_uses_compute_dtype_activations(tmp_path, monkeypatch):
    from imago import native_fp8
    from imago.backends.moss_image.checkpoint import load_checkpoint
    from imago.marlin import dequantize_fp8_weight

    path = tmp_path / "fp8.safetensors"
    reference = single_file_checkpoint(path, fp8="row")
    monkeypatch.setattr(loaders, "_resolve_weight_only_fp8_backend", lambda *args: "native")
    calls = []

    class PackedLinear(torch.nn.Module):
        def __init__(self, linear, scale):
            super().__init__()
            self.register_buffer("weight", linear.weight.detach())
            self.register_buffer("bias", linear.bias.detach() if linear.bias is not None else None)
            self.scale = scale

        def forward(self, inputs):
            calls.append((self.weight.dtype, inputs.dtype))
            assert inputs.dtype == torch.bfloat16
            return torch.nn.functional.linear(
                inputs, dequantize_fp8_weight(self.weight, self.scale, inputs.dtype), self.bias,
            )

    def convert(model, dtype, scales):
        converted = 0
        for name, linear in list(model.named_modules()):
            if not isinstance(linear, torch.nn.Linear):
                continue
            parent_name, _, child = name.rpartition(".")
            parent = model.get_submodule(parent_name)
            setattr(parent, child, PackedLinear(linear, scales.get(name + ".weight")))
            converted += 1
        return native_fp8.NativeFP8Conversion(converted, ())

    monkeypatch.setattr(native_fp8, "convert_native_fp8_linears", convert)
    loaded = load_checkpoint(path, device="cpu", dtype=torch.bfloat16)
    assert loaded._uses_native_fp8
    with torch.inference_mode():
        output = loaded(torch.randn(1, 8, 2, 3), torch.tensor(800), torch.randn(1, 5, 16))
    assert torch.isfinite(output).all()
    assert len(calls) == sum(isinstance(module, torch.nn.Linear) for module in reference.modules())
    assert set(calls) == {(torch.float8_e4m3fn, torch.bfloat16)}


@pytest.mark.parametrize("corruption", ["missing", "shape", "empty"])
def test_fp8_preflight_rejects_missing_or_invalid_fused_scales(tmp_path, corruption):
    from safetensors.torch import load_file
    from imago.backends.moss_image.checkpoint import validate_checkpoint

    path = tmp_path / "fp8.safetensors"
    single_file_checkpoint(path, fp8="scalar")
    state = load_file(path)
    key = "model.diffusion_model.layers.0.proj.qkv.weight_scale"
    if corruption == "missing":
        del state[key]
    else:
        state[key] = torch.ones(5) if corruption == "shape" else torch.empty(0, 1)
    save_file({key: value.clone() for key, value in state.items()}, path)
    with pytest.raises(ValueError, match="missing weight scales|QKV FP8 scale shape"):
        validate_checkpoint(path)


@pytest.mark.parametrize("backend", ["native", "marlin"])
def test_fp8_explicit_unsupported_backend_does_not_silently_convert(tmp_path, backend):
    from imago.backends.moss_image.checkpoint import load_checkpoint

    path = tmp_path / "fp8.safetensors"
    single_file_checkpoint(path, fp8="scalar")
    with pytest.raises(RuntimeError, match="not supported"):
        load_checkpoint(path, device="cpu", dtype=torch.bfloat16, fp8_backend=backend)


@pytest.mark.parametrize("quantization", ["compute", "int8", "fp8"])
def test_single_file_finetune_uses_shared_assets_in_catalog_preflight_and_metadata(shared_bundle, quantization):
    from imago.bundles import backend_for_model

    model_id = "moss_image/custom_checkpoint.safetensors"
    path = shared_bundle.parents[1] / model_id
    single_file_checkpoint(
        path, quantized=quantization == "int8",
        fp8="scalar" if quantization == "fp8" else None, shared=True,
    )
    root = str(shared_bundle.parents[2])
    assert backend_for_model(root, model_id) == "moss_image"
    assert model_id in loaders.available_generation_models(root)
    assert loaders.require_generation_model(model_id, root) == str(path)
    cfg = JobParameters(model=model_id).apply_recipe(moss_config(model_root=root), "A geometric poster")
    validate_models(cfg)
    plan = resolve_execution_plan(cfg)
    models = model_config(RuntimeEnvironment.from_config(cfg), plan)
    assert plan.render.foundation.model == model_id
    assert models.dit == path
    assert models.int8_backend == "auto"
    assert models.fp8_backend == "auto"
    converted_cfg = replace(cfg, fp8_backend="convert")
    converted = model_config(RuntimeEnvironment.from_config(converted_cfg), resolve_execution_plan(converted_cfg))
    assert converted.fp8_backend == "convert" and converted != models
    assert models.text_encoder == shared_bundle.parents[2] / "text_encoders/qwen3.5-9b__bf16"
    assert models.adapters == ()
    manifest = build_generation_manifest(cfg, cfg.prompt, 32, 32, execution_plan=plan)
    assert manifest["models"]["diffusion"] == model_id
    assert manifest["model_bundle"]["id"] == f"local:{model_id}"
    assert manifest["model_bundle"]["declared"] is False
    assert manifest["backend"]["family"] == "moss_image"
    assert "distillation" not in manifest["base"]["moss_image"]
    normalized, _, _ = normalize_settings({"params": JobParameters.effective_json(cfg)}, cfg)
    assert normalized["params"]["steps"] == 50
    assert "decode_vae" not in normalized["params"]
    for shard in shared_bundle.glob("*.safetensors"):
        shard.unlink()
    assert loaders.available_generation_models(root) == [model_id]
    validate_models(cfg)
    path.unlink()
    assert model_id not in loaders.available_generation_models(root)


def test_single_file_catalog_rejects_architectures_incompatible_with_shared_components(shared_bundle):
    model_id = "moss_image/incompatible_checkpoint.safetensors"
    path = shared_bundle.parents[1] / model_id
    single_file_checkpoint(path)
    root = str(shared_bundle.parents[2])
    assert model_id not in loaders.available_generation_models(root)
    with pytest.raises(ValueError, match="incompatible with the shared"):
        loaders.require_generation_model(model_id, root)


@pytest.mark.parametrize("corruption", ["missing", "shape", "unmarked", "duplicate"])
def test_single_file_preflight_rejects_bad_weights_without_loading_gpu(tmp_path, corruption):
    from safetensors.torch import load_file
    from imago.backends.moss_image.checkpoint import validate_checkpoint

    path = tmp_path / "finetune.safetensors"
    single_file_checkpoint(path, quantized=True)
    state = load_file(path)
    if corruption == "missing":
        state.pop("model.diffusion_model.final_norm_video.weight")
    elif corruption == "shape":
        state["model.diffusion_model.final_norm_video.weight"] = torch.ones(1)
    elif corruption == "unmarked":
        state.pop("model.diffusion_model.layers.0.proj.qkv.comfy_quant")
    else:
        state["video_embedder.weight"] = state["model.diffusion_model.video_embedder.weight"]
    save_file({key: value.clone() for key, value in state.items()}, path)
    with pytest.raises(ValueError, match="MOSS checkpoint|ConvRot metadata|Duplicate MOSS"):
        validate_checkpoint(path)


def test_single_file_header_only_int8_is_validated_and_loaded(tmp_path):
    from safetensors.torch import load_file
    from imago.backends.moss_image.checkpoint import load_checkpoint, validate_checkpoint

    path = tmp_path / "finetune.safetensors"
    single_file_checkpoint(path, quantized=True)
    state = load_file(path)
    layers = {}
    for key in tuple(state):
        if key.endswith(".comfy_quant"):
            marker = state.pop(key)
            layers[key.removesuffix(".comfy_quant")] = json.loads(
                bytes(marker.tolist()).decode()
            )
    save_file(
        state, path, metadata={"_quantization_metadata": json.dumps({
            "format_version": "1.0", "layers": layers,
        })},
    )

    assert validate_checkpoint(path) == (8, 16, 2)
    model = load_checkpoint(path, device="cpu", dtype=torch.bfloat16,
                            int8_backend="convert")

    assert model.layers[0].proj.q.weight.dtype == torch.bfloat16
    assert model.layers[0].proj.k.weight.dtype == torch.bfloat16
    assert model.layers[0].proj.v.weight.dtype == torch.bfloat16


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


def test_moss_checkpoint_ignores_advisory_attention_config_markers(tmp_path):
    from safetensors.torch import save_file
    from imago.backends.moss_image.checkpoint import validate_checkpoint

    model = tiny_dit().to(dtype=torch.bfloat16)
    state = {f"model.diffusion_model.{k}": v for k, v in model.state_dict().items()}
    marker = torch.tensor(list(b'{"attention": "int8"}'), dtype=torch.uint8)
    state["model.diffusion_model.layers.0.comfy_attention.config"] = marker
    path = tmp_path / "moss-advisory-marker.safetensors"
    save_file(state, str(path))
    assert validate_checkpoint(path) == (8, 16, 2)


def test_moss_bf16_partial_layer_lora_uses_hook_free_adapted_linear():
    from imago.backends.moss_image import _AdaptedLinear, apply_adapter

    torch.manual_seed(7)
    model = tiny_dit().to(dtype=torch.float32).eval()
    model.optimize_for_inference(int8_turbo=False)
    x = torch.randn(1, 8, 2, 2)
    t = torch.tensor([500.0])
    cond = torch.randn(1, 4, 16)
    with torch.inference_mode():
        base = model(x, t, cond)

    # Partial-layer fused-QKV LoRA (targets layer 0 only, skips layer 1)
    dim = model.config.dim
    w1 = {
        "layers.0.proj.qkv.lora_A.weight": torch.randn(2, dim) * 0.2,
        "layers.0.proj.qkv.lora_B.weight": torch.randn(3 * dim, 2) * 0.2,
    }
    w2 = {
        "layers.0.proj.qkv.lora_A.weight": torch.randn(2, dim) * 0.15,
        "layers.0.proj.qkv.lora_B.weight": torch.randn(3 * dim, 2) * 0.15,
    }
    assert apply_adapter(model, w1, strength=1.0) == 1
    assert apply_adapter(model, w2, strength=0.5) == 1
    fused0 = model.layers[0]._qkv_fused
    assert isinstance(fused0, _AdaptedLinear)
    assert len(fused0.adapters) == 2
    assert not fused0._forward_hooks
    assert not fused0.linear._forward_hooks
    assert type(model.layers[1]._qkv_fused) is torch.nn.Linear
    with torch.inference_mode():
        adapted = model(x, t, cond)
    assert float((adapted - base).norm() / base.norm()) > 0.01


def test_moss_overlapping_q_and_qkv_projections_preserve_both_updates():
    from imago.backends.moss_image import apply_adapter

    model = tiny_dit().to(dtype=torch.float32).eval()
    dim = model.config.dim
    with torch.no_grad():
        for name in ("q", "k", "v"):
            model.layers[0].proj[name].weight.zero_()
    weights = {
        "layers.0.proj.q.lora_A.weight": torch.ones(1, dim),
        "layers.0.proj.q.lora_B.weight": torch.full((dim, 1), 2.0),
        "layers.0.proj.qkv.lora_A.weight": torch.ones(1, dim),
        "layers.0.proj.qkv.lora_B.weight": torch.full((3 * dim, 1), 4.0),
    }
    assert apply_adapter(model, weights, strength=1.0) == 4
    inp = torch.zeros(1, dim)
    inp[0, 0] = 1.0
    with torch.inference_mode():
        q_out = model.layers[0].proj["q"](inp)
    # Both q (+2) and qkv's q-slice (+4) must accumulate to 6.0, not overwrite to 2.0 or 4.0.
    torch.testing.assert_close(q_out, torch.full_like(q_out, 6.0))


def test_accel_compile_module_falls_back_to_eager_on_lazy_compiler_failure(monkeypatch):
    from imago import accel

    monkeypatch.setattr(accel.torch.cuda, "is_available", lambda: True)
    monkeypatch.delenv("TORCHDYNAMO_DISABLE", raising=False)

    def failing_backend(gm, example_inputs):
        raise RuntimeError("boom compiler")

    mod = torch.nn.Linear(4, 4, bias=False)
    with torch.no_grad():
        mod.weight.copy_(torch.eye(4))
    compiled = accel.compile_module(mod, backend=failing_backend)
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    out = compiled(x)
    torch.testing.assert_close(out, x)
    # Subsequent calls run eagerly without retrying the failed backend
    assert compiled.__dict__["_compiled"] is None
    torch.testing.assert_close(compiled(x), x)

    # Also verify non-Module callables (e.g. bound cached-step methods) fall back cleanly
    compiled_fn = accel.compile_module(lambda t: t + 1.0, backend=failing_backend)
    torch.testing.assert_close(compiled_fn(x), x + 1.0)
    assert compiled_fn._compiled_fn is None





def test_moss_schedule_matches_official_v2_grid():
    sigmas = moss_sigmas(50)
    assert sigmas[0] == 1 and sigmas[-1] == 0
    assert len(sigmas) == 51
    assert torch.all(sigmas[:-1] > sigmas[1:])
    # Upstream snaps the shifted grid to the nearest 1/1000 training sigma.
    torch.testing.assert_close(sigmas * 1000, (sigmas * 1000).round(), atol=1e-4, rtol=0)
    assert sigmas[-2] == pytest.approx(0.024, abs=1e-6)


def test_moss_sampler_uses_fp32_noise_cfg_and_negative_block_22(shared_bundle):
    cfg = moss_config(model_root=str(shared_bundle.parents[2]), dtype=torch.bfloat16)
    pipe = MossRuntime(model_config(RuntimeEnvironment.from_config(cfg), resolve_execution_plan(cfg)))
    calls = []

    def dit(latent, timestep, cond, *, skip_layers=()):
        calls.append((latent.dtype, float(timestep), skip_layers, cond.shape[0]))
        return torch.full_like(latent, 1 if skip_layers else 2, dtype=torch.bfloat16)

    pipe._dit = dit
    captured = []
    pipe._vae = SimpleNamespace(
        bn=SimpleNamespace(running_var=torch.zeros(128), running_mean=torch.zeros(128)),
        config=SimpleNamespace(batch_norm_eps=1),
        decode=lambda z, **kwargs: (captured.append(z) or torch.zeros(2, 3, 48, 32),),
    )
    cond = torch.zeros(1, 3, 16)
    output = pipe.sample(cond, cond, width=32, height=48, seed=42, steps=2, cfg=3, batch_size=2)
    noise = torch.randn(2, 128, 3, 2, generator=torch.Generator("cpu").manual_seed(42))
    torch.testing.assert_close(captured[0], torch.nn.functional.pixel_shuffle(noise - 4, 2))
    assert output.dtype == torch.float32
    assert [call[2] for call in calls] == [(), (22,), (), (22,)]
    assert all(call[0] == torch.float32 and call[3] == 2 for call in calls)
    assert calls[0][1] == 1000


def test_moss_decode_undoes_flux2_normalization_and_patch_packing(shared_bundle, monkeypatch):
    cfg = moss_config(model_root=str(shared_bundle.parents[2]))
    pipe = MossRuntime(model_config(RuntimeEnvironment.from_config(cfg), resolve_execution_plan(cfg)))
    packed = torch.arange(128 * 2 * 3, dtype=torch.float32).reshape(1, 128, 2, 3)
    monkeypatch.setattr(torch, "randn", lambda *args, **kwargs: packed.clone())
    pipe._dit = lambda latent, *args, **kwargs: torch.zeros_like(latent)
    decoded = []

    def decode(z, return_dict):
        decoded.append(z)
        return (torch.zeros(1, 3, 32, 48),)

    pipe._vae = SimpleNamespace(
        bn=SimpleNamespace(running_var=torch.ones(128) * 4, running_mean=torch.ones(128)),
        config=SimpleNamespace(batch_norm_eps=0),
        decode=decode,
    )
    output = pipe.sample(torch.zeros(1, 3, 16), None, width=48, height=32, seed=42, steps=1, cfg=1)
    expected = (packed * 2 + 1).reshape(1, 32, 2, 2, 2, 3).permute(
        0, 1, 4, 2, 5, 3,
    ).reshape(1, 32, 4, 6)
    torch.testing.assert_close(decoded[0], expected)
    assert output.shape == (1, 32, 48, 3)
    assert torch.all(output == 0.5)


def test_moss_apply_adapter_supports_int8_qweight_modules_and_add_adapter():
    from torch import nn
    from imago.backends.moss_image import apply_adapter

    class FakeInt8Linear(nn.Module):
        def __init__(self, in_f: int, out_f: int):
            super().__init__()
            self.in_features = in_f
            self.out_features = out_f
            self.input_dtype = torch.bfloat16
            self.register_buffer("qweight", torch.zeros(out_f, in_f, dtype=torch.int8))
            self.adapters = nn.ModuleList()
            self.refreshed = 0

        def add_adapter(self, adapter: nn.Module) -> None:
            self.adapters.append(adapter)
            self.refreshed += 1

    class FakeMossBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            for name in ("q", "k", "v", "o", "ffn_up_gate", "ffn_down"):
                setattr(self, name, FakeInt8Linear(dim, dim))

    class FakeMoss(nn.Module):
        def __init__(self, dim: int = 8):
            super().__init__()
            self.layers = nn.ModuleList([FakeMossBlock(dim)])

    model = FakeMoss(dim=8)
    weights = {
        "layers.0.q.lora_A.weight": torch.ones(2, 8),
        "layers.0.q.lora_B.weight": torch.ones(8, 2),
        "lora_unet_layers_0_proj_o.lora_down.weight": torch.ones(2, 8),
        "lora_unet_layers_0_proj_o.lora_up.weight": torch.ones(8, 2),
        "lora_unet_layers_0_proj_o.alpha": torch.tensor(2.0),
    }
    assert apply_adapter(model, weights, strength=0.75) == 2
    assert len(model.layers[0].q.adapters) == 1
    assert model.layers[0].q.refreshed == 1
    assert len(model.layers[0].o.adapters) == 1
    assert model.layers[0].o.refreshed == 1
