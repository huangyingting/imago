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
        # One image per DiT call, so batch items match their single renders.
        assert latent.shape[0] == conditioning.shape[0] == 1
        calls.append(skip_layers)
        return torch.full_like(latent, 1 if skip_layers else 2)

    class VAE:
        config = SimpleNamespace(batch_norm_eps=1)
        bn = SimpleNamespace(running_var=torch.zeros(128), running_mean=torch.zeros(128))

        latents = []

        def decode(self, latent, *, return_dict):
            self.latents.append(latent)
            return (torch.zeros(latent.shape[0], 3, 32, 32),)

    pipe.install("dit", dit)
    pipe.install("vae", VAE())
    conditioning = torch.zeros(1, 3, 16)
    images = pipe.sample(
        conditioning, None if dmd else conditioning,
        width=32, height=32, steps=cfg.steps, cfg=cfg.cfg, seed=42,
        batch_size=batch_size,
    )
    # Batch 1 is the official noise; item i of a batch draws from seed + i so
    # it reproduces alone, and each item decodes on its own.
    noise = torch.cat([
        torch.randn(
            1, 128, 2, 2,
            generator=torch.Generator("cpu").manual_seed(42 + index), dtype=torch.float32,
        )
        for index in range(batch_size)
    ])
    expected = torch.nn.functional.pixel_shuffle(noise - (2 if dmd else 4), 2)
    vae = pipe.loaded("vae")
    assert [latent.shape[0] for latent in vae.latents] == [1] * batch_size
    torch.testing.assert_close(torch.cat(vae.latents), expected)
    assert calls == ([()] * 8 * batch_size if dmd else [(), (22,)] * batch_size)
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
        def encode_prompt(self, prompt):
            return torch.zeros(1, 3, 16)

        def sample(self, positive, negative, **kwargs):
            return torch.full(
                (kwargs["batch_size"], kwargs["height"], kwargs["width"], 3), 0.5,
            )

    backend = type("Backend", (MossBackend,), {"runtime_class": Runtime})()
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
    from imago.components import ComponentCache
    from imago.residency import HostTier, MemoryAdmissionError, ResidencyManager

    cfg = config()
    plan = resolve_execution_plan(cfg)
    backend = MossBackend(components=ComponentCache(ResidencyManager(), HostTier(budget_bytes=0)))
    pipe = backend.runtime(cfg, plan)
    pipe.install("dit", dit := torch.nn.Linear(1, 1))
    events = []

    def admit(*args, **kwargs):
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
    assert pipe.loaded("dit") is dit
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
            "backend": "custom", "family": "custom", "required_roles": ["dit"],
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


def test_bundle_default_loras_name_declared_lora_assets():
    manifest = {
        "comfyui_model_assets": [{
            "destination": "diffusion_models/base.safetensors", "size_bytes": 1, "sha256": "pinned",
        }],
        "lora_assets": [{
            "destination": "loras/custom/style.safetensors", "size_bytes": 1, "sha256": "pinned",
        }],
        "model_bundles": [{
            "id": "styled", "name": "Styled", "model": "styled", "backend": "custom",
            "family": "custom", "required_roles": ["dit"],
            "components": [{"role": "dit", "asset": "diffusion_models/base.safetensors"}],
            "loras": [{"name": "custom/style.safetensors", "strength": 0.5}],
        }],
    }
    catalog = generate(json.dumps(manifest))
    assert catalog["bundles"][0]["loras"] == [{"name": "custom/style.safetensors", "strength": 0.5}]
    manifest["model_bundles"][0]["loras"][0]["name"] = "custom/missing.safetensors"
    with pytest.raises(ValueError, match="unknown LoRA"):
        generate(json.dumps(manifest))


def test_moss_backend_native_redraw_whole_frame_and_tiled():
    from imago.backends.base import RefineRuntime
    from imago.backends.moss_image import MossBackend
    from imago.tiled_redraw import TiledRedrawParams

    cfg = config(steps=25, sampler_name="er_sde", scheduler="beta", run_tiled_redraw=True)
    plan = resolve_execution_plan(cfg)
    assert any(stage.stage_id == "tiled-redraw" for stage in plan.finish)
    backend = MossBackend()

    pipe = runtime(cfg)
    assert isinstance(pipe, RefineRuntime)
    dit_calls = []

    skipped = []

    def dit(latent, timestep, conditioning, *, skip_layers=()):
        dit_calls.append(tuple(latent.shape))
        skipped.append(skip_layers)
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

    pipe.install("dit", dit)
    pipe.install("vae", FakeVAE())
    img = torch.full((1, 64, 64, 3), 0.5)
    pos = neg = torch.zeros(1, 3, 16)
    params = TiledRedrawParams(
        upscale_by=1.5, seed=7, steps=5, cfg=2.5,
        sampler_name="er_sde", scheduler="beta", denoise=0.2,
    )
    from imago.backends.base import RedrawRequest
    from imago.backends.refine_tiling import redraw

    out = redraw(
        backend.descriptor.refine_tiling,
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
    # The 5 requested steps all run, x 2 for CFG 2.5
    assert len(dit_calls) == 10
    assert all(shape == (1, 128, 6, 6) for shape in dit_calls)
    # The refine runs the render's denoiser without negative-branch skips.
    assert set(skipped) == {()}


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
