"""Backend-scoped pure compilation, guidance and shared finishing contracts."""

from dataclasses import replace

import pytest

from imago import bundles, planning
from imago.backends import registry
from imago.backends.base import BackendDescriptor, CapabilityContract
from imago.backends.render_planning import CompiledRender, GuidancePlan
from imago.sampling import SAMPLERS, SCHEDULERS
from imago.planning import (
    PLAN_SCHEMA,
    capabilities_for,
    resolve_execution_plan,
    validate_execution_plan,
)
from imago.workflow_config import WorkflowConfig
from model_fixtures import TEST_RENDER_COMPILER, compile_text_render


def _cfg(**kwargs):
    values = dict(
        loras=[], run_seedvr2=False, run_blend=False, run_tiled_redraw=False, prompt_adherence_strength=0.0,
    )
    values.update(kwargs)
    return WorkflowConfig(**values)


COMPILE_CALLS = []


def compile_recorded(cfg):
    COMPILE_CALLS.append(cfg)
    compiled = compile_text_render(cfg)
    assert isinstance(compiled, CompiledRender)
    return compiled


def _fake_descriptor(**overrides):
    values = dict(
        backend_id="fake", family="fake", display_name="Fake",
        tasks=frozenset({"text_to_image"}), guidance_modes=("none",),
        latent_channels=4, latent_downsample=8,
        samplers=tuple(SAMPLERS), schedulers=tuple(SCHEDULERS),
        capabilities=(
            CapabilityContract("conditioning.text", 7, "conditioning", "Fake text"),
            CapabilityContract("denoise.standard", 1, "denoise", "Fake denoise"),
            CapabilityContract("guidance.none", 1, "guidance", "No CFG"),
        ),
        render_compiler=TEST_RENDER_COMPILER,
    )
    values.update(overrides)
    return BackendDescriptor(**values)


@pytest.fixture
def fake_backend(monkeypatch):
    registry.registered_backends()
    for name in ("_FACTORIES", "_INSTANCES", "_DESCRIPTORS"):
        monkeypatch.setattr(registry, name, dict(getattr(registry, name)))
    registry.register_backend("fake", lambda: None, descriptor=_fake_descriptor())
    return "fake"


def _retarget(plan, backend_id, capability_ids=None):
    return replace(
        plan,
        render=replace(
            plan.render,
            foundation=replace(plan.render.foundation, backend_id=backend_id),
        ),
        capability_ids=capability_ids or plan.capability_ids,
    )


def test_krea_foundation_preserves_configured_components_without_installed_bundles():
    cfg = _cfg(
        dit_model_name="krea2/custom.safetensors", text_encoder_model_name="custom-text.safetensors",
        vae_name="custom-vae.safetensors", decode_vae_name="custom-decode.safetensors",
    )
    plan = resolve_execution_plan(cfg)
    assert plan.schema == PLAN_SCHEMA
    assert plan.render.foundation.backend_id == "krea2"
    assert plan.render.foundation.model == cfg.dit_model_name
    assert plan.render.foundation.text_encoder == cfg.text_encoder_model_name
    assert plan.render.foundation.vae == cfg.vae_name
    assert plan.render.foundation.decode_vae == cfg.decode_vae_name
    assert plan.as_json()["render"]["foundation"]["backend"] == "krea2"


def test_backend_and_bundle_identity_change_fingerprint(fake_backend):
    plan = resolve_execution_plan(_cfg())
    other = _retarget(plan, fake_backend)
    assert other.fingerprint != plan.fingerprint
    other_bundle = replace(
        plan,
        render=replace(
            plan.render,
            foundation=replace(plan.render.foundation, bundle_id="another-bundle"),
        ),
    )
    assert other_bundle.fingerprint != plan.fingerprint
    contracts = {item["id"]: item["revision"] for item in other.as_json()["capabilities"]}
    assert contracts["conditioning.text"] == 7
    assert plan.as_json()["capabilities"][0]["revision"] == 1


def test_krea_uses_its_declared_bundle_identity_without_overriding_components():
    bundle = bundles.template_bundle("krea2")
    cfg = _cfg(
        dit_model_name=bundle.model,
        text_encoder_model_name="configured-text.safetensors",
        vae_name="configured-vae.safetensors",
    )
    foundation = resolve_execution_plan(cfg).render.foundation
    assert foundation.bundle_id == bundle.bundle_id
    assert foundation.text_encoder == cfg.text_encoder_model_name
    assert foundation.vae == cfg.vae_name
    assert foundation.decode_vae == cfg.vae_name


def test_capability_contracts_are_scoped_to_the_selected_backend(fake_backend):
    plan = resolve_execution_plan(_cfg())
    validate_execution_plan(_retarget(plan, fake_backend))
    fast = resolve_execution_plan(_cfg(workflow="fast"))
    with pytest.raises(ValueError, match="not registered for backend 'fake'"):
        validate_execution_plan(_retarget(fast, fake_backend))
    moss = (
        "conditioning.text", "denoise.moss-image", "guidance.none",
    )
    with pytest.raises(ValueError, match="not registered for backend 'krea2'"):
        validate_execution_plan(_retarget(plan, "krea2", moss))


def test_explicit_backend_uses_its_declared_compiler(fake_backend, monkeypatch):
    COMPILE_CALLS.clear()
    registry.register_backend(
        fake_backend, lambda: None, replace=True,
        descriptor=_fake_descriptor(render_compiler=f"{__name__}:compile_recorded"),
    )
    monkeypatch.setattr(planning, "backend_for_model", lambda _root, _model: fake_backend)
    monkeypatch.setattr(planning, "bundle_id_for_model", lambda _model: "fake-bundle")
    cfg = _cfg(dit_model_name="fake.safetensors")
    plan = resolve_execution_plan(cfg)
    assert COMPILE_CALLS == [cfg]
    assert plan.render.foundation.backend_id == fake_backend
    assert plan.render.foundation.bundle_id == "fake-bundle"
    cfg.workflow = "fast"
    with pytest.raises(ValueError, match="Fake does not offer the 'fast' workflow"):
        resolve_execution_plan(cfg)


def test_capability_contracts_come_only_from_registered_descriptors(fake_backend, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setattr(planning, "backend_for_model", lambda _root, _model: "missing")
        with pytest.raises(registry.UnknownBackend, match="unknown backend 'missing'"):
            resolve_execution_plan(_cfg())
    registry.register_backend(
        fake_backend, lambda: None, replace=True, descriptor=_fake_descriptor(capabilities=()),
    )
    with pytest.raises(ValueError, match="no capability contracts"):
        capabilities_for(fake_backend)
    contract = CapabilityContract("conditioning.text", 1, "conditioning", "Text")
    with pytest.raises(ValueError, match="declares a capability twice"):
        _fake_descriptor(capabilities=(contract, contract))
    with pytest.raises(ValueError, match="built-in backends cannot be unregistered"):
        registry.unregister_backend("krea2")


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({}, {"mode": "none", "scale": 1.0}),
        ({"cfg": 3.5}, {"mode": "cfg", "scale": 3.5}),
        (
            {"negative_guidance_strength": 0.5, "negative_guidance_steps": 99},
            {"mode": "early_negative", "scale": 1.0, "negative_strength": 0.5, "negative_steps": 28},
        ),
        ({"workflow": "fast", "cfg": 3.5}, {"mode": "none", "scale": 1.0}),
        ({"visual_relay_mode": "fast"}, {"mode": "none", "scale": 1.0}),
    ],
)
def test_guidance_is_explicit_without_changing_the_krea_kernel(kwargs, expected):
    plan = resolve_execution_plan(_cfg(steps=28, **kwargs))
    assert plan.render.denoise.guidance.as_json() == expected
    assert planning.guidance_capability_id(expected["mode"]) in plan.capability_ids


def test_guidance_must_be_known_and_declared():
    plan = resolve_execution_plan(_cfg())
    undeclared = replace(
        plan,
        render=replace(
            plan.render,
            denoise=replace(plan.render.denoise, guidance=GuidancePlan("cfg", 2.0)),
        ),
    )
    with pytest.raises(ValueError, match="not declared"):
        validate_execution_plan(undeclared)
    with pytest.raises(ValueError, match="guidance mode is required"):
        GuidancePlan("")


@pytest.mark.parametrize(
    ("model", "backend_id", "steps", "cfg"),
    [
        ("moss_image_sft", "moss_image", 50, 3),
        ("moss_image_sft_dmd", "moss_image_dmd", 8, 1),
    ],
)
def test_moss_models_resolve_shared_components_and_native_protocol(model, backend_id, steps, cfg):
    bundle = bundles.template_bundle(backend_id)
    plan = resolve_execution_plan(_cfg(
        dit_model_name=model, steps=steps, cfg=cfg, sampler_name="euler", scheduler="moss",
        run_model_upscale=True, run_dlss5=True, dlss5_position="before-upscale",
        run_final_cleanup=True, restoration_mode="smart-sharpen", run_tonal_balance=True,
    ))
    foundation = plan.render.foundation
    assert foundation.backend_id == backend_id
    assert foundation.bundle_id == bundle.bundle_id
    assert foundation.model == bundle.model
    assert foundation.text_encoder == bundle.component("text_encoder").name
    assert foundation.vae == bundle.component("vae").name
    assert foundation.decode_vae == foundation.vae
    assert [item.stage_id for item in plan.finish] == [
        "dlss5", "model-upscale", "cleanup", "restoration", "tonal-balance",
    ]
    if backend_id == "moss_image_dmd":
        (adapter,) = foundation.static_adapters
        assert adapter.model == bundle.component("adapter").name
        assert adapter.strength == 1
        assert adapter.lifecycle == "runtime-unmerged"
        assert plan.render.denoise.guidance.mode == "none"
    else:
        assert foundation.static_adapters == ()
        assert plan.render.denoise.guidance.mode == "cfg"


@pytest.mark.parametrize("backend_id", ["moss_image", "moss_image_dmd"])
def test_moss_tables_include_all_main_pixel_finishes_but_no_krea_latent_controls(backend_id):
    table = capabilities_for(backend_id)
    assert all(f"finish.{name}" in table for name in (
        "model-upscale", "seedvr2", "blend", "cleanup", "restoration", "tonal-balance", "dlss5",
    ))
    if backend_id == "moss_image":
        assert "finish.tiled-redraw" in table
    else:
        assert "finish.tiled-redraw" not in table
    assert "conditioning.identity" not in table
    assert "render.visual-relay" not in table


def test_krea_samples_the_plans_program_not_the_requested_sampling():
    """A fixed workflow is a complete program: requested steps, CFG and
    sampler give way to it when Krea 2 samples."""
    from imago.backends.base import RenderInputs, RenderRequest
    from imago.backends.krea2_pipeline import Krea2Pipeline

    cfg = _cfg(workflow="fast", steps=30, cfg=4.0, sampler_name="er_sde", scheduler="beta")
    plan = resolve_execution_plan(cfg)
    calls = []

    class Runtime:
        def empty_latent(self, width, height, batch_size):
            return None

        def sample(self, conditioning, latent, seed, steps, guidance, sampler, scheduler, **_options):
            calls.append((steps, guidance.scale, sampler, scheduler))
            return "samples"

    request = RenderRequest(
        plan=plan, prompt="a harbour", width=64, height=64,
        inputs=RenderInputs.from_config(cfg, plan.render.conditioning.protocol),
    )
    Krea2Pipeline.sample_latent(Runtime(), None, seed=1, request=request)
    denoise = plan.render.denoise
    assert calls == [(denoise.steps, denoise.cfg, denoise.sampler, denoise.scheduler)]
    assert (denoise.steps, denoise.cfg) != (30, 4.0)


def test_manifests_record_the_program_that_sampled():
    from imago import metadata

    cfg = _cfg(workflow="fast", steps=30, cfg=4.0, sampler_name="er_sde", scheduler="beta")
    plan = resolve_execution_plan(cfg)
    manifest = metadata.build_generation_manifest(cfg, "a harbour", 64, 64, execution_plan=plan)
    denoise = plan.render.denoise
    recorded = manifest["base"]
    assert {key: recorded[key] for key in ("steps", "cfg", "sampler", "scheduler")} == {
        "steps": denoise.steps, "cfg": denoise.cfg, "sampler": denoise.sampler, "scheduler": denoise.scheduler,
    }
