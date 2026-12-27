"""Contract tests for the ModelBackend seam (#130)."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from pathlib import Path

from types import SimpleNamespace

import pytest
import torch

from imago import bundles, job_requests, planning, workflow, workflow_config
from imago.backends import registry
from imago.backends.base import BackendDescriptor, CapabilityContract, ModelBackend, RenderSession
from imago.backends.descriptors import BUILTIN_DESCRIPTORS
from imago.backends.krea2 import Krea2Backend
from imago.backends.krea2_contract import DESCRIPTOR as KREA2
from imago.components import Component, ComponentCache
from imago.residency import HostTier, ResidencyManager
from imago.sampling import SAMPLERS, SCHEDULERS
from model_fixtures import TEST_RENDER_COMPILER, resolve_every_model_to

SRC = Path(__file__).resolve().parents[2] / "backend" / "imago"
#: The registry serves exactly the descriptors ``backends/descriptors.py`` lists.
BUILTIN_IDS = tuple(sorted(BUILTIN_DESCRIPTORS))


FAKE_CAPABILITIES = (
    CapabilityContract("conditioning.text", 1, "conditioning", "Fake text"),
    CapabilityContract("denoise.standard", 1, "denoise", "Fake denoise"),
    CapabilityContract("guidance.none", 1, "guidance", "No CFG"),
)


def _descriptor(backend_id="fake", **overrides):
    values = dict(
        backend_id=backend_id,
        family="fake",
        display_name="Fake",
        tasks=frozenset({"text_to_image"}),
        guidance_modes=("none",),
        latent_channels=4,
        latent_downsample=8,
        samplers=tuple(SAMPLERS), schedulers=tuple(SCHEDULERS),
        capabilities=FAKE_CAPABILITIES,
        render_compiler=TEST_RENDER_COMPILER,
    )
    values.update(overrides)
    return BackendDescriptor(**values)


@dataclass
class FakeSession:
    runtime: object
    conditioning: object
    negative_conditioning: object
    rendered_prompt: str
    width: int
    height: int
    seeds: list[int] = field(default_factory=list)

    def sample_latent(self, seed):
        self.seeds.append(seed)
        return torch.full((1, 4, self.height // 8, self.width // 8), 0.25)

    def decode(self, latent):
        return torch.full((1, self.height, self.width, 3), float(latent.flatten()[0]))


#: Runtimes with no model parts of their own.
FAKE_RUNTIME = SimpleNamespace(components={})
FAKE_ISOLATED = SimpleNamespace(components={})


class FakeBackend:
    def __init__(self, backend_id="fake"):
        self.descriptor = _descriptor(backend_id)
        self.requests = []
        self.sessions = []
        self.released = 0

    def runtime(self, cfg, plan=None):
        return FAKE_RUNTIME

    def isolated_runtime(self, cfg, plan):
        return FAKE_ISOLATED

    def prepare_render(self, runtime, request, *, stage, say):
        self.requests.append(request)
        with stage("encode"):
            say("fake encode")
        session = FakeSession(
            runtime=runtime,
            conditioning=("cond", request.prompt),
            negative_conditioning=None,
            rendered_prompt=f"<fake>{request.prompt}",
            width=request.width,
            height=request.height,
        )
        self.sessions.append(session)
        return session

    def release(self):
        self.released += 1


@pytest.fixture
def isolated_registry(monkeypatch):
    monkeypatch.setattr(registry, "_FACTORIES", {})
    monkeypatch.setattr(registry, "_INSTANCES", {})
    monkeypatch.setattr(registry, "_DESCRIPTORS", {})
    monkeypatch.setattr(registry, "_BUILTINS_LOADED", False)
    manager = ResidencyManager()
    monkeypatch.setattr(workflow, "RESIDENCY", manager)
    monkeypatch.setattr(workflow, "COMPONENTS", ComponentCache(manager, HostTier(budget_bytes=0)))
    return registry


def test_builtin_backends_are_lazy_and_built_from_their_descriptors(isolated_registry):
    assert isolated_registry.registered_backends() == BUILTIN_IDS
    assert isolated_registry.instantiated_backends() == ()
    backend = isolated_registry.get_backend("krea2")
    assert isinstance(backend, Krea2Backend)
    assert isinstance(backend, ModelBackend)
    assert backend.descriptor is KREA2
    assert isolated_registry.get_backend("krea2") is backend


def test_unknown_backend_names_the_registered_ids(isolated_registry):
    with pytest.raises(registry.UnknownBackend, match=re.escape("registered: " + ", ".join(BUILTIN_IDS))):
        isolated_registry.get_backend("qwen-image-2.1")


def test_register_replace_and_unregister(isolated_registry):
    isolated_registry.register_backend("fake", FakeBackend)
    first = isolated_registry.get_backend("fake")
    assert isolated_registry.get_backend("fake") is first
    with pytest.raises(ValueError, match="already registered"):
        isolated_registry.register_backend("fake", FakeBackend)
    isolated_registry.register_backend("fake", FakeBackend, replace=True)
    assert isolated_registry.get_backend("fake") is not first
    isolated_registry.unregister_backend("fake")
    assert isolated_registry.registered_backends() == BUILTIN_IDS
    with pytest.raises(ValueError, match="built-in backends cannot be unregistered"):
        isolated_registry.unregister_backend("krea2")


def test_factory_must_return_its_registered_id(isolated_registry):
    isolated_registry.register_backend("other", lambda: FakeBackend("fake"))
    with pytest.raises(ValueError, match="returned 'fake'"):
        isolated_registry.get_backend("other")


def test_resolve_backend_reads_the_plan_foundation(isolated_registry):
    isolated_registry.register_backend("fake", FakeBackend)

    class Foundation:
        backend_id = "fake"

    class Render:
        foundation = Foundation()

    class Plan:
        render = Render()

    assert isinstance(isolated_registry.resolve_backend(Plan()), FakeBackend)


def test_descriptor_rejects_inconsistent_contracts():
    with pytest.raises(ValueError, match="unknown backend tasks"):
        _descriptor(tasks=frozenset({"video"}))
    with pytest.raises(ValueError, match="unknown backend features"):
        _descriptor(features=frozenset({"telepathy"}))
    with pytest.raises(ValueError, match="guidance without contracts"):
        _descriptor(guidance_modes=("none", "magic"))
    with pytest.raises(ValueError, match="refine task and the finish.tiled-redraw"):
        _descriptor(tasks=frozenset({"text_to_image", "refine"}))
    with pytest.raises(ValueError, match="required"):
        _descriptor(backend_id="")


def test_krea2_descriptor_is_json_serialisable():
    data = KREA2.as_json()
    assert data["id"] == "krea2"
    assert "edit" in data["tasks"] and "text_to_image" in data["tasks"]
    assert data["tasks"] == sorted(data["tasks"])


def test_descriptor_discovery_does_not_instantiate_runtimes(isolated_registry):
    descriptors = isolated_registry.registered_descriptors()
    assert tuple(item.backend_id for item in descriptors) == BUILTIN_IDS
    assert isolated_registry.instantiated_backends() == ()
    assert isolated_registry.descriptor_for("moss_image").license.license_id == "apache-2.0"
    assert isolated_registry.descriptor_for("moss_image_dmd").default_steps == 8
    assert isolated_registry.descriptor_for("moss_image").resolution.multiple == 16


@pytest.mark.parametrize(
    ("backend_id", "sampler", "scheduler"),
    [
        ("krea2", "er_sde", "beta"),
        ("moss_image", "er_sde", "beta"),
        ("moss_image_dmd", "euler", "moss"),
    ],
)
def test_sampling_defaults_are_explicit_not_ordered_capability_guesses(backend_id, sampler, scheduler):
    descriptor = registry.descriptor_for(backend_id)
    assert descriptor.default_sampler == sampler
    assert descriptor.default_scheduler == scheduler
    assert sampler in descriptor.samplers
    assert scheduler in descriptor.schedulers
    assert descriptor.as_json()["default_sampler"] == sampler
    assert descriptor.as_json()["default_scheduler"] == scheduler


def test_custom_descriptor_is_lazy_and_must_match_registration(isolated_registry):
    descriptor = _descriptor()
    isolated_registry.register_backend(
        "fake", lambda: pytest.fail("descriptor discovery loaded a runtime"),
        descriptor=descriptor,
    )
    assert isolated_registry.descriptor_for("fake") is descriptor
    with pytest.raises(ValueError, match="does not match"):
        isolated_registry.register_backend("other", FakeBackend, descriptor=descriptor)


@pytest.fixture
def fake_backend(monkeypatch, isolated_registry):
    backend = FakeBackend()
    isolated_registry.register_backend("fake", lambda: backend, descriptor=backend.descriptor)
    resolve_every_model_to(monkeypatch, "fake")
    return backend


def test_workflow_runs_end_to_end_through_a_fake_backend(monkeypatch, fake_backend):
    backend = fake_backend
    saved = {}

    def save_image_batch(*_args, generation_manifest, **_kwargs):
        saved["manifest"] = generation_manifest
        return ["output.png"]

    monkeypatch.setattr(workflow, "preflight", lambda _cfg: None)
    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(
        workflow.image_output, "save_image_batch", save_image_batch,
    )
    progress = []
    cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        prompt="a lighthouse at dusk",
        dit_model_name="fake.safetensors",
        seed=7,
        width=32,
        height=32,
        loras=[],
        save=True,
        run_tiled_redraw=False,
        run_color_match=False,
        run_seedvr2=False,
        run_blend=False,
        device="cpu",
        dtype=torch.float32,
    )

    result = workflow.run_workflow(cfg, progress.append)

    (request,) = backend.requests
    (session,) = backend.sessions
    assert isinstance(session, RenderSession)
    assert request.prompt == "a lighthouse at dusk"
    assert (request.width, request.height) == (32, 32)
    assert request.references == ()
    assert request.plan.render.foundation.backend_id == "fake"
    assert session.runtime is FAKE_RUNTIME
    assert session.seeds == [7]
    assert "fake encode" in progress
    assert result.paths == ["output.png"]
    assert torch.allclose(result.image, torch.full((1, 32, 32, 3), 0.25))
    assert saved["manifest"]["base"]["seed"] == 7
    assert "encode" in result.timings


@pytest.mark.parametrize("position", ["before-upscale", "final"])
def test_fake_backend_keeps_main_pixel_finish_order(monkeypatch, fake_backend, position):
    calls = []

    def operation(name, delta):
        def run(image, *_args, **_kwargs):
            calls.append(name)
            return image + delta
        return run

    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(workflow.dlss5, "enhance", operation("dlss5", 0.01))
    monkeypatch.setattr(workflow, "_cached_upscale_model", lambda *_args: object())
    monkeypatch.setattr(
        workflow.upscale, "upscale_to_resolution",
        lambda _model, image, *_args, **_kwargs: operation("model-upscale", 0.02)(image),
    )
    monkeypatch.setattr(workflow.final_cleanup, "finish", operation("cleanup", 0.03))
    monkeypatch.setattr(workflow.restoration, "apply", operation("restoration", 0.04))
    monkeypatch.setattr(workflow.tonal_balance, "finish", operation("tonal-balance", 0.05))
    cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="fake.safetensors", loras=[], width=32, height=32,
        device="cpu", dtype=torch.float32, save=False,
        run_model_upscale=True, run_seedvr2=False, run_blend=False,
        run_final_cleanup=True, restoration_mode="smart-sharpen",
        run_tonal_balance=True, run_dlss5=True, dlss5_position=position,
    )
    output = workflow._run_workflow(cfg, inputs=(None, None, None))
    expected = ["model-upscale", "cleanup", "restoration", "tonal-balance"]
    expected.insert(0 if position == "before-upscale" else len(expected), "dlss5")
    assert calls == expected
    assert [stage.stage_id for stage in output.plan.finish] == expected
    assert output.result.stages["base"].mean().item() == pytest.approx(0.25)
    assert output.result.image.mean().item() == pytest.approx(0.4)
    assert fake_backend.sessions[0].seeds == [cfg.seed]


def test_runtime_is_admitted_with_its_exact_components_before_anything_loads(monkeypatch, fake_backend):
    """Runtimes load lazily, so the (thin) runtime is created first and its
    exact components are admitted before any of them loads."""
    calls = []
    cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="fake.safetensors", loras=[], device="cpu",
        run_seedvr2=False, run_blend=False,
    )
    plan = planning.resolve_execution_plan(cfg)
    component = Component("fake", "dit", (), ("adapters",), "cpu")
    runtime = SimpleNamespace(components={"dit": component})
    monkeypatch.setattr(
        workflow, "admit_render", lambda *args, **kwargs: calls.append(("admit", args, kwargs)),
    )
    monkeypatch.setattr(fake_backend, "runtime", lambda *_args: calls.append(("runtime",)) or runtime)
    assert workflow._cached_pipeline(cfg, plan) is runtime
    assert [call[0] for call in calls] == ["runtime", "admit"]
    _name, args, kwargs = calls[1]
    assert args[1] is fake_backend and args[-1] is plan
    assert kwargs["components"] == (component,)


def test_oom_evicts_all_backends_and_finishing_caches(monkeypatch, fake_backend):
    monkeypatch.setattr(workflow, "preflight", lambda _cfg: None)
    monkeypatch.setattr(
        workflow, "_run_workflow",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(torch.cuda.OutOfMemoryError("OOM")),
    )
    registry.get_backend("fake")
    upscaler = workflow._upscaler_component("4x.pth", "cpu", "/models")
    restorer = workflow._restorer_component("r.pth", "cpu", "/models")
    workflow.COMPONENTS.put(upscaler, torch.nn.Linear(1, 1))
    workflow.COMPONENTS.put(restorer, torch.nn.Linear(1, 1))
    released = []
    monkeypatch.setattr(workflow.dlss5, "release_model", lambda: released.append("dlss5"))
    with pytest.raises(torch.cuda.OutOfMemoryError):
        workflow.run_workflow(workflow_config.WorkflowConfig(loras=[], device="cpu"))
    assert fake_backend.released == 1
    assert workflow.COMPONENTS.resident(upscaler) is None
    assert workflow.COMPONENTS.resident(restorer) is None
    assert released == ["dlss5"]


# Shared code reaches every model family through the backend seam, never
# through a family's own modules or its model classes: adding a family only
# adds its modules and a descriptor.
_SHARED = sorted(
    str(path.relative_to(SRC)) for path in SRC.rglob("*.py")
    if path.relative_to(SRC).parts[0] not in {"backends", "models", "web"}
)


def _imported_modules(path: Path):
    """Modules ``path`` imports, as dotted names under ``imago``."""
    package = list(path.relative_to(SRC).parent.parts)
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level:
                parent = package[: len(package) - (node.level - 1)]
                base = ".".join([*parent, *([node.module] if node.module else [])])
            elif (node.module or "").startswith("imago."):
                base = node.module.removeprefix("imago.")
            else:
                continue
            yield base
            for alias in node.names:
                yield f"{base}.{alias.name}" if base else alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.startswith("imago."):
                    yield alias.name.removeprefix("imago.")


def _family_module(name: str) -> bool:
    """Whether ``name`` is a model class module or a backend's own module."""
    parts = name.split(".")
    if parts[0] == "models" and len(parts) > 1:
        return True
    if parts[0] != "backends" or len(parts) < 2:
        return False
    owners = {
        identity for descriptor in registry.registered_descriptors()
        for identity in (descriptor.backend_id, descriptor.family)
    }
    return any(parts[1] == owner or parts[1].startswith(f"{owner}_") for owner in owners)


def test_every_shared_module_is_checked():
    assert {"workflow.py", "jobs.py", "planning.py", "http_api.py"} <= set(_SHARED)
    assert not [name for name in _SHARED if name.startswith(("backends/", "models/"))]


@pytest.mark.parametrize("name", _SHARED)
def test_shared_code_does_not_import_model_family_internals(name):
    leaked = sorted(module for module in _imported_modules(SRC / name) if _family_module(module))
    assert not leaked, f"{name} imports model family internals: {leaked}"
    source = (SRC / name).read_text()
    runtimes = [
        descriptor.runtime.rpartition(":")[2] for descriptor in registry.registered_descriptors()
    ]
    assert not [runtime for runtime in runtimes if runtime and runtime in source]


# Shared adapter and weight code takes a family's key mapper and targets as
# arguments, so it names no family at all, not even in comments.
_FAMILY_NEUTRAL = (
    "lora.py",
    "asset_checks.py",
    "quantization/__init__.py",
    "quantization/int8.py",
    "loaders.py",
)


def _family_terms() -> set[str]:
    terms = set()
    for descriptor in registry.registered_descriptors():
        for value in (descriptor.backend_id, descriptor.family, descriptor.family_label):
            words = re.findall(r"[a-z0-9]+", value.lower())
            terms.add("".join(words))
            terms.update(word for word in words if len(word) >= 4 and word not in {"image", "turbo"})
    return terms


@pytest.mark.parametrize("name", _FAMILY_NEUTRAL)
def test_shared_adapter_and_weight_code_names_no_model_family(name):
    compact = re.sub(r"[^a-z0-9]", "", (SRC / name).read_text().lower())
    leaked = sorted(term for term in _family_terms() if term in compact)
    assert not leaked, f"{name} names model families: {leaked}"


def test_shared_adapter_parser_holds_no_module_names():
    """Adapter key mapping is the family's: the shared parser spells no
    module path (``transformer.img_in``, ``diffusion_model.``, ...)."""
    tree = ast.parse((SRC / "lora.py").read_text())
    paths = sorted(
        node.value for node in ast.walk(tree)
        if isinstance(node, ast.Constant) and isinstance(node.value, str)
        and re.fullmatch(r"[A-Za-z_]\w*\.[\w.]*", node.value)
    )
    assert not paths, f"lora.py names module paths: {paths}"


def test_z_image_bundle_and_plan_resolution():
    bundle = bundles.declared_bundle("z-image-turbo")
    assert bundle is not None
    assert bundle.backend == "z_image"
    assert bundle.model == "z_image/z-image-turbo__bf16.safetensors"
    assert {c.role for c in bundle.components} == {"dit", "text_encoder", "tokenizer", "vae"}

    cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="z_image/z-image-turbo__bf16.safetensors",
        loras=(),
        width=1024,
        height=1024,
        steps=9,
        cfg=1.0,
        sampler_name="euler",
        scheduler="simple",
    )
    plan = planning.resolve_execution_plan(cfg)
    assert plan.render.foundation.backend_id == "z_image"
    assert plan.render.foundation.bundle_id == "z-image-turbo"
    assert plan.render.denoise.program_id == "z-image-turbo"
    assert plan.render.denoise.steps == 9
    assert plan.render.denoise.guidance.mode == "none"

    cfg_plan = planning.resolve_execution_plan(
        workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
            dit_model_name="z_image/z-image-turbo__bf16.safetensors",
            loras=(),
            width=1024,
            height=1024,
            steps=12,
            cfg=1.35,
            sampler_name="er_sde",
            scheduler="beta",
        )
    )
    assert cfg_plan.render.denoise.sampler == "er_sde"
    assert cfg_plan.render.denoise.scheduler == "beta"
    assert cfg_plan.render.denoise.guidance.mode == "cfg"
    assert cfg_plan.render.denoise.guidance.cutoff == 0.5

    with pytest.raises(ValueError, match="sampler"):
        planning.resolve_execution_plan(
            workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
                dit_model_name="z_image/z-image-turbo__bf16.safetensors",
                loras=(),
                width=1024,
                height=1024,
                steps=12,
                cfg=1.0,
                sampler_name="dpmpp_2m",
                scheduler="beta",
            )
        )


def test_cross_model_tiled_redraw_planning_and_job_roundtrip():
    # Krea2 base -> Z-Image Turbo 2nd-stage refine
    cfg = workflow_config.WorkflowConfig(
        dit_model_name="krea2/krea2-moody-mix__v7.0-bf16.safetensors",
        run_tiled_redraw=True,
        tiled_redraw_model_name="z_image/z-image-turbo__bf16.safetensors",
        tiled_redraw_steps=9,
        tiled_redraw_denoise=0.35,
    )
    plan = planning.resolve_execution_plan(cfg)
    redraw = next(s for s in plan.finish if s.stage_id == "tiled-redraw")
    assert redraw.model == "z_image/z-image-turbo__bf16.safetensors"
    assert redraw.backend_id == "z_image"

    # MOSS base -> Z-Image Turbo 2nd-stage refine is allowed when explicit refiner is set
    moss_cfg = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="moss_image_sft",
        loras=(),
        width=1024,
        height=1024,
        steps=50,
        cfg=3.0,
        sampler_name="euler",
        scheduler="moss",
        run_tiled_redraw=True,
        tiled_redraw_model_name="z_image/z-image-turbo__bf16.safetensors",
        tiled_redraw_steps=9,
        tiled_redraw_denoise=0.35,
    )
    moss_plan = planning.resolve_execution_plan(moss_cfg)
    moss_redraw = next(s for s in moss_plan.finish if s.stage_id == "tiled-redraw")
    assert moss_redraw.backend_id == "z_image"

    # MOSS SFT now supports native self-refine; MOSS DMD still rejects tiled redraw
    native_moss_plan = planning.resolve_execution_plan(
        workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
            dit_model_name="moss_image_sft",
            loras=(),
            width=1024,
            height=1024,
            steps=25,
            cfg=3.0,
            sampler_name="er_sde",
            scheduler="beta",
            run_tiled_redraw=True,
            tiled_redraw_model_name=None,
        )
    )
    assert any(s.stage_id == "tiled-redraw" for s in native_moss_plan.finish)
    with pytest.raises(ValueError, match="finish.tiled-redraw.*moss_image_dmd"):
        planning.resolve_execution_plan(
            workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
                dit_model_name="moss_image_sft_dmd",
                loras=(),
                width=1024,
                height=1024,
                steps=8,
                cfg=1.0,
                sampler_name="euler",
                scheduler="moss",
                run_tiled_redraw=True,
                tiled_redraw_model_name=None,
            )
        )

    # JobEnhancement JSON roundtrip preserves tiled_redraw.model
    enh = job_requests.JobEnhancement.from_json(
        {
            "preset": "custom",
            "tiled_redraw": {
                "enabled": True,
                "model": "z_image/z-image-turbo__bf16.safetensors",
                "steps": 9,
                "denoise": 0.35,
            },
        },
        workflow_config.WorkflowConfig(),
    )
    assert enh.tiled_redraw.model == "z_image/z-image-turbo__bf16.safetensors"
    assert enh.as_json()["tiled_redraw"]["model"] == "z_image/z-image-turbo__bf16.safetensors"
    applied = enh.apply(workflow_config.WorkflowConfig(), validate_resources=False)
    assert applied.tiled_redraw_model_name == "z_image/z-image-turbo__bf16.safetensors"

    # Model-agnostic refine_defaults are declared per backend descriptor
    krea_rd = registry.descriptor_for("krea2").as_json()["refine_defaults"]
    zimg_rd = registry.descriptor_for("z_image").as_json()["refine_defaults"]
    moss_rd = registry.descriptor_for("moss_image").as_json()["refine_defaults"]
    assert krea_rd == {
        "steps": 2,
        "denoise": 0.1,
        "sampler": "euler",
        "scheduler": "simple",
        "upscale_by": 2.0,
        "large_canvas_upscale_by": 2.0,
        "large_canvas_threshold": 1536,
        "color_match": True,
        "cfg": 1.0,
    }
    assert zimg_rd == {
        "steps": 3,
        "denoise": 0.35,
        "sampler": "euler",
        "scheduler": "simple",
        "upscale_by": 1.5,
        "large_canvas_upscale_by": 1.0,
        "large_canvas_threshold": 1536,
        "color_match": True,
        "cfg": 1.0,
    }
    assert moss_rd == {
        "steps": 5,
        "denoise": 0.2,
        "sampler": "er_sde",
        "scheduler": "beta",
        "upscale_by": 1.5,
        "large_canvas_upscale_by": 1.5,
        "large_canvas_threshold": 1536,
        "color_match": False,
        "cfg": 2.5,
    }


def test_z_image_recipe_update_strips_inherited_decode_vae(tmp_path):
    from imago import recipes

    for rel in (
        "diffusion_models/z_image/z-image-turbo__bf16.safetensors",
        "text_encoders/qwen3-4b__bf16.safetensors",
        "text_encoders/qwen3-4b.tokenizer.json",
        "vae/flux1-ae__f32.safetensors",
        "upscale_models/4x-UltraSharpV2_Lite.pth",
    ):
        asset = tmp_path / "models" / rel
        asset.parent.mkdir(parents=True, exist_ok=True)
        asset.write_bytes(b"stub")

    base = workflow_config.WorkflowConfig(
        model_root=str(tmp_path / "models"),
        decode_vae_name="wan2.1-vae__f16.pth",
        run_seedvr2=False,
        run_blend=False,
        run_tiled_redraw=False,
    )
    store = recipes.RecipeStore(tmp_path / "state", initial_config=base)
    created = store.create({
        "name": "Z-Image Portrait",
        "description": "",
        "params": {
            "seed": "random",
            "width": 1024,
            "height": 1024,
            "steps": 9,
            "model": "z_image/z-image-turbo__bf16.safetensors",
            "negative_prompt": "",
            "negative_guidance_strength": 0.0,
            "negative_guidance_steps": 5,
            "cfg": 1.0,
            "sampler": "euler",
            "scheduler": "simple",
            "loras": [],
        },
        "output": {"subdir": "", "format": "jpg"},
        "enhancement": {
            "preset": "base-only",
            "tiled_redraw": {"enabled": False},
            "color_match": {"enabled": False},
            "seedvr2": {"enabled": False},
            "blend": {"enabled": False},
            "model_upscale": {"enabled": False},
            "dlss5": {"enabled": False},
        },
    })
    assert "decode_vae" not in created.settings["params"]
    updated = store.update(
        created.recipe_id,
        {
            "name": created.name,
            "description": created.description,
            "params": {**created.settings["params"], "steps": 4},
            "output": created.settings["output"],
            "enhancement": created.settings["enhancement"],
        },
    )
    assert updated.settings["params"]["steps"] == 4
    assert "decode_vae" not in updated.settings["params"]
    cfg_updated = store.update(
        created.recipe_id,
        {
            "name": created.name,
            "description": created.description,
            "params": {
                **created.settings["params"],
                "steps": 12,
                "cfg": 1.35,
                "sampler": "er_sde",
                "scheduler": "beta",
            },
            "output": created.settings["output"],
            "enhancement": created.settings["enhancement"],
        },
    )
    assert cfg_updated.settings["params"]["cfg"] == 1.35
    assert cfg_updated.settings["params"]["sampler"] == "er_sde"
    assert cfg_updated.settings["params"]["scheduler"] == "beta"
    with pytest.raises(recipes.InvalidRecipeRequest, match="sampler"):
        store.update(
            created.recipe_id,
            {
                "name": created.name,
                "description": created.description,
                "params": {**created.settings["params"], "sampler": "dpmpp_2m"},
                "output": created.settings["output"],
                "enhancement": created.settings["enhancement"],
            },
        )

    # Switching backends when default base config has tiled_redraw + color_match enabled

    tiled_base = workflow_config.WorkflowConfig(
        model_root=str(tmp_path / "models"),
        run_tiled_redraw=True,
        run_color_match=True,
        run_seedvr2=False,
        run_blend=False,
        tiled_redraw_loras=(("krea2/styles/grain.safetensors", 0.5),),
    )
    switched = job_requests.JobParameters.from_json({
        "model": "z_image/z-image-turbo__bf16.safetensors",
        "width": 1024,
        "height": 1024,
    }).apply_recipe(tiled_base, "portrait")
    assert switched.run_tiled_redraw is False
    assert switched.run_color_match is False
    assert switched.decode_vae_name is None
    assert switched.tiled_redraw_loras == ()

    # Saving a recipe with tiled_redraw.seed == "random" preserves "random" and validates against recipe model
    moss_base = workflow_config.WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="moss_image_sft",
        model_root=str(tmp_path / "models"),
        loras=[],
        width=1024,
        height=1024,
        steps=50,
        cfg=3.0,
        sampler_name="euler",
        scheduler="moss",
        run_seedvr2=False,
        run_blend=False,
    )
    saved_settings, _, _ = recipes.normalize_settings(
        {
            "params": {
                "seed": "random",
                "width": 1024,
                "height": 1024,
                "steps": 8,
                "model": "krea2/krea2-moody-mix__v7.0-bf16.safetensors",
                "negative_prompt": "",
                "negative_guidance_strength": 0.0,
                "negative_guidance_steps": 5,
                "cfg": 1.0,
                "sampler": "er_sde",
                "scheduler": "simple",
                "loras": [],
            },
            "output": {"subdir": "", "format": "jpg"},
            "enhancement": {
                "preset": "custom",
                "tiled_redraw": {
                    "enabled": True,
                    "model": "z_image/z-image-turbo__bf16.safetensors",
                    "upscale_by": 1.0,
                    "steps": 9,
                    "denoise": 0.35,
                    "seed": "random",
                },
                "color_match": {"enabled": True},
                "seedvr2": {"enabled": False},
                "blend": {"enabled": False},
            },
        },
        moss_base,
    )
    assert saved_settings["enhancement"]["tiled_redraw"]["seed"] == "random"
    assert saved_settings["enhancement"]["tiled_redraw"]["model"] == "z_image/z-image-turbo__bf16.safetensors"



@pytest.mark.parametrize(
    ("model", "changes", "message"),
    [
        ("krea2/krea2-moody-mix__v7.0-bf16.safetensors", {"negative_guidance_strength": 1.5}, "between 0 and 1"),
        ("krea2/krea2-moody-mix__v7.0-bf16.safetensors", {"negative_guidance_strength": 0.5, "cfg": 2.0}, "requires cfg=1"),
        ("krea2/krea2-moody-mix__v7.0-bf16.safetensors", {"negative_guidance_strength": 0.5}, "requires a negative prompt"),
        ("z_image/z-image-turbo__bf16.safetensors", {"negative_guidance_strength": 0.5, "negative_prompt": "blur",
                                                    "steps": 8, "sampler": "euler"},
         "does not support negative-conditioning guidance"),
        # Weighted negatives only where the descriptor declares it reads them.
        ("qwen_image/qwen-image-2.1__bf16.safetensors",
         {"negative_prompt": "blur, (extra limbs:1.5)", "cfg": 4.0, "sampler": "euler"},
         r"Qwen Image 2.1 does not read weighted negative concepts such as \(concept:1.5\)"),
        ("krea2/krea2-moody-mix__v7.0-bf16.safetensors", {"negative_prompt": "(extra limbs:-1.5)", "cfg": 2.0},
         "positive weights"),
        # A fixed workflow declares the features its program was not tuned with.
        ("krea2/krea2-moody-mix__v7.0-bf16.safetensors",
         {"workflow": "fast", "negative_prompt": "blur", "negative_guidance_strength": 0.5, "steps": 4, "sampler": "euler"},
         "The Fast · 4-step distilled workflow does not support negative-conditioning guidance"),
    ],
)
def test_recipes_check_negative_guidance_through_shared_validation(model, changes, message):
    from imago import recipes

    params = {
        "seed": 1, "width": 1024, "height": 1024, "steps": 8, "model": model,
        "negative_prompt": "", "negative_guidance_strength": 0.0, "negative_guidance_steps": 5,
        "cfg": 1.0, "sampler": "er_sde", "scheduler": "simple", "loras": [],
    }
    with pytest.raises(recipes.InvalidRecipeRequest, match=message):
        recipes.normalize_settings({"params": {**params, **changes}}, workflow_config.WorkflowConfig(loras=[]))


def test_recipes_do_not_store_a_batch_size():
    """How many images to render is per job; a recipe describes one image."""
    from imago import recipes

    with pytest.raises(recipes.InvalidRecipeRequest, match="batch_size belongs to a job"):
        recipes.normalize_settings({"params": {"batch_size": 4}})
