"""Uniform interface contract tests enforced across every registered model backend."""

from __future__ import annotations

import inspect
import math
from dataclasses import replace
from pathlib import Path
import pytest

from imago import planning
from imago.backends.base import (
    ModelBackend,
    ModelRuntime,
    RefineRuntime,
    RedrawRequest,
)
from imago.backends.ideogram46 import Ideogram46Runtime
from imago.backends.krea2.pipeline import Krea2Pipeline
from imago.backends.moss_image import MossRuntime
from imago.backends.qwen_image import QwenImageRuntime
from imago.backends.registry import get_backend, registered_backends
from imago.backends.render_planning import GuidancePlan, guidance_plan
from imago.backends.z_image import ZImageModels, ZImageRuntime
from imago.components import ComponentRuntime
from imago.limits import MAX_SAMPLING_STEPS
from imago.sampling import SAMPLERS, SCHEDULERS
from imago.models.text_encoder import Qwen3VLTextEncoder
from model_fixtures import TEST_RENDER_COMPILER, krea2_models


@pytest.mark.parametrize("backend_id", registered_backends())
def test_registered_backend_satisfies_uniform_protocols(backend_id: str):
    backend = get_backend(backend_id)

    assert isinstance(backend, ModelBackend)
    assert backend.descriptor.backend_id == backend_id

    # The descriptor is the single contract: its capabilities plan, its
    # compiler compiles, and its runtime factory built this backend.
    caps = backend.descriptor.capabilities
    assert caps
    planned_caps = planning.capabilities_for(backend_id)
    for contract in caps:
        assert planned_caps[contract.capability_id] is contract
    assert callable(backend.descriptor.compiler())


@pytest.mark.parametrize("backend_id", registered_backends())
def test_composer_step_range_fits_job_validation(backend_id: str):
    composer = get_backend(backend_id).descriptor.composer
    assert 1 <= composer.steps_min <= composer.steps_max <= MAX_SAMPLING_STEPS


@pytest.mark.parametrize("backend_id", registered_backends())
def test_translations_cover_only_text_the_descriptor_publishes(backend_id: str):
    descriptor = get_backend(backend_id).descriptor
    published: set[str] = set()

    def collect(value) -> None:
        if isinstance(value, str):
            # Clients label workflow IDs by capitalizing them.
            published.update((value, value.capitalize()))
        elif isinstance(value, dict):
            for item in value.values():
                collect(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                collect(item)

    payload = descriptor.as_json()
    payload.pop("translations")
    collect(payload)
    collect([(mode.label, mode.description) for mode in descriptor.visual_relay_modes.values()])
    for locale, text in descriptor.translations.items():
        stale = sorted(set(text) - published)
        assert not stale, f"{backend_id} {locale} translates text it does not publish: {stale}"
        assert all(value.strip() for value in text.values())


@pytest.mark.parametrize("backend_id", registered_backends())
def test_backend_validate_lora_rejects_unsupported_families(backend_id: str, tmp_path):
    from imago.backends.registry import validate_lora

    descriptor = get_backend(backend_id).descriptor
    # One declaration of LoRA support: the feature and its formats agree.
    assert descriptor.implements("loras") == bool(descriptor.lora_formats)
    if descriptor.implements("loras"):
        with pytest.raises(FileNotFoundError):
            validate_lora(backend_id, "nonexistent.safetensors", str(tmp_path))
    else:
        with pytest.raises(ValueError, match="does not support LoRAs"):
            validate_lora(backend_id, "any.safetensors", str(tmp_path))


def test_accepted_loras_are_rechecked_only_when_their_file_changes(monkeypatch, tmp_path):
    import os

    from imago.backends import registry

    backend_id = next(
        backend_id for backend_id in registered_backends()
        if get_backend(backend_id).descriptor.implements("loras")
    )
    backend = get_backend(backend_id)
    lora = tmp_path / "loras" / "style.safetensors"
    lora.parent.mkdir()
    lora.write_bytes(b"one")
    checks = []
    monkeypatch.setattr(
        type(backend), "validate_lora",
        lambda self, name, model_root, *, model_path=None: checks.append(name) or lora,
    )
    for _ in range(2):
        assert registry.validate_lora(backend_id, "style.safetensors", str(tmp_path)) == lora
    assert len(checks) == 1
    stat = lora.stat()
    os.utime(lora, ns=(stat.st_atime_ns, stat.st_mtime_ns + 1_000_000))
    registry.validate_lora(backend_id, "style.safetensors", str(tmp_path))
    assert len(checks) == 2


@pytest.mark.parametrize("backend_id", registered_backends())
def test_optional_backend_hooks_follow_the_descriptor(backend_id: str):
    """A backend implements an optional hook when its descriptor declares
    what the hook serves (variants sharing a class may decline it)."""
    from imago.backends.base import LoraBackend, SourceCanvasBackend

    backend = get_backend(backend_id)
    descriptor = backend.descriptor
    assert isinstance(backend, LoraBackend) or not descriptor.implements("loras")
    assert isinstance(backend, SourceCanvasBackend) == any(
        mode.source_canvas for mode in descriptor.reference_modes
    )
    from imago.backends.base import MultipassBackend

    multipass = {strategy for strategy in descriptor.strategy_auxiliary_models if strategy != "single-pass"}
    assert isinstance(backend, MultipassBackend) or not multipass


@pytest.mark.parametrize(
    "runtime_cls",
    [Ideogram46Runtime, Krea2Pipeline, MossRuntime, QwenImageRuntime, ZImageRuntime],
)
def test_model_runtimes_expose_uniform_protocol_methods(runtime_cls):
    for method_name in ("encode_prompt", "release"):
        assert callable(getattr(runtime_cls, method_name, None)), (
            f"{runtime_cls.__name__} missing ModelRuntime.{method_name}"
        )
    # Components, residency and host-memory parking come from the shared base.
    assert issubclass(runtime_cls, ComponentRuntime)


def test_shared_text_encoder_uses_family_neutral_name():
    assert Qwen3VLTextEncoder.__name__ == "Qwen3VLTextEncoder"


def test_a_redraw_refines_every_frame_with_its_requests_guidance():
    import torch
    from imago.backends.base import RefineSettings
    from imago.tiled_redraw import TiledRedrawParams

    guidance = guidance_plan(2.0, cutoff=0.5)
    req = RedrawRequest(
        image=torch.zeros(1, 16, 16, 3),
        conditioning=None,
        negative=None,
        upscale_model=None,
        params=TiledRedrawParams(upscale_by=2.0, steps=2, sampler_name="euler", scheduler="simple", denoise=0.1),
        guidance=guidance,
    )
    assert req.vae_degrid is True
    assert RefineSettings.from_request(req).guidance is guidance


def test_every_model_reserves_its_runtime_components(tmp_path, monkeypatch):
    """One reservation for every model: the files its runtime's components
    load (directory checkpoints by shard), at the planned dtype, plus the
    declared working memory; other models stay resident until room is needed."""
    import torch
    from safetensors.torch import save_file
    from imago import memory_admission
    from imago.backends.configuration import RuntimeEnvironment
    from imago.bundles import declared_bundles
    from imago.job_requests import JobParameters
    from imago.workflow_config import WorkflowConfig

    # Reservations are only planned for CUDA; the arithmetic needs no GPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    stored = {"w": torch.zeros(4, 4, dtype=torch.bfloat16)}
    for bundle in declared_bundles():
        for component in bundle.components:
            for path in component.paths(str(tmp_path)):
                path.parent.mkdir(parents=True, exist_ok=True)
                if path.suffix == ".safetensors":
                    save_file(stored, str(path))
                elif not path.exists():
                    path.write_bytes(b"{}")
    for bundle in declared_bundles():
        base = WorkflowConfig(model_root=str(tmp_path), width=1024, height=1024, device="cuda")
        cfg = JobParameters(model=bundle.model).apply_recipe(base, "a poster")
        plan = planning.resolve_execution_plan(cfg)
        backend = get_backend(plan.render.foundation.backend_id)
        runtime = backend.isolated_runtime(cfg, plan)
        components = tuple(runtime.components.values())
        env = RuntimeEnvironment.from_config(cfg)
        res = memory_admission.render_reservation(env, cfg, plan, components, reference_sizes=())
        assert res is not None and res.keep_foreign, bundle.bundle_id
        assert res.components == frozenset(component.key for component in components)
        assert {role for role, _name in res.assets} >= {"dit", "text_encoder", "vae"}, bundle.bundle_id
        assert res.activation_bytes == backend.descriptor.memory.activation_bytes(1024, 1024, 1)


def test_turbo_discounts_only_declared_dit_weights(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file
    from imago import memory_admission
    from imago.backends.configuration import RuntimeEnvironment
    from imago.components import Component

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for name in ("dit", "te"):
        save_file({"w": torch.zeros(1024, 1024, dtype=torch.bfloat16)}, str(tmp_path / f"{name}.safetensors"))
    components = (
        Component("qwen_image", "dit", (tmp_path / "dit.safetensors",), (), "cuda"),
        Component("qwen_image", "text_encoder", (tmp_path / "te.safetensors",), (), "cuda"),
    )
    env = RuntimeEnvironment(model_root=str(tmp_path), device="cuda")
    weights = {}
    for mode in ("standard", "turbo"):
        cfg = WorkflowConfig_for("qwen-image-21", mode)
        plan = planning.resolve_execution_plan(cfg)
        weights[mode] = memory_admission.render_reservation(
            env, cfg, plan, components, reference_sizes=(),
        ).weights_bytes
    full = 1024 * 1024 * 2
    assert weights["standard"] == math.ceil(2 * full * 1.12)
    assert weights["turbo"] == math.ceil((full * 0.52 + full) * 1.12)


def test_reservations_hold_every_reference_image_at_its_encoded_size(tmp_path, monkeypatch):
    import torch
    from PIL import Image
    from safetensors.torch import save_file
    from imago import memory_admission
    from imago.backends.configuration import RuntimeEnvironment
    from imago.backends.registry import descriptor_for
    from imago.components import Component

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    save_file({"w": torch.zeros(4, 4, dtype=torch.bfloat16)}, str(tmp_path / "dit.safetensors"))
    components = (Component("qwen_image", "dit", (tmp_path / "dit.safetensors",), (), "cuda"),)
    images = []
    for index in range(4):
        path = tmp_path / f"reference-{index}.png"
        Image.new("RGB", (3000, 2000)).save(path)
        images.append(("source" if index == 0 else "reference", path, f"{index:032x}"))
    env = RuntimeEnvironment(model_root=str(tmp_path), device="cuda")
    cfg = WorkflowConfig_for("qwen-image-21", "standard").with_references("instruction", images, resolution=0)
    plan = planning.resolve_execution_plan(cfg)

    # The workflow admits with the sizes it decoded the references at.
    reservation = memory_admission.render_reservation(
        env, cfg, plan, components, reference_sizes=((3000, 2000),) * 4,
    )

    # One reference role holds three images, and native resolution keeps their size.
    width, height = get_backend("qwen_image").edit_canvas_dimensions(3000, 2000, 0)
    memory = descriptor_for(plan.render.foundation.backend_id).memory
    assert reservation.activation_bytes == memory.activation_bytes(
        *cfg.resolve_size(), cfg.batch_size, (width * height,) * 4,
    )


def WorkflowConfig_for(bundle_id: str, acceleration_mode: str):
    from imago.bundles import declared_bundle
    from imago.job_requests import JobParameters
    from imago.workflow_config import WorkflowConfig

    bundle = declared_bundle(bundle_id)
    cfg = JobParameters(model=bundle.model).apply_recipe(WorkflowConfig(width=1024, height=1024), "a poster")
    return replace(cfg, acceleration_mode=acceleration_mode)


def test_moss_backend_prepare_render_works_with_encode_prompt_only_runtime():
    import contextlib
    import torch
    from imago.backends.base import RenderInputs, RenderRequest
    from imago.workflow_config import WorkflowConfig

    class ProtocolOnlyRuntime:
        def __init__(self):
            self.prompts = []

        def encode_prompt(self, prompt: str):
            self.prompts.append(prompt)
            return torch.zeros(1, 4, 8)

        encode_negative = encode_prompt

    cfg = WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="moss_image_sft",
        loras=(),
        width=1024,
        height=1024,
        steps=25,
        cfg=3.0,
        sampler_name="er_sde",
        scheduler="beta",
    )
    plan = planning.resolve_execution_plan(cfg)
    backend = get_backend("moss_image")
    rt = ProtocolOnlyRuntime()
    session = backend.prepare_render(
        rt,
        RenderRequest(
            plan=plan,
            prompt="a studio portrait",
            width=1024,
            height=1024,
            inputs=RenderInputs.from_config(cfg, plan.render.conditioning.protocol),
        ),
        stage=lambda _name: contextlib.nullcontext(),
        say=lambda _msg: None,
    )
    assert rt.prompts == ["a studio portrait", ""]
    assert session.rendered_prompt == "a studio portrait"


def test_krea2_runtime_release_clears_all_caches():
    import torch

    rt = Krea2Pipeline(krea2_models())
    rt.reference_cache().put(("e",), torch.zeros(1))
    rt.prompt_cache().put("p", (1, torch.zeros(1)))
    rt.release()
    assert not len(rt.reference_cache())
    assert not len(rt.prompt_cache())


def test_capability_revision_resolves_for_backend_fallback(monkeypatch):
    from imago.backends.base import BackendDescriptor
    from imago.backends.registry import register_backend, unregister_backend

    contract = planning.CapabilityContract(
        "conditioning.text", 7, "conditioning", "Fallback text contract"
    )

    class FallbackBackend:
        descriptor = BackendDescriptor(
            backend_id="fallback_test",
            family="fallback_test",
            display_name="Fallback Test",
            tasks=frozenset({"text_to_image"}),
            guidance_modes=("none",),
            latent_channels=16,
            latent_downsample=8,
            samplers=tuple(SAMPLERS), schedulers=tuple(SCHEDULERS),
            capabilities=(
                contract,
                planning.CapabilityContract("guidance.none", 1, "guidance", "No CFG"),
            ),
            render_compiler=TEST_RENDER_COMPILER,
        )

    register_backend(
        "fallback_test",
        FallbackBackend,
        replace=True,
        descriptor=FallbackBackend.descriptor,
    )
    try:
        assert planning.capabilities_for("fallback_test")["conditioning.text"].revision == 7
    finally:
        unregister_backend("fallback_test")


def test_validate_models_accepts_complete_moss_dmd_bundle(tmp_path, monkeypatch):
    from imago import validation
    from imago.bundles import resolve_bundle
    from imago.workflow_config import WorkflowConfig

    cfg = WorkflowConfig(prompt_adherence_strength=0.0, 
        model_root=str(tmp_path),
        dit_model_name="moss_image_sft_dmd",
        loras=(),
        width=1024,
        height=1024,
        steps=8,
        cfg=1.0,
        sampler_name="euler",
        scheduler="moss",
        run_tiled_redraw=False,
        run_color_match=False,
        run_seedvr2=False,
        run_blend=False,
        device="cpu",
    )
    bundle = resolve_bundle(cfg, cfg.dit_model_name, "moss_image_dmd")
    for comp in bundle.components:
        for path in comp.paths(str(tmp_path)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"{}")

    # Bypass deep JSON config parsing for stub files while exercising full validate_models flow
    monkeypatch.setattr(
        get_backend("moss_image_dmd"),
        "validate_assets",
        lambda _root, _bundle: None,
    )
    validation.validate_models(cfg)



def _protocol_methods(protocol) -> list[str]:
    return [
        name for name, value in vars(protocol).items()
        if callable(value) and not name.startswith("_")
    ]


def _parameter_names(fn) -> list[str]:
    return [name for name in inspect.signature(fn).parameters if name != "self"]


@pytest.mark.parametrize("backend_id", registered_backends())
@pytest.mark.parametrize("protocol", [
    "ModelBackend", "AssetCheckingBackend", "LoraBackend", "SourceCanvasBackend",
    "PlanAssetBackend", "MetadataBackend", "MultipassBackend",
])
def test_backend_method_signatures_match_protocol(backend_id: str, protocol):
    from imago.backends import base

    protocol = getattr(base, protocol)
    backend = get_backend(backend_id)
    if not isinstance(backend, protocol):
        return
    backend_cls = type(backend)
    for name in _protocol_methods(protocol):
        assert _parameter_names(getattr(backend_cls, name)) == _parameter_names(
            getattr(protocol, name)
        ), f"{backend_cls.__name__}.{name} drifts from {protocol.__name__}.{name}"


@pytest.mark.parametrize(
    "runtime_cls",
    [Ideogram46Runtime, Krea2Pipeline, MossRuntime, QwenImageRuntime, ZImageRuntime],
)
def test_runtime_method_signatures_match_protocol(runtime_cls):
    # Every runtime renders and redraws through the same contracts.
    for protocol in (ModelRuntime, RefineRuntime):
        for name in _protocol_methods(protocol):
            assert _parameter_names(getattr(runtime_cls, name)) == _parameter_names(
                getattr(protocol, name)
            ), f"{runtime_cls.__name__}.{name} drifts from {protocol.__name__}.{name}"


def test_every_model_redraws_through_the_shared_redraw():
    import torch
    from imago.backends.base import RefineTiling
    from imago.backends.refine_tiling import redraw
    from imago.tiled_redraw import TiledRedrawParams

    class Runtime:
        device = "cpu"

        def __init__(self):
            self.frames = []

        def refine_frame(self, frame, conditioning, negative, seed, settings):
            self.frames.append((tuple(frame.shape), conditioning, negative, seed, settings.steps))
            return frame + 1

    runtime = Runtime()
    image = torch.zeros(1, 16, 16, 3)
    request = RedrawRequest(
        image=image, conditioning="cond", negative="neg", upscale_model=None,
        params=TiledRedrawParams(upscale_by=2.0, steps=3, denoise=0.3, seed=9, order="linear", sampler_name="euler", scheduler="simple"),
        guidance=GuidancePlan(),
    )
    out = redraw(RefineTiling(multiple=16), runtime, request)
    # The canvas is scaled once, then refined whole with the runtime's own encoding.
    assert out.shape == (1, 32, 32, 3)
    assert runtime.frames == [((1, 32, 32, 3), "cond", "neg", 9, 3)]
    unchanged = redraw(RefineTiling(), runtime, replace(request, params=TiledRedrawParams(upscale_by=1.0, denoise=0.0, steps=2, sampler_name="euler", scheduler="simple")))
    assert torch.equal(unchanged, image) and len(runtime.frames) == 1


def test_lora_collection_cache_tracks_manifest_and_file_changes(tmp_path):
    import json as _json

    from imago import loaders

    collection_dir = tmp_path / "loras" / "krea2" / "styles"
    collection_dir.mkdir(parents=True)
    lora = collection_dir / "style-a__v1.0.0.safetensors"
    lora.write_bytes(b"")
    manifest = collection_dir / loaders.LORA_COLLECTION_MANIFEST
    item = {
        "id": "style-a", "label": "Style A", "path": lora.name, "version": "1.0.0",
        "description": "A style.", "default_strength": 0.5,
    }
    body = {
        "schema": 1, "id": "styles", "label": "Styles", "kind": "style",
        "selection": "multiple", "description": "Styles.", "items": [item],
    }
    manifest.write_text(_json.dumps(body))
    lora_root = tmp_path / "loras"

    first = loaders._load_lora_collection(manifest, lora_root)
    first["items"].clear()
    assert loaders._load_lora_collection(manifest, lora_root)["items"][0]["label"] == "Style A"

    manifest.write_text(_json.dumps({**body, "items": [{**item, "label": "Renamed"}]}))
    assert loaders._load_lora_collection(manifest, lora_root)["items"][0]["label"] == "Renamed"

    lora.unlink()
    with pytest.raises(ValueError, match="does not exist"):
        loaders._load_lora_collection(manifest, lora_root)


def test_finished_job_json_is_cached_per_row(tmp_path, monkeypatch):
    from imago.jobs import SubmittedJobQueue
    from imago.workflow_config import WorkflowConfig

    with SubmittedJobQueue(tmp_path / "state") as queue:
        queue.submit({"prompt": "a lighthouse"}, WorkflowConfig())
        listed, _ = queue.list_recent_json(limit=10)
        assert listed[0]["state"] == "queued"

        claimed = queue.claim_next()
        queue.complete(claimed.job_id, ["out.png"])
        calls = []
        original = SubmittedJobQueue._record

        def counting(row):
            calls.append(row["job_id"])
            return original(row)

        monkeypatch.setattr(SubmittedJobQueue, "_record", staticmethod(counting))
        first, _ = queue.list_recent_json(limit=10)
        first[0]["state"] = "mutated"
        second, _ = queue.list_recent_json(limit=10)
        assert second[0]["state"] == "succeeded"
        assert second[0]["result"]["paths"] == ["out.png"]
        # Completing the job loaded its finished row once; neither listing
        # loads it again.
        assert calls == []
        assert second == [job.as_json() for job in queue.list_recent(limit=10)[0]]
        assert calls == []


@pytest.mark.parametrize("backend_id", registered_backends())
def test_model_presets_satisfy_backend_contract(backend_id: str):
    from imago.composer_options import _resolve_model_presets
    from imago.profiles import enhancement_preset_options

    descriptor = get_backend(backend_id).descriptor
    assert descriptor.description.strip(), f"{backend_id} should declare a non-empty description"
    assert descriptor.as_json()["description"] == descriptor.description
    assert descriptor.model_presets, f"{backend_id} should declare at least one model preset"
    valid_enhancement_ids = {option["id"] for option in enhancement_preset_options()}
    workflows = {option.id: option for option in descriptor.composer.workflows}
    zh_cn = descriptor.translations.get("zh-CN", {})
    assert descriptor.description in zh_cn, f"{backend_id} description missing zh-CN translation"
    resolution = descriptor.resolution

    resolved = _resolve_model_presets(descriptor, None)
    assert len(resolved) == len(descriptor.model_presets)
    for preset, payload in zip(descriptor.model_presets, resolved, strict=True):
        assert preset.label in zh_cn, f"{backend_id}.{preset.id} label missing zh-CN translation"
        assert preset.description in zh_cn, f"{backend_id}.{preset.id} description missing zh-CN translation"
        if preset.steps is not None:
            workflow = workflows.get(preset.workflow) if preset.workflow else None
            if workflow is not None and workflow.fixed_steps:
                assert preset.steps == workflow.steps
            else:
                assert descriptor.composer.steps_min <= preset.steps <= descriptor.composer.steps_max
        if preset.cfg is not None:
            if "cfg" in descriptor.guidance_modes:
                assert 1.0 <= preset.cfg <= 20.0
            else:
                assert preset.cfg == 1.0
        if preset.enhancement_preset is not None:
            assert preset.enhancement_preset in valid_enhancement_ids
        if payload["sizes"]:
            for size in payload["sizes"]:
                width, height = size["width"], size["height"]
                assert resolution.min_dimension <= width <= resolution.max_dimension
                assert resolution.min_dimension <= height <= resolution.max_dimension
                assert width * height <= resolution.max_pixels
                assert width % resolution.multiple == 0
                assert height % resolution.multiple == 0


def test_recover_running_fails_jobs_that_keep_interrupting(tmp_path):
    from imago.jobs import MAX_JOB_ATTEMPTS, SubmittedJobQueue
    from imago.workflow_config import WorkflowConfig

    with SubmittedJobQueue(tmp_path / "state") as queue:
        job = queue.submit({"prompt": "a lighthouse"}, WorkflowConfig())
        for attempt in range(1, MAX_JOB_ATTEMPTS):
            assert queue.claim_next().attempts == attempt
            assert queue.recover_running() == 1
            assert queue.get(job.job_id).state == "queued"

        assert queue.claim_next().attempts == MAX_JOB_ATTEMPTS
        assert queue.recover_running() == 0
        failed = queue.get(job.job_id)
        assert failed.state == "failed"
        assert "not retried" in failed.error
        assert queue.counts()["failed"] == 1
        assert queue.counts()["running"] == 0


def test_family_rules_live_in_backend_contracts():
    # Family-specific behaviour belongs on BackendDescriptor / ModelBackend so
    # a new model family never needs edits to jobs, recipes, or validation.
    import re

    root = Path(__file__).resolve().parents[2] / "backend" / "imago"
    family_ids = "krea2|moss_image|moss_image_dmd|qwen_image|z_image|ideogram46"
    pattern = re.compile(rf'[!=]=\s*"({family_ids})"|"({family_ids})"\s*[!=]=')
    allowed = {
        # Human-readable family label in an error message.
        ("asset_checks.py", 'family_label = "Krea2" if required_family == "krea2" else required_family'),
    }
    offenders = []
    for path in root.rglob("*.py"):
        relative = path.relative_to(root)
        if relative.parts[0] in {"backends", "third_party", "seedvr2"}:
            continue
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if pattern.search(line) and (str(relative), line.strip()) not in allowed:
                offenders.append(f"{relative}:{number}: {line.strip()}")
    assert not offenders, "\n".join(offenders)


def test_shared_modules_reach_model_families_only_through_the_registry():
    # Shared code reads descriptors and bundles; only a family's own modules
    # import its backend package.
    import re

    root = Path(__file__).resolve().parents[2] / "backend" / "imago"
    pattern = re.compile(r"backends(\.|\s+import\s+)(krea2|moss_image|qwen_image|z_image|ideogram46)")
    offenders = [
        f"{path.relative_to(root)}:{number}: {line.strip()}"
        for path in root.rglob("*.py")
        if path.relative_to(root).parts[0] not in {"backends", "models", "third_party", "seedvr2"}
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if line.lstrip().startswith(("from ", "import ")) and pattern.search(line)
    ]
    assert not offenders, "\n".join(offenders)


def test_every_other_bundle_gets_a_profile_with_its_own_models_and_preset():
    from imago import profiles
    from imago.backends.registry import descriptor_for
    from imago.bundles import declared_bundles, default_bundle

    default = default_bundle()
    assert profiles.resolve_profile(profiles.DEFAULT_PROFILE)["loras"] == [
        {"name": name, "strength": strength} for name, strength in default.loras
    ]
    for bundle in declared_bundles():
        if bundle.default:
            continue
        values = profiles.resolve_profile(bundle.bundle_id)
        descriptor = descriptor_for(bundle.backend)
        assert values["dit-model"] == bundle.model
        assert values["steps"] == descriptor.default_steps
        assert values["loras"] == [{"name": name, "strength": strength} for name, strength in bundle.loras]


def test_default_loras_belong_to_their_bundle_model_only(tmp_path):
    from imago.backends.registry import descriptor_for
    from imago.bundles import declared_bundles, default_bundle, default_loras
    from imago.cli_options import config_from_args, parse_args
    from imago.workflow_config import WorkflowConfig

    def model_bundle(model):
        return next(bundle for bundle in declared_bundles() if bundle.model == model)

    # The configuration boundary carries no model's LoRAs.
    assert WorkflowConfig().loras == []
    assert default_loras(default_bundle().model) == default_bundle().loras
    assert default_loras("krea2/local-finetune.safetensors") == ()
    other = next(bundle for bundle in declared_bundles() if bundle.backend != default_bundle().backend)
    for model in (default_bundle().model, other.model):
        file = tmp_path / "service.toml"
        file.write_text(
            'config-schema = 6\n'
            'pipeline-profile = "balanced"\n'
            'profile-revision = 1\n'
            '[pipeline-overrides]\n'
            f'dit-model = "{model}"\n'
        )
        # Without configured LoRAs or sampling, the selected model's own apply.
        cfg = config_from_args(parse_args(["--config", str(file)]))
        assert cfg.dit_model_name == model
        assert cfg.loras == list(default_loras(model))
        preset = descriptor_for(model_bundle(model).backend).sampling_preset()
        assert (cfg.steps, cfg.sampler_name, cfg.scheduler) == (preset["steps"], preset["sampler"], preset["scheduler"])


def test_moss_descriptor_owns_workflows_and_negative_prompt():
    from imago.backends.moss_image_contract import (
        DEFAULT_MOSS_NEGATIVE_PROMPT,
        DESCRIPTOR as MOSS_IMAGE_DESCRIPTOR,
        DMD_DESCRIPTOR as MOSS_IMAGE_DMD_DESCRIPTOR,
        FINE_CINEMA_NEGATIVE_PROMPT,
        PROTOCOLS,
    )

    assert MOSS_IMAGE_DESCRIPTOR.default_negative_prompt == FINE_CINEMA_NEGATIVE_PROMPT
    assert FINE_CINEMA_NEGATIVE_PROMPT.startswith(DEFAULT_MOSS_NEGATIVE_PROMPT)
    # Every workflow the composer offers has its protocol and denoise program.
    assert set(PROTOCOLS) == set(MOSS_IMAGE_DESCRIPTOR.workflow_ids())
    assert {f"denoise.{protocol.program_id}" for protocol in PROTOCOLS.values()} == {
        contract.capability_id for contract in MOSS_IMAGE_DESCRIPTOR.capabilities if contract.slot == "denoise"
    }
    assert MOSS_IMAGE_DESCRIPTOR.sampling_preset("fast") == {
        "steps": 12, "cfg": 3.0, "sampler": "er_sde", "scheduler": "simple",
    }
    # The 8-step DMD variant never takes local finetunes or the SFT prompt.
    assert not MOSS_IMAGE_DMD_DESCRIPTOR.local_finetunes
    assert MOSS_IMAGE_DMD_DESCRIPTOR.workflow_ids() == ("standard",)
    assert MOSS_IMAGE_DMD_DESCRIPTOR.size_presets is None
    assert MOSS_IMAGE_DMD_DESCRIPTOR.default_negative_prompt == ""


def test_named_refine_model_fills_its_published_refine_presets():
    from imago.backends.z_image_contract import DESCRIPTOR as Z_IMAGE_DESCRIPTOR
    from imago.job_requests import JobEnhancement
    from imago.workflow_config import WorkflowConfig

    defaults = Z_IMAGE_DESCRIPTOR.refine_defaults
    enhancement = JobEnhancement.from_json(
        {"tiled_redraw": {"enabled": True, "model": "z_image/z-image-turbo__bf16.safetensors", "upscale_by": 1}},
        WorkflowConfig(),
    )
    redraw = enhancement.tiled_redraw
    assert (redraw.steps, redraw.denoise, redraw.sampler, redraw.scheduler) == (
        defaults.steps, defaults.denoise, defaults.sampler, defaults.scheduler,
    )
    # Explicit values still win.
    explicit = JobEnhancement.from_json(
        {"tiled_redraw": {"enabled": True, "model": "z_image/z-image-turbo__bf16.safetensors", "steps": 4}},
        WorkflowConfig(),
    )
    assert explicit.tiled_redraw.steps == 4


def test_batch_activation_estimate_charges_the_decode_peak_once():
    """VAEs decode one image at a time, so a batch adds only per-image extras."""
    from imago.backends.base import MemoryProfile
    from imago.memory_admission import GIB

    profile = MemoryProfile(decode_per_pixel=1536, extra_per_pixel=128)
    single = profile.activation_bytes(2048, 2048, 1)
    six = profile.activation_bytes(2048, 2048, 6)
    assert single == 2 * GIB + 2048 * 2048 * 1536
    assert six - single == 5 * 2048 * 2048 * 128
    flat = MemoryProfile(decode_per_pixel=0, base_bytes=3 * GIB, extra_per_image=2 * GIB)
    assert flat.activation_bytes(1024, 1024, 4) == 9 * GIB
    # References add their encoding; a floor holds small canvases.
    assert MemoryProfile(decode_per_pixel=0, min_bytes=4 * GIB).activation_bytes(64, 64, 1, (1024 * 1024, 1024 * 1024)) == 6 * GIB


@pytest.mark.parametrize("backend_id", registered_backends())
def test_every_model_declares_its_working_memory(backend_id: str):
    memory = get_backend(backend_id).descriptor.memory
    assert memory is not None and memory.decode_per_pixel > 0


def test_z_image_decodes_pipeline_latents_per_image_without_vae_retiling():
    """Pipeline latents are unscaled, decoded one image at a time with the
    VAE's own tiling suspended, and mapped from [-1, 1] to BHWC [0, 1]."""
    from types import SimpleNamespace

    import torch

    class VAE:
        config = SimpleNamespace(scaling_factor=2.0, shift_factor=0.5)
        dtype = torch.float32

        def __init__(self):
            self.use_tiling = True
            self.calls = []

        def disable_tiling(self):
            self.use_tiling = False

        def enable_tiling(self):
            self.use_tiling = True

        def decode(self, latent, return_dict):
            self.calls.append((tuple(latent.shape), self.use_tiling))
            pixels = latent[:, :3].repeat_interleave(8, dim=-2).repeat_interleave(8, dim=-1)
            return (pixels.clamp(-1, 1),)

    runtime = ZImageRuntime(ZImageModels(
        dit=Path("dit"), text_encoder=Path("te"), tokenizer=Path("tok"), vae=Path("vae"),
        device="cpu", dtype=torch.float32,
    ))
    runtime.install("vae", vae := VAE())
    latents = torch.full((2, 16, 4, 6), 1.0)

    images = runtime.decode_vae(latents)

    assert images.shape == (2, 32, 48, 3)
    # (1 / 2 + 0.5) = 1.0 in [-1, 1] -> 1.0 after mapping to [0, 1].
    torch.testing.assert_close(images, torch.ones_like(images))
    assert vae.calls == [((1, 16, 4, 6), False)] * 2
    assert vae.use_tiling is True


def test_z_image_redraw_runs_the_shared_partial_denoise():
    """A Z-Image redraw samples like every backend's: from the frame's encoded
    latent over exactly ``steps`` of the shared stretched schedule."""
    from types import SimpleNamespace

    import torch

    from imago import sampling
    from imago.backends.base import RefineSettings
    from imago.backends.z_image import turbo_sigmas

    class VAE:
        config = SimpleNamespace(scaling_factor=1.0, shift_factor=0.0)
        dtype = torch.float32

        def encode(self, pixels):
            latent = pixels[:, :1].repeat(1, 16, 1, 1)[..., ::8, ::8]
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: latent))

        def decode(self, latent, return_dict):
            return (latent[:, :3].repeat_interleave(8, dim=-2).repeat_interleave(8, dim=-1).clamp(-1, 1),)

        def disable_tiling(self):
            pass

        def enable_tiling(self):
            pass

    class DiT:
        in_channels = 16
        dtype = torch.float32

        def __init__(self):
            self.timesteps = []

        def __call__(self, images, timestep, conditioning, return_dict):
            self.timesteps.append(float(timestep.reshape(-1)[0]))
            return ([torch.zeros_like(image) for image in images],)

    runtime = ZImageRuntime(ZImageModels(
        dit=Path("dit"), text_encoder=Path("te"), tokenizer=Path("tok"), vae=Path("vae"),
        device="cpu", dtype=torch.float32,
    ))
    runtime.install("vae", VAE())
    runtime.install("dit", dit := DiT())
    frame = torch.full((1, 32, 48, 3), 0.25)
    settings = RefineSettings(steps=3, denoise=0.35, guidance=GuidancePlan(), sampler="euler", scheduler="simple")

    out = runtime.refine_frame(frame, [torch.zeros(1, 4)], None, 7, settings)

    assert out.shape == (1, 32, 48, 3)
    expected = sampling.executed_sigmas(turbo_sigmas, 3, 0.35)
    assert len(dit.timesteps) == 3
    torch.testing.assert_close(
        torch.tensor(dit.timesteps), 1 - expected[:-1].to(torch.float32), atol=1e-6, rtol=0,
    )


def test_z_image_sample_latent_supports_beta_schedule_and_50pct_cfg_cutoff():
    """Z-Image keeps turbo_sigmas for simple, uses shared FlowMatch schedules
    for beta/sgm_uniform, and gates negative calls with its 50% cfg_cutoff."""
    import torch

    from imago import sampling
    from imago.backends.z_image import build_z_image_sigmas, turbo_sigmas

    class DiT:
        in_channels = 16
        dtype = torch.float32

        def __init__(self):
            self.calls: list[tuple[float, float]] = []

        def __call__(self, images, timestep, conditioning, return_dict):
            marker = float(conditioning[0].reshape(-1)[0])
            self.calls.append((float(timestep.reshape(-1)[0]), marker))
            return ([torch.full_like(image, marker) for image in images],)

    runtime = ZImageRuntime(ZImageModels(
        dit=Path("dit"), text_encoder=Path("te"), tokenizer=Path("tok"), vae=Path("vae"),
        device="cpu", dtype=torch.float32,
    ))
    runtime.install("dit", dit := DiT())

    torch.testing.assert_close(
        build_z_image_sigmas(runtime._model_sampling, "simple", 9),
        turbo_sigmas(9),
    )
    beta_sigmas = build_z_image_sigmas(runtime._model_sampling, "beta", 12)
    torch.testing.assert_close(
        beta_sigmas,
        sampling.calculate_sigmas(runtime._model_sampling, "beta", 12, denoise=1.0),
    )

    pos = [torch.ones(1, 4)]
    neg = [torch.full((1, 4), -1.0)]

    # CFG 1.35 with 50% cutoff runs negative calls only on the first 6 of 12 steps.
    runtime.sample_latent(
        pos,
        width=32,
        height=32,
        steps=12,
        seed=42,
        batch_size=1,
        negative=neg,
        guidance=guidance_plan(1.35, cutoff=0.5),
        sampler_name="euler",
        scheduler="beta",
    )
    pos_calls = [ts for ts, marker in dit.calls if marker > 0]
    neg_calls = [ts for ts, marker in dit.calls if marker < 0]
    assert len(pos_calls) == 12
    assert len(neg_calls) == 6
    torch.testing.assert_close(
        torch.tensor(neg_calls), 1 - beta_sigmas[:6].to(torch.float32), atol=1e-6, rtol=0,
    )

    # CFG 1.0 never invokes the negative branch even if negative embeddings are passed.
    dit.calls.clear()
    runtime.sample_latent(
        pos,
        width=32,
        height=32,
        steps=12,
        seed=42,
        batch_size=1,
        negative=neg,
        guidance=guidance_plan(1.0),
        sampler_name="er_sde",
        scheduler="beta",
    )
    assert all(marker > 0 for _, marker in dit.calls)


@pytest.mark.parametrize("backend_id", sorted(registered_backends()))
def test_adapters_a_model_plans_itself_are_builtin_when_it_takes_no_loras(backend_id: str):
    """Preflight validates planned adapters outside the built-in roles as user
    LoRAs, so a model without user LoRAs must declare the roles of the
    adapters its own workflows and parameters add."""
    from imago.bundles import template_bundle
    from imago.workflow_config import WorkflowConfig

    descriptor = get_backend(backend_id).descriptor
    bundle = template_bundle(backend_id)
    if descriptor.implements("loras") or bundle is None:
        pytest.skip("takes user LoRAs or has no declared bundle")
    base = replace(
        WorkflowConfig(), dit_model_name=bundle.model, loras=[], width=1024, height=1024, prompt_adherence_strength=0.0,
        steps=descriptor.default_steps or 8, cfg=descriptor.default_cfg or 1.0,
        sampler_name=descriptor.default_sampler or "euler",
        scheduler=descriptor.default_scheduler or "simple",
        run_seedvr2=False, run_blend=False, decode_vae_name=None,
    )
    variants = [replace(base, workflow=workflow) for workflow in descriptor.workflow_ids()]
    if "magic_prompt" in descriptor.backend_params:
        variants.append(replace(base, magic_prompt=True))
    for cfg in variants:
        foundation = planning.resolve_execution_plan(cfg).render.foundation
        for adapter in (*foundation.static_adapters, *foundation.runtime_adapters):
            assert adapter.role in descriptor.builtin_adapter_roles, (cfg.workflow, adapter)


def test_every_model_records_its_own_components():
    from imago.bundles import declared_bundles
    from imago.job_requests import JobParameters
    from imago.metadata import build_generation_manifest
    from imago.workflow_config import WorkflowConfig

    for bundle in declared_bundles():
        cfg = JobParameters(model=bundle.model).apply_recipe(WorkflowConfig(device="cpu"), "a poster")
        manifest = build_generation_manifest(
            cfg, "a poster", 1024, 1024, execution_plan=planning.resolve_execution_plan(cfg),
        )
        components = {component.role: component.name for component in bundle.components}
        assert manifest["models"]["diffusion"] == bundle.model
        assert manifest["models"]["text_encoder"] == components["text_encoder"], bundle.bundle_id
        assert manifest["models"]["vae"] == components["vae"], bundle.bundle_id


@pytest.mark.parametrize("backend_id", registered_backends())
def test_strategy_auxiliary_models_have_owners(backend_id: str):
    from imago.workflow import AUXILIARY_OWNERS

    descriptor = get_backend(backend_id).descriptor
    for kinds in descriptor.strategy_auxiliary_models.values():
        assert set(kinds) <= set(AUXILIARY_OWNERS)


@pytest.mark.parametrize("backend_id", registered_backends())
def test_render_sessions_implement_the_render_stages(backend_id: str):
    import sys

    backend = get_backend(backend_id)
    annotation = inspect.signature(type(backend).prepare_render).return_annotation
    module = sys.modules[type(backend).__module__]
    session_cls = getattr(module, annotation) if isinstance(annotation, str) else annotation
    assert all(callable(getattr(session_cls, name, None)) for name in ("sample_latent", "decode"))


def test_model_settings_are_held_to_their_declared_ranges():
    from imago.validation import validate_settings
    from imago.workflow_config import WorkflowConfig

    validate_settings(WorkflowConfig())
    with pytest.raises(ValueError, match="edit-grounding-px must be at least 0 and at most 4096"):
        validate_settings(WorkflowConfig().with_settings(edit_grounding_px=5000))
    with pytest.raises(ValueError, match="visual-relay-depth-strength must be greater than 0"):
        validate_settings(WorkflowConfig().with_settings(visual_relay_depth_strength=0.0))
    with pytest.raises(ValueError, match="divisible by 32"):
        validate_settings(WorkflowConfig().with_settings(visual_relay_source_longest_side=1000))


def test_shared_modules_name_no_model_family():
    # A family's ids, labels, prompts and sources live in its own backend
    # modules; shared code reads them from the descriptor.
    import re

    from imago.backends.registry import registered_descriptors

    root = Path(__file__).resolve().parents[2] / "backend" / "imago"
    names = {
        name
        for descriptor in registered_descriptors()
        for name in (descriptor.family, descriptor.family_label, descriptor.display_name, descriptor.backend_id)
        if name
    }
    pattern = re.compile("|".join(re.escape(name) for name in sorted(names)), re.IGNORECASE)
    shared = [
        path for path in root.rglob("*.py")
        if path.relative_to(root).parts[0] not in {"backends", "models", "third_party", "seedvr2", "dlss5nr"}
    ]
    # The Qwen3-VL encoder and its chat format serve every family that conditions on it.
    shared += [root / "models" / "text_encoder.py", root / "models" / "qwen_chat.py"]
    offenders = [
        f"{path.relative_to(root)}:{number}: {line.strip()}"
        for path in shared
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1)
        if pattern.search(line)
    ]
    assert not offenders, "\n".join(offenders)


def test_shared_encoder_carries_no_family_conditioning_protocol():
    # Tap stacking, prefix stripping and weighted negatives belong to the
    # family that reads them (Krea 2: backends/krea2/conditioning.py).
    import imago.models.text_encoder as text_encoder

    source = Path(text_encoder.__file__).read_text(encoding="utf-8")
    for name in ("tap_layers", "negative_prompt", "_template_end", "encode_weighted", "encode_grounded"):
        assert name not in source


def test_guidance_mode_ids_are_family_neutral():
    from imago.backends.registry import registered_descriptors

    for descriptor in registered_descriptors():
        for mode in descriptor.guidance_modes:
            assert descriptor.family not in mode and descriptor.backend_id not in mode


def test_expansion_prompt_is_declared_by_the_vision_language_backend():
    from imago.backends.base import ExpansionPrompt
    from imago.backends.krea2_contract import DESCRIPTOR as KREA2
    from imago.backends.registry import expansion_prompt, registered_descriptors, vision_language_descriptor

    provider = vision_language_descriptor()
    assert provider is not None and provider.expansion_prompt is not None
    assert expansion_prompt() is provider.expansion_prompt
    assert provider.expansion_prompt.source.startswith("https://")
    # Only a model with a vision-language runtime can expand themes.
    assert all(
        descriptor.expansion_prompt is None
        for descriptor in registered_descriptors()
        if not descriptor.vision_language
    )
    with pytest.raises(ValueError, match="without a vision-language runtime"):
        replace(KREA2, vision_language=False)
    with pytest.raises(ValueError, match="must not be empty"):
        ExpansionPrompt("  ")


def test_expanded_prompts_record_the_declared_source():
    from imago import metadata
    from imago.backends.registry import expansion_prompt
    from imago.workflow_config import WorkflowConfig

    declared = expansion_prompt()
    cfg = WorkflowConfig(prompt_theme="harbor", prompt_index=0, prompt_seed=1)
    assert cfg.theme_system_prompt == declared.text
    expansion = metadata._prompt_metadata(cfg, "p", None)["expansion"]
    assert expansion["system_prompt_source"] == declared.source
    custom = replace(cfg, theme_system_prompt="Be brief.")
    assert metadata._prompt_metadata(custom, "p", None)["expansion"]["system_prompt_source"] is None


def test_theme_expansion_is_rejected_when_the_provider_declares_no_prompt(monkeypatch):
    from imago import validation
    from imago.backends import registry
    from imago.workflow_config import WorkflowConfig

    provider = registry.vision_language_descriptor()
    cfg = WorkflowConfig(prompt_theme="harbor", prompt_index=0, prompt_seed=1)
    monkeypatch.setattr(registry, "vision_language_descriptor", lambda: replace(provider, expansion_prompt=None))
    with pytest.raises(
        ValueError, match=f"theme expansion is unavailable: {provider.display_name} declares no expansion prompt",
    ):
        validation.validate_settings(cfg)
    assert WorkflowConfig().theme_system_prompt == ""
    monkeypatch.setattr(registry, "vision_language_descriptor", lambda: None)
    with pytest.raises(ValueError, match="no registered model provides a vision-language runtime"):
        registry.require_expansion_prompt()


def test_weighted_negative_prompts_are_a_declared_capability():
    from imago.backends.registry import registered_descriptors
    from imago.negative_prompt import has_weighted_concepts

    readers = {descriptor.backend_id for descriptor in registered_descriptors() if descriptor.weighted_negative_prompt}
    assert readers == {"krea2"}
    for descriptor in registered_descriptors():
        assert descriptor.as_json()["weighted_negative_prompt"] is descriptor.weighted_negative_prompt
        if not descriptor.weighted_negative_prompt:
            planning.reject_unread_negative_weights(descriptor, "blurry, (bad hands)")
            with pytest.raises(ValueError, match="does not read weighted negative concepts"):
                planning.reject_unread_negative_weights(descriptor, "blurry, (bad hands:1.4)")
    assert has_weighted_concepts("(a:-1)") and has_weighted_concepts("x, (a:2)")
    assert not has_weighted_concepts(r"\(a:2\), (plain), b")


def test_cfg_cutoff_is_declared_by_the_contract_and_planned_only_with_cfg():
    from imago.backends.registry import registered_descriptors
    from imago.workflow_config import WorkflowConfig

    for descriptor in registered_descriptors():
        assert 0 < descriptor.cfg_cutoff <= 1
    guided = planning._compile_for_backend("ideogram46", WorkflowConfig(cfg=1.35, scheduler="logit_normal"))
    assert guided.denoise.guidance.cutoff == 0.75
    assert guided.denoise.guidance.as_json()["cutoff"] == 0.75
    unguided = planning._compile_for_backend("ideogram46", WorkflowConfig(cfg=1.0, scheduler="logit_normal"))
    assert unguided.denoise.guidance.cutoff == 1.0
    # A model without a cutoff plans every step guided, with unchanged JSON.
    every_step = planning._compile_for_backend("moss_image", WorkflowConfig(cfg=4.0))
    assert every_step.denoise.guidance.cutoff == 1.0
    assert "cutoff" not in every_step.denoise.guidance.as_json()


def test_a_z_image_batch_item_equals_the_single_render_of_its_seed():
    import torch

    class DiT:
        in_channels = 16
        dtype = torch.float32

        def __call__(self, images, timestep, conditioning, return_dict):
            return ([image * 0.5 + cond.mean() for image, cond in zip(images, conditioning)],)

    runtime = ZImageRuntime(ZImageModels(
        dit=Path("dit"), text_encoder=Path("te"), tokenizer=Path("tok"), vae=Path("vae"),
        device="cpu", dtype=torch.float32,
    ))
    runtime.install("dit", DiT())
    options = dict(
        width=32, height=32, steps=4, sampler_name="euler_ancestral", scheduler="simple",
        negative=None, guidance=GuidancePlan(),
    )
    batch = runtime.sample_latent([torch.ones(1, 4)], seed=5, batch_size=2, **options)
    alone = runtime.sample_latent([torch.ones(1, 4)], seed=6, batch_size=1, **options)
    assert torch.equal(batch[1:], alone)


def test_model_settings_are_declared_and_become_options_and_config_values(monkeypatch):
    """A model's own operator settings come from its descriptor: shared
    configuration, CLI options and validation read the declarations."""
    from imago.backends import registry
    from imago.backends.base import ModelSetting
    from imago.cli_options import build_config_parser
    from imago.config import config_options
    from imago.workflow_config import WorkflowConfig

    declared = registry.model_settings()
    options = config_options(build_config_parser())
    defaults = WorkflowConfig()
    for name, setting in declared.items():
        assert setting.option in options
        assert defaults.setting(name) == setting.default
    with pytest.raises(ValueError, match="unknown model settings"):
        defaults.with_settings(not_declared=1)
    with pytest.raises(ValueError, match="int, float or string"):
        ModelSetting("flag", True, "a boolean")
    krea = get_backend("krea2").descriptor
    with pytest.raises(ValueError, match="declare a range"):
        ModelSetting("unbounded", 1.0, "a number without bounds")
    clash = replace(krea, settings=(ModelSetting(krea.settings[0].name, 99.0, "another default", minimum=0, maximum=100),))
    monkeypatch.setattr(registry, "registered_descriptors", lambda: (krea, clash))
    with pytest.raises(ValueError, match="different defaults"):
        registry.model_settings()


def test_vae_degridding_reaches_the_decodes_of_models_that_take_it():
    """Renders and redraws decode with the request's VAE degridding exactly
    when the model's descriptor takes it; no family plumbs it by hand."""
    from types import SimpleNamespace

    import torch

    from imago.backends.base import RefineSettings
    from imago.backends.component_backend import ComponentBackend, RuntimeSession

    settings = RefineSettings(
        steps=2, denoise=0.5, guidance=GuidancePlan(), sampler="euler", scheduler="simple", degrid=False,
    )
    frame = torch.zeros(1, 64, 64, 3)
    for backend_id in registered_backends():
        backend = get_backend(backend_id)
        if not isinstance(backend, ComponentBackend):
            continue
        degrid = {"degrid": False} if backend.descriptor.takes("vae_degrid") else {}
        session = backend._with_degrid(
            RuntimeSession(None, None, "", decode_args={"kept": 1}),
            SimpleNamespace(inputs=SimpleNamespace(vae_degrid=False)),
        )
        assert dict(session.decode_args) == {"kept": 1, **degrid}
        runtime = backend.runtime_class.__new__(backend.runtime_class)
        runtime.descriptor = backend.descriptor
        refine_args = runtime.refine_decode_args(frame, settings)
        assert {key: value for key, value in refine_args.items() if key == "degrid"} == degrid
