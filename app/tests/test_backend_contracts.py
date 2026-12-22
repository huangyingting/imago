"""Uniform interface contract tests enforced across every registered model backend."""

from __future__ import annotations

import inspect
from dataclasses import replace
import types
from pathlib import Path
import pytest

from imago import planning
from imago.backends.base import (
    MemoryPlanningBackend,
    ModelBackend,
    ModelRuntime,
    RefineRuntime,
    RedrawRequest,
)
from imago.backends.ideogram46 import Ideogram46Runtime
from imago.backends.krea2 import Krea2Runtime
from imago.backends.moss_image import MossRuntime
from imago.backends.qwen_image import QwenImageRuntime
from imago.backends.registry import get_backend, registered_backends
from imago.backends.z_image import ZImageModels, ZImageRuntime
from imago.components import ComponentRuntime
from imago.models.text_encoder import Qwen3VLTextEncoder


@pytest.mark.parametrize("backend_id", registered_backends())
def test_registered_backend_satisfies_uniform_protocols(backend_id: str):
    backend = get_backend(backend_id)

    assert isinstance(backend, ModelBackend)
    assert isinstance(backend, MemoryPlanningBackend)
    assert backend.descriptor.backend_id == backend_id

    # The descriptor is the single contract: its capabilities plan, its
    # compiler compiles, and its runtime factory built this backend.
    caps = backend.descriptor.capabilities
    assert caps
    planned_caps = planning.capabilities_for(backend_id)
    for contract in caps:
        assert planned_caps[contract.capability_id] is contract
    assert callable(backend.descriptor.compiler())
    assert not hasattr(backend, "capabilities")
    assert not hasattr(backend, "compile_render")


@pytest.mark.parametrize("backend_id", registered_backends())
def test_backend_validate_lora_rejects_unsupported_families(backend_id: str, tmp_path):
    backend = get_backend(backend_id)
    if backend.descriptor.lora_formats:
        with pytest.raises(FileNotFoundError):
            backend.validate_lora("nonexistent.safetensors", str(tmp_path))
    else:
        with pytest.raises(ValueError, match="does not support LoRAs"):
            backend.validate_lora("any.safetensors", str(tmp_path))


@pytest.mark.parametrize(
    "runtime_cls",
    [Ideogram46Runtime, Krea2Runtime, MossRuntime, QwenImageRuntime, ZImageRuntime],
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


def test_redraw_request_defaults_keep_non_krea2_backends_clean():
    import torch
    from imago.tiled_redraw import TiledRedrawParams

    req = RedrawRequest(
        image=torch.zeros(1, 16, 16, 3),
        conditioning=None,
        negative=None,
        upscale_model=None,
        params=TiledRedrawParams(),
    )
    assert req.negative_guidance_strength == 0.0
    assert req.negative_guidance_steps == 5
    assert req.vae_degrid is True
    assert req.upscale_degrid is True


def test_krea2_memory_reservation_matches_geometry_aware_render_reservation(tmp_path, monkeypatch):
    import torch
    from safetensors.torch import save_file
    from imago import memory_admission
    from imago.backends.configuration import RuntimeEnvironment
    from imago.workflow import WorkflowConfig

    # Reservations are only planned for CUDA; the arithmetic needs no GPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)

    for rel in (
        "diffusion_models/krea2/krea2-moody-mix__v7.0-bf16.safetensors",
        "text_encoders/qwen3-vl-4b__bf16.safetensors",
        "vae/qwen-image-16ch__bf16.safetensors",
        "loras/krea2/styles/krea2-atmospheric-photography__v1.0.0.safetensors",
    ):
        p = tmp_path / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        save_file({"w": torch.zeros(4, 4, dtype=torch.bfloat16)}, str(p))

    cfg = WorkflowConfig(
        model_root=str(tmp_path),
        width=2048,
        height=2048,
        batch_size=2,
        device="cuda",
    )
    plan = planning.resolve_execution_plan(cfg)
    env = RuntimeEnvironment.from_config(cfg)
    backend = get_backend("krea2")

    res = backend.memory_reservation(env, cfg, plan)
    expected = memory_admission.render_reservation(env, cfg, plan)
    assert res == expected
    assert res is not None and res.keep_foreign is True


def test_moss_backend_prepare_render_works_with_encode_prompt_only_runtime():
    import contextlib
    import torch
    from imago.backends.base import RenderInputs, RenderRequest
    from imago.workflow import WorkflowConfig

    class ProtocolOnlyRuntime:
        def __init__(self):
            self.prompts = []

        def encode_prompt(self, prompt: str):
            self.prompts.append(prompt)
            return torch.zeros(1, 4, 8)

    cfg = WorkflowConfig(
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
            inputs=RenderInputs.from_config(cfg),
        ),
        stage=lambda _name: contextlib.nullcontext(),
        say=lambda _msg: None,
    )
    assert rt.prompts == ["a studio portrait", ""]
    assert session.rendered_prompt == "a studio portrait"


def test_krea2_runtime_release_clears_all_caches():
    import torch
    from imago.backends.krea2_pipeline import Krea2Models

    rt = Krea2Runtime(Krea2Models(device="cpu", dtype=torch.float32))
    rt._cache("schedules").put(("k",), torch.zeros(1))
    rt._cache("edit_sources").put(("e",), (torch.zeros(1),))
    rt._cache("prompts").put("p", (1, torch.zeros(1)))
    rt.release()
    assert not len(rt._cache("schedules"))
    assert not len(rt._cache("edit_sources"))
    assert not len(rt._cache("prompts"))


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
            capabilities=(
                contract,
                planning.CapabilityContract("guidance.none", 1, "guidance", "No CFG"),
            ),
        )

    register_backend(
        "fallback_test",
        FallbackBackend,
        replace=True,
        descriptor=FallbackBackend.descriptor,
    )
    try:
        assert planning._capability_revision("fallback_test", "conditioning.text") == 7
    finally:
        unregister_backend("fallback_test")


def test_validate_models_accepts_complete_moss_dmd_bundle(tmp_path, monkeypatch):
    from imago import validation
    from imago.bundles import resolve_bundle
    from imago.workflow import WorkflowConfig

    cfg = WorkflowConfig(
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
@pytest.mark.parametrize("protocol", [ModelBackend, MemoryPlanningBackend])
def test_backend_method_signatures_match_protocol(backend_id: str, protocol):
    backend_cls = type(get_backend(backend_id))
    for name in _protocol_methods(protocol):
        assert _parameter_names(getattr(backend_cls, name)) == _parameter_names(
            getattr(protocol, name)
        ), f"{backend_cls.__name__}.{name} drifts from {protocol.__name__}.{name}"


@pytest.mark.parametrize(
    "runtime_cls",
    [Ideogram46Runtime, Krea2Runtime, MossRuntime, QwenImageRuntime, ZImageRuntime],
)
def test_runtime_method_signatures_match_protocol(runtime_cls):
    # Every runtime renders and redraws through the same contracts.
    for protocol in (ModelRuntime, RefineRuntime):
        for name in _protocol_methods(protocol):
            assert _parameter_names(getattr(runtime_cls, name)) == _parameter_names(
                getattr(protocol, name)
            ), f"{runtime_cls.__name__}.{name} drifts from {protocol.__name__}.{name}"


def test_moss_conditioning_runtime_follows_shared_contract(monkeypatch):
    from imago.workflow import WorkflowConfig

    backend = get_backend("moss_image")
    sentinel = object()
    seen = []
    monkeypatch.setattr(
        backend, "runtime", lambda cfg, plan=None: seen.append((cfg, plan)) or sentinel,
    )
    cfg = WorkflowConfig(dit_model_name="moss_image_sft", loras=())
    assert backend.conditioning_runtime(cfg) is sentinel
    assert seen == [(cfg, None)]


def test_moss_runtime_requires_plan_for_environment():
    from imago.backends.configuration import RuntimeEnvironment
    from imago.workflow import WorkflowConfig

    env = RuntimeEnvironment.from_config(WorkflowConfig(dit_model_name="moss_image_sft", loras=()))
    with pytest.raises(TypeError, match="requires an execution plan"):
        get_backend("moss_image").runtime(env)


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
        params=TiledRedrawParams(upscale_by=2.0, steps=3, denoise=0.3, seed=9, order="linear"),
    )
    out = redraw(RefineTiling(multiple=16), runtime, request)
    # The canvas is scaled once, then refined whole with the runtime's own encoding.
    assert out.shape == (1, 32, 32, 3)
    assert runtime.frames == [((1, 32, 32, 3), "cond", "neg", 9, 3)]
    unchanged = redraw(RefineTiling(), runtime, replace(request, params=TiledRedrawParams(upscale_by=1.0, denoise=0.0)))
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
    from imago.workflow import WorkflowConfig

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
        assert calls == [claimed.job_id]
        assert second == [job.as_json() for job in queue.list_recent(limit=10)[0]]


def test_recover_running_fails_jobs_that_keep_interrupting(tmp_path):
    from imago.jobs import MAX_JOB_ATTEMPTS, SubmittedJobQueue
    from imago.workflow import WorkflowConfig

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
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "backend" / "imago"
    family_ids = "krea2|moss_image|moss_image_dmd|qwen_image|z_image|ideogram46"
    pattern = re.compile(rf'[!=]=\s*"({family_ids})"|"({family_ids})"\s*[!=]=')
    allowed = {
        # Krea 2's own checkpoint discovery, reached via Krea2Backend.installed_models.
        ("loaders.py", 'if parts[0] != "krea2":'),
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

    root = Path(__file__).resolve().parents[1] / "backend" / "imago"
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
        profile = descriptor.sampling_profile(bundle.model, "standard") if descriptor.sampling_profile else None
        assert values["dit-model"] == bundle.model
        assert values["steps"] == (profile.steps if profile else descriptor.default_steps)
        assert values["loras"] == [{"name": name, "strength": strength} for name, strength in bundle.loras]


def test_default_loras_belong_to_their_bundle_model_only(tmp_path):
    from imago.backends.registry import descriptor_for
    from imago.bundles import declared_bundles, default_bundle, default_loras
    from imago.cli import config_from_args, parse_args
    from imago.workflow import WorkflowConfig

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
            'config-schema = 5\n'
            'pipeline-profile = "balanced"\n'
            'profile-revision = 1\n'
            '[pipeline-overrides]\n'
            f'dit-model = "{model}"\n'
        )
        # Without configured LoRAs or sampling, the selected model's own apply.
        cfg = config_from_args(parse_args(["--config", str(file)]))
        assert cfg.dit_model_name == model
        assert cfg.loras == list(default_loras(model))
        preset = descriptor_for(model_bundle(model).backend).sampling_preset(model)
        assert (cfg.steps, cfg.sampler_name, cfg.scheduler) == (preset["steps"], preset["sampler"], preset["scheduler"])


def test_moss_descriptor_owns_profiles_and_negative_prompt():
    from imago.backends.moss_image_contract import (
        DEFAULT_MOSS_NEGATIVE_PROMPT,
        DESCRIPTOR as MOSS_IMAGE_DESCRIPTOR,
        DMD_DESCRIPTOR as MOSS_IMAGE_DMD_DESCRIPTOR,
    )

    assert MOSS_IMAGE_DESCRIPTOR.default_negative_prompt == DEFAULT_MOSS_NEGATIVE_PROMPT
    programs = {
        MOSS_IMAGE_DESCRIPTOR.sampling_profile("moss_image_sft", workflow).program_id
        for workflow in MOSS_IMAGE_DESCRIPTOR.workflow_ids()
    }
    assert programs == {"moss-image", "moss-image-fast-dmd"}
    # The 8-step DMD variant never takes local finetunes or the SFT prompt.
    assert not MOSS_IMAGE_DMD_DESCRIPTOR.local_finetunes
    assert MOSS_IMAGE_DMD_DESCRIPTOR.sampling_profile is None
    assert MOSS_IMAGE_DMD_DESCRIPTOR.default_negative_prompt == ""


def test_named_refine_model_fills_its_published_refine_presets():
    from imago.backends.z_image_contract import DESCRIPTOR as Z_IMAGE_DESCRIPTOR
    from imago.jobs import JobEnhancement
    from imago.workflow import WorkflowConfig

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
    assert MemoryProfile(decode_per_pixel=0, min_bytes=4 * GIB).activation_bytes(64, 64, 1, references=2) == 6 * GIB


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

    images = runtime.decode_latents(latents)

    assert images.shape == (2, 32, 48, 3)
    # (1 / 2 + 0.5) = 1.0 in [-1, 1] -> 1.0 after mapping to [0, 1].
    torch.testing.assert_close(images, torch.ones_like(images))
    assert vae.calls == [((1, 16, 4, 6), False)] * 2
    assert vae.use_tiling is True


@pytest.mark.parametrize("backend_id", sorted(registered_backends()))
def test_adapters_a_model_plans_itself_are_builtin_when_it_takes_no_loras(backend_id: str):
    """Preflight validates planned adapters outside the built-in roles as user
    LoRAs, so a model without user LoRAs must declare the roles of the
    adapters its own workflows and parameters add."""
    from dataclasses import replace

    from imago.bundles import template_bundle
    from imago.workflow import WorkflowConfig

    descriptor = get_backend(backend_id).descriptor
    bundle = template_bundle(backend_id)
    if descriptor.implements("loras") or bundle is None:
        pytest.skip("takes user LoRAs or has no declared bundle")
    base = replace(
        WorkflowConfig(), dit_model_name=bundle.model, loras=[], width=1024, height=1024,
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
