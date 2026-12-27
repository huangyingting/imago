"""Visual-relay geometry and workflow integration tests."""

from __future__ import annotations

import inspect
from pathlib import Path

import pytest
import torch

from imago import depth_estimation, metadata, visual_relay, workflow
from imago.backends.krea2 import relay as krea2_relay
from imago.backends.krea2_contract import bundled_asset
from imago.workflow_config import WorkflowConfig
from imago.planning import resolve_execution_plan


@pytest.fixture
def dlss_upscale_order(monkeypatch):
    from imago import dlss5, upscale

    calls = []

    def enhance(image, **_kwargs):
        calls.append(("dlss5", image.shape))
        return image + 0.1

    def resize(_model, image, *_args, **_kwargs):
        calls.append(("upscale", image.shape))
        return image.repeat_interleave(2, 1).repeat_interleave(2, 2) * 0.5

    monkeypatch.setattr(dlss5, "enhance", enhance)
    monkeypatch.setattr(upscale, "upscale_to_resolution", resize)
    monkeypatch.setattr(workflow, "_cached_upscale_model", lambda *_args: object())
    return calls


def test_source_dimensions_preserve_aspect_ratio_and_model_alignment():
    assert krea2_relay.source_dimensions(2048, 2048) == (1024, 1024)
    assert krea2_relay.source_dimensions(2048, 1024) == (1024, 512)
    assert krea2_relay.source_dimensions(768, 1024) == (768, 1024)


def test_relay_presets_match_exact_prefixes_and_detect_custom_values():
    assert (
        visual_relay.matching_preset_id(
            visual_relay.DEFAULT_SOURCE_PREFIX,
            visual_relay.SOURCE_PRESETS,
        )
        == "editorial-caricature"
    )
    assert (
        visual_relay.matching_preset_id(
            "A custom intermediate.",
            visual_relay.SOURCE_PRESETS,
        )
        == "custom"
    )


def test_validate_depth_model_requires_the_complete_snapshot(tmp_path):
    model = tmp_path / "depth_anything" / "depth"
    model.mkdir(parents=True)
    for name in depth_estimation.DEPTH_MODEL_FILES:
        (model / name).touch()

    assert depth_estimation.validate_depth_model(str(tmp_path), "depth") == model

    (model / "model.safetensors").unlink()
    try:
        depth_estimation.validate_depth_model(str(tmp_path), "depth")
    except FileNotFoundError as exc:
        assert "model.safetensors" in str(exc)
    else:
        raise AssertionError("incomplete depth model was accepted")


@pytest.mark.parametrize("position", ["before-upscale", "final"])
def test_workflow_routes_visual_relay_through_normal_finish(monkeypatch, dlss_upscale_order, position):
    image = torch.full((1, 64, 64, 3), 0.75)
    source = torch.full((1, 32, 32, 3), 0.25)
    depth = torch.full((1, 32, 32, 3), 0.5)
    observed = {}
    real_run = krea2_relay.run

    def fake_run(_pipe, **kwargs):
        inspect.signature(real_run).bind(_pipe, **kwargs)
        observed.update(kwargs, models=_pipe.models)
        return krea2_relay.RelayResult(
            image=image,
            source=source,
            depth=depth,
            source_prompt="source prefix, one prompt",
            target_prompt="target prefix, one prompt",
            source_width=32,
            source_height=32,
        )

    monkeypatch.setattr(krea2_relay, "run", fake_run)
    monkeypatch.setattr(
        depth_estimation,
        "validate_depth_model",
        lambda *_args: Path("/models/depth"),
    )
    monkeypatch.setattr(
        workflow.loaders,
        "require_model",
        lambda category, *_args: f"/models/{category}.safetensors",
    )

    cfg = WorkflowConfig(prompt_adherence_strength=0.0, 
        prompt="one prompt",
        width=64,
        height=64,
        visual_relay_mode="fast",
        loras=[],
        run_seedvr2=False,
        run_blend=False,
        run_model_upscale=True,
        model_upscale_resolution=128,
        run_dlss5=True,
        dlss5_position=position,
        save=False,
        device="cpu",
    )
    output = workflow._run_workflow(
        cfg,
        inputs=(None, None, None),
    )

    assert observed["prompt"] == "one prompt"
    # Fast relay keeps no clean latent.
    assert observed["clean_reference_boost"] == 0.0
    # The isolated DiT declares its depth control; fast relay adds no identity adapter.
    assert observed["models"].depth_control == (Path("/models/controlnet.safetensors"), cfg.setting("visual_relay_depth_strength"))
    assert observed["models"].runtime_loras == ()
    assert output.rendered_prompt == "target prefix, one prompt"
    assert output.result.stages["relay_source"] is source
    assert output.result.stages["relay_depth"] is depth
    assert output.result.stages["base"] is image
    assert output.result.image.shape == (1, 128, 128, 3)
    if position == "before-upscale":
        assert dlss_upscale_order == [("dlss5", image.shape), ("upscale", image.shape)]
        expected = 0.425
    else:
        assert dlss_upscale_order == [("upscale", image.shape), ("dlss5", (1, 128, 128, 3))]
        expected = 0.475
    assert torch.allclose(output.result.image, torch.full_like(output.result.image, expected))


def test_manifest_records_both_relay_prompts_and_atomic_fidelity():
    cfg = WorkflowConfig(prompt_adherence_strength=0.0, 
        prompt="one unchanged prompt",
        visual_relay_mode="fidelity",
        loras=[("character.safetensors", 0.75)],
    )

    manifest = metadata.build_generation_manifest(
        cfg,
        cfg.resolve_effective_prompt(),
        2048,
        2048,
        rendered_prompt=(
            f"{cfg.visual_relay_target_prefix} {cfg.resolve_effective_prompt()}"
        ),
        execution_plan=resolve_execution_plan(cfg),
    )
    relay = manifest["base"]["visual_relay"]

    assert relay["mode"] == "fidelity"
    assert manifest["base"]["krea2"]["visual_relay"]["identity_adapter"] == {
        "name": "_internal/krea2/conradlocke-identity-edit__v2.0.0.safetensors",
        "strength": 1.0,
    }
    assert relay["clean_latent"] is True
    assert relay["source_preset"] == "editorial-caricature"
    assert relay["source_prefix"] == visual_relay.DEFAULT_SOURCE_PREFIX
    assert relay["target_preset"] == "cinematic-photo"
    assert relay["target_prefix"] == visual_relay.DEFAULT_TARGET_PREFIX
    assert relay["source_prompt"].endswith("one unchanged prompt")
    assert relay["target_prompt"].endswith("one unchanged prompt")
    assert manifest["models"]["loras"] == [
        {
            "name": "character.safetensors",
            "strength": 0.75,
            "triggers": [],
        }
    ]


@pytest.mark.parametrize("position", ["before-upscale", "final"])
def test_workflow_uses_uploaded_image_directly_for_structure_control(
    monkeypatch, dlss_upscale_order, position,
):
    source = torch.full((1, 32, 48, 3), 0.25)
    depth = torch.full((1, 32, 48, 3), 0.5)
    image = torch.full((1, 64, 64, 3), 0.75)
    observed = {}
    real_run_from_image = krea2_relay.run_from_image

    def fake_run_from_image(_pipe, **kwargs):
        inspect.signature(real_run_from_image).bind(_pipe, **kwargs)
        observed.update(kwargs, models=_pipe.models)
        return krea2_relay.StructureControlResult(
            image=image,
            source=kwargs["source"],
            control=depth,
        )

    monkeypatch.setattr(krea2_relay, "run_from_image", fake_run_from_image)
    monkeypatch.setattr(
        depth_estimation,
        "validate_depth_model",
        lambda *_args: Path("/models/depth"),
    )
    monkeypatch.setattr(
        workflow.loaders,
        "require_model",
        lambda category, *_args: f"/models/{category}.safetensors",
    )

    cfg = WorkflowConfig(
        prompt="turn this pose into a bronze sculpture",
        width=64,
        height=64,
        loras=[],
        run_seedvr2=False,
        run_blend=False,
        run_model_upscale=True,
        model_upscale_resolution=128,
        run_dlss5=True,
        dlss5_position=position,
        save=False,
        device="cpu",
    ).with_references(
        "structure", (("structure", "/state/reference.png", "ref"),),
        strength=0.8, variant="fidelity",
    )
    output = workflow._run_workflow(
        cfg,
        inputs=(("structure", "ref", workflow.LoadedInput(source, {"sha256": "source-hash"})),),
    )

    assert observed["source"] is source
    # The upload's content key lets its grounding and clean latent be remembered.
    assert observed["source_key"] == "source-hash"
    assert observed["prompt"] == cfg.prompt
    assert observed["models"].depth_control == (Path("/models/controlnet.safetensors"), 0.8)
    assert observed["models"].runtime_loras == (
        (krea2_relay.IDENTITY_ADAPTER, Path("/models/loras.safetensors"), 1.0),
    )
    assert observed["clean_reference_boost"] == 0.5
    assert observed["clean_reference_longest_side"] == 1024
    assert output.rendered_prompt == cfg.prompt
    assert output.result.stages["control_source"] is source
    assert output.result.stages["control_depth"] is depth
    assert output.result.stages["base"] is image
    assert output.result.image.shape == (1, 128, 128, 3)
    if position == "before-upscale":
        assert dlss_upscale_order == [("dlss5", image.shape), ("upscale", image.shape)]
        expected = 0.425
    else:
        assert dlss_upscale_order == [("upscale", image.shape), ("dlss5", (1, 128, 128, 3))]
        expected = 0.475
    assert torch.allclose(output.result.image, torch.full_like(output.result.image, expected))


def test_manifest_records_structure_input_and_pinned_depth_models(tmp_path):
    reference = tmp_path / "reference.png"
    reference.write_bytes(b"normalized reference pixels")
    cfg = WorkflowConfig(prompt="a bronze sculpture").with_references(
        "structure", (("structure", str(reference), ""),), strength=0.75, variant="fidelity",
    )

    manifest = metadata.build_generation_manifest(
        cfg,
        cfg.resolve_effective_prompt(),
        1024,
        1024,
        execution_plan=resolve_execution_plan(cfg),
    )
    references = manifest["base"]["references"]
    control = manifest["base"]["krea2"]["structure_control"]

    assert references["mode"] == "structure"
    assert references["variant"] == "fidelity"
    assert references["strength"] == 0.75
    assert references["images"]["structure"]["sha256"]
    assert control["type"] == "depth"
    assert control["control_model"] == bundled_asset("depth_control")
    assert control["depth_model"] == bundled_asset("depth_estimator")
    assert control["identity_adapter"] == {
        "name": "_internal/krea2/conradlocke-identity-edit__v2.0.0.safetensors",
        "strength": 1.0,
    }
    assert control["clean_latent"] is True
    assert control["clean_reference_boost"] == 0.5


@pytest.mark.parametrize(("variant", "clean"), [("fast", False), ("fidelity", True)])
def test_structure_variants_and_relay_modes_declare_their_clean_latent(variant, clean):
    from imago.backends.krea2_contract import uses_clean_latent

    structure = WorkflowConfig().with_references(
        "structure", (("structure", "/state/reference.png", "ref"),), variant=variant,
    )
    assert uses_clean_latent(structure) is clean
    assert uses_clean_latent(WorkflowConfig(visual_relay_mode=variant)) is clean
    assert not uses_clean_latent(WorkflowConfig())


def test_depth_controlled_dit_is_its_own_component(tmp_path):
    """The DiT the depth-controlled strategies install their control on is a
    different component per control setting, never the plain DiT."""
    from imago.backends.krea2.pipeline import _components
    from model_fixtures import krea2_models

    control = tmp_path / "controlnet" / "control.safetensors"
    control.parent.mkdir()
    control.write_bytes(b"control")
    plain = _components("krea2", krea2_models(tmp_path, compile_blocks=False, optimize_dit=False))["dit"]
    controlled = [
        _components("krea2", krea2_models(
            tmp_path, compile_blocks=False, optimize_dit=False,
            depth_control=(control, strength),
        ))["dit"]
        for strength in (0.8, 1.0)
    ]
    assert plain != controlled[0] != controlled[1]
    assert control in controlled[0].assets


def test_install_depth_control_and_apply_lora_support_quantized_linears(tmp_path):
    from safetensors.torch import save_file
    from torch import nn

    from imago.backends.krea2.loading import lora_target
    from imago.lora import LoraFile, apply_lora

    class FakeQuantLinear(nn.Module):
        def __init__(self, in_f: int, out_f: int, input_dtype: torch.dtype):
            super().__init__()
            self.in_features = in_f
            self.out_features = out_f
            self.input_dtype = input_dtype
            self.register_buffer("qweight", torch.zeros(out_f, in_f, dtype=torch.int8))
            self.adapters = nn.ModuleList()

        def add_adapter(self, adapter: nn.Module) -> None:
            self.adapters.append(adapter)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros(*x.shape[:-1], self.out_features, dtype=self.input_dtype, device=x.device)
            for adapter in self.adapters:
                out = out + adapter(x)
            return out

    class FakeBlock(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.attn = nn.Module()
            for name in ("wq", "wk", "wv", "wo", "gate"):
                setattr(self.attn, name, FakeQuantLinear(dim, dim, torch.bfloat16))
            self.mlp = nn.Module()
            for name in ("gate", "up", "down"):
                setattr(self.mlp, name, FakeQuantLinear(dim, dim, torch.bfloat16))

    class FakeDiT(nn.Module):
        def __init__(self, dim: int = 8):
            super().__init__()
            self.first = nn.Linear(4, dim)
            self.blocks = nn.ModuleList([FakeBlock(dim)])

    model = FakeDiT(dim=8)
    lora = {
        "diffusion_model.blocks.0.attn.wq.lora_A.weight": torch.ones(2, 8),
        "diffusion_model.blocks.0.attn.wq.lora_B.weight": torch.ones(8, 2),
    }
    assert apply_lora(model, LoraFile(lora), 0.5, lora_target) == 1
    assert len(model.blocks[0].attn.wq.adapters) == 1

    control_tensors = {"first.weight": torch.ones(8, 8)}
    for suffix in krea2_relay.CONTROL_TARGETS:
        control_tensors[f"blocks.0.{suffix}.A"] = torch.ones(2, 8)
        control_tensors[f"blocks.0.{suffix}.B"] = torch.ones(8, 2)
    control_path = tmp_path / "depth_ctrl.safetensors"
    save_file(control_tensors, control_path)

    proj = krea2_relay.install_depth_control(model, str(control_path), 0.75)
    assert proj.shape == (8, 4)
    assert proj.dtype == model.first.weight.dtype

    x = torch.ones(1, 3, 8, dtype=torch.bfloat16)
    out = model.blocks[0].attn.wq(x)
    assert out.shape == (1, 3, 8)
    assert out.dtype == torch.bfloat16
    assert torch.isfinite(out).all() and out.abs().sum() > 0


def test_gated_depth_control_leaves_a_closed_pass_untouched(tmp_path):
    """The relay's source pass runs the DiT with the depth control installed
    but its gate closed; that must equal the plain DiT exactly."""
    from safetensors.torch import save_file
    from torch import nn

    class Block(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.attn, self.mlp = nn.Module(), nn.Module()
            for name in ("wq", "wk", "wv", "wo", "gate"):
                setattr(self.attn, name, nn.Linear(dim, dim, bias=False))
            for name in ("gate", "up", "down"):
                setattr(self.mlp, name, nn.Linear(dim, dim, bias=False))

    class DiT(nn.Module):
        def __init__(self, dim: int = 8):
            super().__init__()
            self.first = nn.Linear(4, dim)
            self.blocks = nn.ModuleList([Block(dim)])

    torch.manual_seed(3)
    model = DiT()
    x = torch.randn(2, 8)
    plain = {suffix: model.get_submodule(f"blocks.0.{suffix}")(x) for suffix in krea2_relay.CONTROL_TARGETS}
    tensors = {"first.weight": torch.randn(8, 8)}
    for suffix in krea2_relay.CONTROL_TARGETS:
        tensors[f"blocks.0.{suffix}.A"] = torch.randn(2, 8)
        tensors[f"blocks.0.{suffix}.B"] = torch.randn(8, 2)
    path = tmp_path / "control.safetensors"
    save_file(tensors, path)
    gate = torch.zeros(())
    krea2_relay.install_depth_control(model, str(path), 0.5, gate)
    for suffix in krea2_relay.CONTROL_TARGETS:
        layer = model.get_submodule(f"blocks.0.{suffix}")
        assert torch.equal(layer(x), plain[suffix])
        gate.fill_(1.0)
        update = 0.5 * (x @ tensors[f"blocks.0.{suffix}.A"].T @ tensors[f"blocks.0.{suffix}.B"].T)
        torch.testing.assert_close(layer(x), plain[suffix] + update)
        gate.zero_()


def test_controlled_target_hands_the_pipeline_a_denoiser_factory_it_can_call(monkeypatch, tmp_path):
    """The relay's denoiser factory takes what Krea2Pipeline._run_sample
    passes it (the item index, its latent and the schedule), so a
    controlled render runs."""
    from types import SimpleNamespace

    import torch

    from imago.backends.krea2 import relay as krea2_relay

    called = []
    monkeypatch.setattr(krea2_relay, "estimate_depth", lambda source, _model, _device: source)
    monkeypatch.setattr(krea2_relay.edit, "fit_reference_pixels", lambda pixels, *_args, **_kwargs: pixels)
    monkeypatch.setattr(krea2_relay, "_control_forward", lambda *_args: torch.zeros(1))
    monkeypatch.setattr(krea2_relay, "_prepare_control", lambda *_args: None)

    def run_sample(make_denoiser, latent, **_kwargs):
        denoise = make_denoiser(0, latent, torch.tensor([1.0, 0.0]))
        called.append(denoise(latent, torch.tensor(1.0)))
        return latent

    opened = []

    def prepare_context(cond, *_args, open_gates):
        opened.append(open_gates)
        return cond

    pipe = SimpleNamespace(
        device="cpu", dtype=torch.float32,
        _runtime_adapter_gates={krea2_relay.DEPTH_CONTROL_ADAPTER: torch.zeros(()), krea2_relay.IDENTITY_ADAPTER: torch.zeros(())},
        dit=SimpleNamespace(depth_control_projection=None),
        encode_grounded=lambda *_args, **_kwargs: torch.zeros(1, 2, 8),
        empty_latent=lambda width, height: torch.zeros(1, 16, height // 8, width // 8),
        encode_vae=lambda pixels: pixels,
        _prepare_context=prepare_context,
        _run_sample=run_sample,
        decode_vae=lambda samples, degrid=True: samples,
    )
    krea2_relay._run_controlled_target(
        pipe, source=torch.zeros(1, 64, 64, 3), target_prompt="p", width=64, height=64, seed=1, steps=2,
        sampler="euler", scheduler="simple", grounding_px=0, grounding_system_prompt="", depth_model=tmp_path,
        clean_reference_boost=0.0, clean_reference_longest_side=512, progress=lambda _message: None,
    )
    assert len(called) == 1
    # The controlled pass prepares its context with the adapters it opens on
    # every step: the identity adapter's text-fusion weights act on it.
    assert opened == [frozenset({krea2_relay.DEPTH_CONTROL_ADAPTER, krea2_relay.IDENTITY_ADAPTER})]
