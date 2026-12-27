"""Unit tests for image geometry, stages, and output."""

from __future__ import annotations

from types import SimpleNamespace

from pathlib import Path

import pytest
import torch

from imago import (
    blend,
    color_match,
    image_output,
    metadata,
    resolution,
)
from imago.planning import resolve_execution_plan
from imago.storage import outputs


# --- resolution ---------------------------------------------------------------------

def test_resolve_dimensions_matches_workflow():
    """The workflow's widgets (1:1, 1.5 MP, /32) must give 1248x1248."""
    assert resolution.resolve_dimensions("1:1 (Square)", 1.5, 32) == (
        1248,
        1248,
    )


@pytest.mark.parametrize("ratio", sorted(resolution.ASPECT_RATIOS))
def test_resolve_dimensions_is_multiple_of(ratio):
    w, h = resolution.resolve_dimensions(ratio, 1.5, 32)
    assert w % 32 == 0 and h % 32 == 0
    # ~1.5 megapixels, allowing for the rounding to a multiple of 32
    assert 1.3 < (w * h) / (1024 * 1024) < 1.7


def test_resolve_dimensions_orientation():
    w, h = resolution.resolve_dimensions("16:9 (Widescreen)", 1.5, 32)
    assert w > h
    pw, ph = resolution.resolve_dimensions(
        "9:16 (Portrait Widescreen)",
        1.5,
        32,
    )
    assert (pw, ph) == (h, w)


# --- image blend --------------------------------------------------------------------

def _img(value: float, size: int = 8) -> torch.Tensor:
    return torch.full((1, size, size, 3), value)


def test_image_blend_normal_is_a_lerp():
    out = blend.image_blend(_img(0.0), _img(1.0), 0.4, "normal")
    assert torch.allclose(out, _img(0.4))


def test_image_blend_factor_extremes():
    a, b = _img(0.2), _img(0.9)
    assert torch.allclose(blend.image_blend(a, b, 0.0), a)
    assert torch.allclose(blend.image_blend(a, b, 1.0), b)


def test_image_blend_multiply_and_screen():
    a, b = _img(0.5), _img(0.5)
    assert torch.allclose(blend.image_blend(a, b, 1.0, "multiply"), _img(0.25))
    assert torch.allclose(blend.image_blend(a, b, 1.0, "screen"), _img(0.75))


def test_image_blend_resizes_mismatched_input():
    out = blend.image_blend(_img(0.0, 16), _img(1.0, 8), 0.5)
    assert out.shape == (1, 16, 16, 3)


def test_image_blend_rejects_unknown_mode():
    with pytest.raises(ValueError):
        blend.image_blend(_img(0.0), _img(1.0), 0.5, "does_not_exist")


def test_upscale_and_blend_is_a_standalone_stage(monkeypatch):
    monkeypatch.setattr(
        blend,
        "upscale_with_model",
        lambda _model, image, *, device, output_size: image.repeat_interleave(2, 1).repeat_interleave(2, 2),
    )
    source = _img(0.8, 8)
    primary = _img(0.2, 16)
    out = blend.upscale_and_blend(object(), source, primary, 0.5)
    assert torch.allclose(out, _img(0.5, 16))


def test_upscale_and_blend_refines_resized_reference(monkeypatch):
    upscaler = object()
    refiner = SimpleNamespace(scale=1)

    def fake_upscale(model, image, *, device, output_size=None):
        if model is upscaler:
            assert output_size == (16, 16)
            return _img(0.8, 16)
        assert model is refiner
        assert image.shape == (1, 16, 16, 3)
        return _img(1.0, 16)

    monkeypatch.setattr(blend, "upscale_with_model", fake_upscale)
    out = blend.upscale_and_blend(
        upscaler, _img(0.8, 8), _img(0.2, 16), 0.5, refiner_model=refiner
    )
    assert torch.allclose(out, _img(0.6, 16))


def test_upscale_and_blend_rejects_non_1x_refiner(monkeypatch):
    monkeypatch.setattr(
        blend, "upscale_with_model", lambda _model, image, **_options: image
    )
    with pytest.raises(ValueError, match="must have a 1x scale"):
        blend.upscale_and_blend(
            object(), _img(0.8), _img(0.2), refiner_model=SimpleNamespace(scale=2)
        )


# --- color match --------------------------------------------------------------------

def test_color_match_strength_zero_is_identity():
    target = torch.rand(1, 16, 16, 3)
    out = color_match.color_match(
        torch.rand(1, 16, 16, 3), target, "hm-mkl-hm", 0.0
    )
    assert out is target


def test_color_match_shifts_towards_reference():
    torch.manual_seed(0)
    target = torch.rand(1, 32, 32, 3) * 0.3            # dark image
    reference = torch.rand(1, 32, 32, 3) * 0.3 + 0.6   # bright image
    out = color_match.color_match(reference, target, "mkl", 1.0)
    assert out.shape == target.shape
    assert out.dtype == torch.float32
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0
    assert float(out.mean()) > float(target.mean())


def test_color_match_strength_interpolates():
    torch.manual_seed(0)
    target = torch.rand(1, 32, 32, 3) * 0.3
    reference = torch.rand(1, 32, 32, 3) * 0.3 + 0.6
    full = color_match.color_match(reference, target, "mkl", 1.0)
    partial = color_match.color_match(reference, target, "mkl", 0.22)
    expected = (target + 0.22 * (full - target)).clamp(0, 1)
    assert torch.allclose(partial, expected, atol=2e-3)


def test_color_match_batch_matches_independent_images():
    torch.manual_seed(1)
    target = torch.rand(4, 24, 24, 3) * 0.3
    reference = torch.rand(4, 24, 24, 3) * 0.3 + 0.6
    batched = color_match.color_match(reference, target, "mkl", 0.22)
    independent = torch.cat([
        color_match.color_match(reference[i:i + 1], target[i:i + 1], "mkl", 0.22)
        for i in range(4)
    ])
    assert torch.equal(batched, independent)


def test_color_match_shares_one_reference_and_keeps_thin_images():
    from color_matcher import ColorMatcher

    torch.manual_seed(3)
    target = torch.rand(3, 1, 40, 3) * 0.3  # a one-row image must not be squeezed
    reference = torch.rand(1, 1, 40, 3) * 0.3 + 0.6
    out = color_match.color_match(reference, target, "mkl", 1.0)
    assert out.shape == target.shape
    for i in range(3):
        expected = torch.from_numpy(
            ColorMatcher().transfer(src=target[i].numpy(), ref=reference[0].numpy(), method="mkl")
        )
        expected = expected.real if expected.is_complex() else expected
        assert torch.equal(out[i], expected.to(torch.float32).clamp_(0, 1))


def test_color_match_rejects_a_reference_batch_of_another_size():
    with pytest.raises(ValueError, match="one reference or one per image"):
        color_match.color_match(torch.rand(2, 8, 8, 3), torch.rand(3, 8, 8, 3), "mkl")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_color_match_returns_on_the_input_device():
    target = torch.rand(1, 8, 8, 3, device="cuda")
    assert color_match.color_match(torch.rand(1, 8, 8, 3), target, "mkl").device == target.device


def test_color_match_does_not_hide_transfer_failures(monkeypatch):
    from color_matcher import ColorMatcher

    def fail(*_args, **_kwargs):
        raise RuntimeError("transfer failed")

    monkeypatch.setattr(ColorMatcher, "transfer", fail)
    with pytest.raises(RuntimeError, match="transfer failed"):
        color_match.color_match(_img(0.8), _img(0.2), "mkl")


@pytest.mark.parametrize("method", color_match.METHODS)
def test_color_match_supports_all_documented_methods(method):
    torch.manual_seed(2)
    target = torch.rand(1, 16, 16, 3)
    reference = torch.rand(1, 16, 16, 3)
    out = color_match.color_match(reference, target, method, 0.5)
    assert out.shape == target.shape
    assert 0.0 <= float(out.min()) and float(out.max()) <= 1.0


# --- image output -------------------------------------------------------------------

def _save(image, output_dir, *args, **kwargs) -> list[str]:
    """Save through ``image_output`` and return the files of the saved keys."""
    keys = image_output.save_image_batch(image, str(output_dir), *args, **kwargs)
    root = outputs.target(output_dir)[0].root
    return [str(root / key) for key in keys]


def test_save_image_tokens_and_batch(tmp_path):
    image = torch.rand(2, 8, 16, 3)
    keys = image_output.save_image_batch(
        image,
        str(tmp_path),
        "%width-%height-%counter",
        subdir="renders",
        extension="png",
    )
    # An unbound output directory is keyed below its parent.
    assert keys == [
        f"{tmp_path.name}/renders/16-8-0_00.png",   # batch index suffix
        f"{tmp_path.name}/renders/16-8-0_01.png",
    ]


def test_batch_images_record_their_own_seeds(tmp_path):
    """Batch item i was rendered from seed + i, so its parameters and manifest
    must name that seed for the image to be reproducible on its own."""
    import json

    from PIL import Image

    manifest = {
        "base": {"seed": 100, "steps": 8},
        "stages": {"tiled_redraw": {"enabled": True, "seed": 7}},
    }
    paths = _save(
        torch.rand(3, 8, 8, 3),
        tmp_path,
        "batch",
        extension="png",
        metadata=[f"Seed: {100 + index}" for index in range(3)],
        generation_manifest=manifest,
    )
    for index, path in enumerate(paths):
        with Image.open(path) as image:
            assert image.info["parameters"] == f"Seed: {100 + index}"
            recorded = json.loads(image.info[metadata.PNG_KEY])
        assert recorded["base"]["seed"] == 100 + index
        assert recorded["stages"]["tiled_redraw"]["seed"] == 7 + index
        assert recorded["image"]["batch_index"] == index
    assert manifest["base"]["seed"] == 100  # the shared run manifest is untouched


def test_save_image_resolves_hostname_subdirectory(tmp_path, monkeypatch):
    monkeypatch.setattr(
        image_output.socket,
        "gethostname",
        lambda: "render-worker-01",
    )

    (key,) = image_output.save_image_batch(
        torch.rand(1, 8, 8, 3),
        str(tmp_path),
        "host-output",
        subdir="%hostname",
        extension="png",
    )

    assert key == f"{tmp_path.name}/render-worker-01/host-output.png"


def test_save_image_jpeg_with_metadata(tmp_path):
    from PIL import Image

    meta = image_output.build_a1111_parameters(
        "a prompt",
        "",
        8,
        "euler_ancestral",
        1.0,
        42,
        64,
        64,
        "model.safetensors",
    )
    (path,) = _save(
        torch.rand(1, 64, 64, 3),
        tmp_path,
        "meta",
        extension="jpg",
        quality=100,
        metadata=meta,
    )
    assert path.endswith(".jpg")
    with Image.open(path) as img:
        assert img.size == (64, 64)
        # piexif stores the A1111 parameter string as a UTF-16 UserComment
        assert "a prompt".encode("utf-16-be") in img.info.get("exif", b"")


def test_save_image_jpeg_truncates_oversized_prompt_metadata(tmp_path, caplog):
    import piexif
    import piexif.helper

    from imago.workflow_config import WorkflowConfig

    prompt = "highly detailed subject " * 1_000
    cfg = WorkflowConfig(prompt=prompt)
    manifest = metadata.build_generation_manifest(cfg, prompt, 64, 64, execution_plan=resolve_execution_plan(cfg))
    parameters = image_output.build_a1111_parameters(
        prompt, "", cfg.steps, cfg.sampler_name, cfg.cfg, cfg.seed,
        64, 64, cfg.dit_model_name,
    )

    (path,) = _save(
        torch.rand(1, 64, 64, 3),
        tmp_path,
        "large-metadata",
        extension="jpg",
        metadata=parameters,
        generation_manifest=manifest,
    )

    restored = metadata.read_generation_manifest(path)
    assert restored is not None
    assert restored["prompt"]["positive"].endswith(
        image_output._JPEG_PROMPT_TRUNCATION_SUFFIX
    )
    assert restored["prompt"]["user"].endswith(
        image_output._JPEG_PROMPT_TRUNCATION_SUFFIX
    )
    assert restored["image"]["metadata_truncated"] is True
    exif = piexif.load(path)
    assert len(exif["0th"][piexif.ImageIFD.ImageDescription]) < len(
        metadata.encode_manifest(manifest)
    )
    user_comment = piexif.helper.UserComment.load(
        exif["Exif"][piexif.ExifIFD.UserComment]
    )
    assert image_output._JPEG_PROMPT_TRUNCATION_SUFFIX in user_comment
    assert manifest["prompt"]["positive"] == prompt
    assert parameters.startswith(prompt)
    assert "truncated embedded prompt metadata" in caplog.text


def test_save_image_png_keeps_oversized_prompt_metadata(tmp_path):
    from PIL import Image
    from imago.workflow_config import WorkflowConfig

    prompt = "highly detailed subject " * 1_000
    cfg = WorkflowConfig(prompt=prompt)
    manifest = metadata.build_generation_manifest(cfg, prompt, 64, 64, execution_plan=resolve_execution_plan(cfg))
    parameters = image_output.build_a1111_parameters(
        prompt, "", cfg.steps, cfg.sampler_name, cfg.cfg, cfg.seed,
        64, 64, cfg.dit_model_name,
    )

    (path,) = _save(
        torch.rand(1, 16, 16, 3),
        tmp_path,
        "large-metadata",
        extension="png",
        metadata=parameters,
        generation_manifest=manifest,
    )

    with Image.open(path) as image:
        assert image.info["parameters"] == parameters
    restored = metadata.read_generation_manifest(path)
    assert restored is not None
    assert restored["prompt"]["positive"] == prompt
    assert "metadata_truncated" not in restored["image"]


@pytest.mark.parametrize("extension", ["jpg", "webp"])
def test_metadata_is_written_during_initial_encoding(tmp_path, monkeypatch, extension):
    import piexif
    from PIL import Image

    def reject_rewrite(*_args, **_kwargs):
        raise AssertionError("encoded image was rewritten for metadata")

    monkeypatch.setattr(piexif, "insert", reject_rewrite)
    (path,) = _save(
        torch.rand(1, 16, 16, 3), tmp_path, "embedded",
        extension=extension, metadata="cafe \u00e9",
    )
    with Image.open(path) as image:
        assert "cafe \u00e9".encode("utf-16-be") in image.info["exif"]


def test_save_image_is_atomic_and_leaves_no_temporary_file(tmp_path):
    (path,) = image_output.save_image_batch(
        torch.rand(1, 8, 8, 3), str(tmp_path), "atomic", extension="png"
    )
    assert path.endswith("atomic.png")
    assert [item.name for item in tmp_path.iterdir()] == ["atomic.png"]


def test_save_image_uses_fast_lossless_png_compression(tmp_path, monkeypatch):
    from PIL import Image

    options = {}
    original_save = Image.Image.save

    def capture_save(image, file, *args, **kwargs):
        options.update(kwargs)
        return original_save(image, file, *args, **kwargs)

    monkeypatch.setattr(Image.Image, "save", capture_save)

    image_output.save_image_batch(
        torch.rand(1, 8, 8, 3),
        str(tmp_path),
        "fast-png",
        extension="png",
    )

    assert options["compress_level"] == 1
    assert "optimize" not in options


def test_save_image_rejects_a_subdirectory_outside_output_root(tmp_path):
    with pytest.raises(ValueError, match="escapes its output root"):
        image_output.save_image_batch(
            torch.rand(1, 8, 8, 3), str(tmp_path), "escape",
            subdir="../outside", extension="png",
        )


@pytest.mark.parametrize("extension", ["png", "jpg", "webp"])
def test_generation_manifest_round_trips_in_every_output_format(tmp_path, extension):
    from model_fixtures import write_krea2_checkpoint

    from imago.workflow_config import WorkflowConfig

    private_model = tmp_path / "private" / "models" / "krea2.safetensors"
    write_krea2_checkpoint(private_model)
    cfg = WorkflowConfig(prompt_adherence_strength=0.0, 
        config_schema=3,
        pipeline_profile="balanced",
        profile_revision=1,
        prompt="portable prompt",
        prompt_theme="future city",
        prompt_index=7,
        prompt_seed=108,
        theme_system_prompt="Use a compact cinematic style.",
        dit_model_name=str(private_model),
        loras=[("style-a.safetensors", 0.4), ("style-b.safetensors", 0.7)],
        batch_size=2,
        seed=101,
        scheduler="simple",
        tiled_redraw_seed=202,
        color_match_method="mkl",
        blend_factor=0.3,
        extension=extension,
    )
    manifest = metadata.build_generation_manifest(cfg, cfg.prompt, 640, 384, execution_plan=resolve_execution_plan(cfg))
    assert str(private_model.parent) not in metadata.encode_manifest(manifest)
    assert "model_root" not in metadata.encode_manifest(manifest)
    parameters = image_output.build_a1111_parameters(
        cfg.prompt, "", cfg.steps, cfg.sampler_name, cfg.cfg, cfg.seed,
        640, 384, cfg.dit_model_name,
    )
    paths = _save(
        torch.rand(2, 12, 20, 3),
        tmp_path,
        f"manifest-{extension}",
        extension=extension,
        metadata=parameters,
        generation_manifest=manifest,
        image_stage="seedvr2",
    )

    for index, path in enumerate(paths):
        restored = metadata.read_generation_manifest(path)
        assert restored is not None
        assert restored["schema_version"] == 20
        assert restored["profile"] == {
            "config_schema": 3,
            "name": "balanced",
            "revision": 1,
            "enhancement_preset": "seedvr2-blend",
            "enhancement_revision": 1,
        }
        assert (
            restored["prompt"]["expansion"]["system_prompt"]
            == "Use a compact cinematic style."
        )
        assert restored["prompt"]["expansion"]["system_prompt_source"] is None
        assert restored["prompt"]["positive"] == "portable prompt"
        assert restored["prompt"]["user"] == "portable prompt"
        assert restored["prompt"]["expansion"]["theme"] == "future city"
        assert restored["prompt"]["expansion"]["index"] == 7
        assert restored["prompt"]["expansion"]["seed"] == 108
        assert restored["models"]["diffusion"] == "krea2.safetensors"
        assert restored["models"]["loras"][1] == {
            "name": "style-b.safetensors",
            "strength": 0.7,
            "triggers": [],
        }
        # Batch item i was rendered from seed + i (see sampling.item_seed).
        assert restored["base"]["seed"] == 101 + index
        assert restored["base"]["scheduler"] == "simple"
        assert restored["base"]["seed_variance"]["enabled"] is False
        assert restored["base"]["prompt_adherence"]["enabled"] is False
        assert restored["stages"]["tiled_redraw"]["seed"] == 202 + index
        assert restored["stages"]["color_match"]["method"] == "mkl"
        assert restored["stages"]["blend"]["factor"] == 0.3
        assert restored["stages"]["final_cleanup"] == {
            "enabled": False,
            "strength": 0.4,
            "color_space": "cielab-d65",
            "filter": "edge-aware-bilateral",
        }
        assert restored["stages"]["restoration"] == {
            "mode": "off",
            "strength": 1.0,
            "model": None,
        }
        assert restored["stages"]["tonal_balance"] == {
            "enabled": False,
            "black_percentile": 0.5,
            "white_percentile": 99.5,
            "neutral_strength": 1.0,
            "color_space": "cielab-d65",
        }
        assert restored["image"] == {
            "stage": "seedvr2",
            "batch_index": index,
            "width": 20,
            "height": 12,
            "format": extension,
        }
        if extension != "png":
            import piexif
            import piexif.helper

            exif = piexif.load(path)
            user_comment = exif["Exif"][piexif.ExifIFD.UserComment]
            assert piexif.helper.UserComment.load(user_comment) == parameters


def test_generation_manifest_identifies_edit_inputs_without_local_paths(tmp_path):
    from imago.workflow_config import WorkflowConfig

    source = tmp_path / "private" / "reference.png"
    source.parent.mkdir()
    source.write_bytes(b"reference pixels")
    cfg = WorkflowConfig(
        prompt="edit instruction",
        loras=[],
        width=512,
        height=512,
    ).with_references("identity", (("subject", str(source), ""),))

    manifest = metadata.build_generation_manifest(cfg, cfg.prompt, 512, 512, execution_plan=resolve_execution_plan(cfg))
    encoded = metadata.encode_manifest(manifest)

    assert str(source.parent) not in encoded
    assert manifest["base"]["references"] == {
        "mode": "identity",
        "task": "edit",
        "label": "Identity Edit",
        "images": {
            "subject": {
                "name": "reference.png",
                "sha256": (
                    "d67d33dcda6257789075099e71dcada6fd9de719ff92805afa"
                    "dd9a575cd789cd"
                ),
            },
        },
    }
    identity = manifest["base"]["krea2"]["identity"]
    assert identity["prompt_prefix"] == (
        "Use only the reference person's facial identity "
        "for the main female character"
    )
    assert identity["adapter"] == {
        "name": "_internal/krea2/conradlocke-identity-edit__v2.0.0.safetensors",
        "strength": 1.0,
    }
    # The identity adapter is the mode's, not one of the user's LoRAs.
    assert manifest["models"]["loras"] == []


def test_generation_manifest_records_style_reference_provenance(tmp_path):
    from imago.workflow_config import WorkflowConfig

    first = tmp_path / "first.png"
    second = tmp_path / "second.png"
    first.write_bytes(b"first-reference")
    second.write_bytes(b"second-reference")
    cfg = WorkflowConfig(
        prompt="editorial portrait",
        loras=[],
    ).with_references(
        "style", (("style", first, "first-id"), ("style", second, "second-id")),
    )
    reference_ids = {
        "style-1": {
            "id": "first-id",
            "name": "first.png",
            "sha256": "first-hash",
        },
        "style-2": {
            "id": "second-id",
            "name": "second.png",
            "sha256": "second-hash",
        },
    }

    manifest = metadata.build_generation_manifest(
        cfg,
        cfg.prompt,
        1_024,
        1_024,
        reference_ids=reference_ids,
        execution_plan=resolve_execution_plan(cfg),
    )

    assert manifest["base"]["references"] == {
        "mode": "style",
        "task": "style_reference",
        "label": "Style Reference",
        "images": reference_ids,
    }
    assert manifest["base"]["krea2"]["style_reference"] == {
        "protocol": "ostris-krea2-style-reference",
        "adapter": {
            "name": (
                "_internal/krea2/"
                "ostris-krea2-style-reference__v1.0.0.safetensors"
            ),
            "strength": 1.0,
        },
    }
    assert str(tmp_path) not in metadata.encode_manifest(manifest)


def test_generation_manifest_records_raw_and_effective_lora_prompts():
    from imago.workflow_config import LoraTriggerBucket, WorkflowConfig, assemble_effective_prompt

    cfg = WorkflowConfig(
        prompt="  an untouched user phrase, alpha  ",
        loras=[
            ("first.safetensors", 0.4),
            ("second.safetensors", 0.7),
        ],
        lora_trigger_buckets=(
            LoraTriggerBucket("first.safetensors", ("alpha", "shared")),
            LoraTriggerBucket("second.safetensors", ("shared", "beta")),
        ),
    )
    effective = assemble_effective_prompt(
        cfg.resolve_user_prompt(),
        cfg.resolve_lora_trigger_buckets(),
    )

    manifest = metadata.build_generation_manifest(cfg, effective, 512, 512, execution_plan=resolve_execution_plan(cfg))

    assert manifest["prompt"]["positive"] == (
        "alpha, shared, beta, an untouched user phrase, alpha"
    )
    assert manifest["prompt"]["user"] == "an untouched user phrase, alpha"
    assert manifest["models"]["loras"] == [
        {
            "name": "first.safetensors",
            "strength": 0.4,
            "triggers": ["alpha", "shared"],
        },
        {
            "name": "second.safetensors",
            "strength": 0.7,
            "triggers": ["shared", "beta"],
        },
    ]


def test_png_keeps_a1111_parameters_alongside_generation_manifest(tmp_path):
    from PIL import Image
    from imago.workflow_config import WorkflowConfig

    cfg = WorkflowConfig(prompt="a prompt")
    (path,) = _save(
        torch.rand(1, 8, 8, 3),
        tmp_path,
        "metadata",
        extension="png",
        metadata="A1111 parameters",
        generation_manifest=metadata.build_generation_manifest(cfg, cfg.prompt, 8, 8, execution_plan=resolve_execution_plan(cfg)),
    )
    with Image.open(path) as image:
        assert image.info["parameters"] == "A1111 parameters"
        assert metadata.PNG_KEY in image.info


def test_manifest_reader_returns_none_for_an_unrelated_image(tmp_path):
    (path,) = _save(
        torch.rand(1, 8, 8, 3), tmp_path, "plain", extension="png"
    )
    assert metadata.read_generation_manifest(path) is None


def test_a1111_parameters_format():
    meta = image_output.build_a1111_parameters(
        "pos",
        "neg",
        8,
        "euler_ancestral",
        1.0,
        7,
        1248,
        1248,
        "m.safetensors",
    )
    assert meta.startswith("pos")
    assert "Negative prompt: neg" in meta
    assert "Steps: 8" in meta
    assert "Seed: 7" in meta
    assert "Size: 1248x1248" in meta


# --- workflow-level wiring ----------------------------------------------------------

def test_workflow_defaults_match_the_json():
    from imago.workflow_config import WorkflowConfig

    cfg = WorkflowConfig()
    assert cfg.resolve_size() == (2048, 2048)
    assert cfg.seed == 1099257494857840
    assert cfg.steps == 8 and cfg.cfg == 1.0
    assert cfg.sampler_name == "er_sde" and cfg.scheduler == "beta"
    # LoRAs belong to the model a profile or config selects.
    assert cfg.resolve_loras() == []
    assert cfg.tiled_redraw_upscale_by == 2.0 and cfg.tiled_redraw_seed == 82616517812345
    assert (
        cfg.tiled_redraw_denoise == pytest.approx(0.1)
        and cfg.tiled_redraw_traversal == "checkerboard"
    )
    assert cfg.color_match_method == "hm-mkl-hm"
    assert cfg.color_match_strength == pytest.approx(0.22)
    assert not cfg.run_color_match
    assert cfg.blend_factor == pytest.approx(0.4)
    assert cfg.blend_upscale_model_name == "4x-UltraSharpV2_Lite.pth"
    assert cfg.blend_refiner_model_name is None
    assert cfg.seedvr2.resolution == 4096 and cfg.seedvr2.max_resolution == 4096
    assert cfg.seedvr2.seed == 1234567892
    assert cfg.seedvr2.color_correction == "lab"


def test_resolve_dimensions_accepts_short_aspect_ratio():
    assert resolution.resolve_dimensions(
        "16:9",
        1.5,
        32,
    ) == resolution.resolve_dimensions(
        "16:9 (Widescreen)",
        1.5,
        32,
    )


def test_config_parses_workflow_defaults(tmp_path):
    from imago.cli_options import config_from_args, parse_args

    cfg = config_from_args(parse_args([]))
    assert cfg.resolve_size() == (2048, 2048)
    assert not cfg.run_tiled_redraw
    assert cfg.run_seedvr2 and cfg.run_blend and cfg.save

    file = tmp_path / "settings.toml"
    file.write_text(
        "config-schema = 6\n"
        'pipeline-profile = "balanced"\n'
        "profile-revision = 1\n"
        "save = false\n"
        "\n[pipeline-overrides]\n"
        "width = 512\n"
        "height = 512\n"
        "run-tiled-redraw = false\n"
        "run-seedvr2 = false\n"
        "run-blend = false\n"
        "seedvr2-resolution = 1024\n"
    )
    cfg = config_from_args(parse_args(["--config", str(file)]))
    assert cfg.resolve_size() == (512, 512)
    assert not cfg.run_tiled_redraw and not cfg.run_seedvr2 and not cfg.save
    assert cfg.seedvr2.resolution == 1024


def test_config_dtype_choice(tmp_path):
    from imago.cli_options import config_from_args, parse_args

    file = tmp_path / "settings.toml"
    file.write_text(
        "config-schema = 6\n"
        'pipeline-profile = "balanced"\n'
        "profile-revision = 1\n"
        'dtype = "float32"\n'
    )
    cfg = config_from_args(parse_args(["--config", str(file)]))
    assert cfg.dtype is torch.float32
