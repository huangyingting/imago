from pathlib import Path

import pytest
import torch
from safetensors import safe_open

from imago import image_ops, lora
from imago.backends import krea2_style_reference as style_reference
from imago.models.dit import Krea2Config, SingleStreamDiT
from imago.backends.krea2_contract import PROMPT_TEMPLATE
from imago.backends.krea2_pipeline import style_reference_template
from imago.models.text_encoder import IMAGE_PAD


def tiny_dit():
    return SingleStreamDiT(
        Krea2Config(
            features=32,
            tdim=8,
            txtdim=16,
            heads=2,
            kvheads=1,
            multiplier=1,
            layers=1,
            patch=2,
            channels=16,
            txtlayers=2,
            txtheads=2,
            txtkvheads=1,
        )
    )


def test_fit_area_pixels_matches_upstream_area_and_snap_protocol():
    image = torch.rand(1, 1600, 800, 3)

    fitted = image_ops.fit_area_pixels(
        image,
        style_reference.REFERENCE_MAX_PIXELS,
        style_reference.REFERENCE_SNAP,
    )

    assert fitted.shape == (1, 1456, 720, 3)
    assert fitted.shape[1] * fitted.shape[2] <= 1024 * 1024


def test_fit_area_pixels_does_not_resize_an_in_budget_image():
    image = torch.rand(1, 801, 401, 4)

    fitted = image_ops.fit_area_pixels(image, 1024 * 1024, 16)

    assert fitted.shape == (1, 801, 401, 3)
    assert fitted.data_ptr() == image.data_ptr()


def test_fit_area_pixels_keeps_snap_rounding_within_the_area_budget():
    image = torch.rand(1, 553, 1897, 3)

    fitted = image_ops.fit_area_pixels(image, 1024 * 1024, 16)

    assert fitted.shape[1] <= image.shape[1]
    assert fitted.shape[2] <= image.shape[2]
    assert fitted.shape[1] % 16 == 0
    assert fitted.shape[2] % 16 == 0
    assert fitted.shape[1] * fitted.shape[2] <= 1024 * 1024


@pytest.mark.parametrize("count", [1, 2])
def test_style_reference_template_uses_krea_prompt_and_picture_labels(count):
    template = style_reference_template(count)

    assert template.count(IMAGE_PAD) == count
    assert template.startswith(PROMPT_TEMPLATE.split("{}")[0])
    for index in range(1, count + 1):
        assert f"Picture {index}: " in template
    assert template.endswith(
        "{}<|im_end|>\n<|im_start|>assistant\n"
    )


def test_style_reference_template_rejects_unsupported_reference_counts():
    with pytest.raises(ValueError, match="one or two"):
        style_reference_template(0)
    with pytest.raises(ValueError, match="one or two"):
        style_reference_template(3)


def test_style_reference_positions_put_target_before_independent_frames():
    positions = style_reference.style_reference_positions(
        1,
        2,
        (2, 2),
        [(1, 2), (2, 1)],
        "cpu",
    )

    assert positions.shape == (1, 10, 3)
    assert positions[0, :6, 0].tolist() == [0, 0, 0, 0, 0, 0]
    assert positions[0, 6:8].tolist() == [[1, 0, 0], [1, 0, 1]]
    assert positions[0, 8:].tolist() == [[2, 0, 0], [2, 1, 0]]


def test_prepare_style_reference_uses_target_then_reference_frequency_order():
    model = tiny_dit()
    target = torch.zeros(1, 16, 4, 4)
    source = torch.ones(1, 16, 2, 4)

    prepared = style_reference.prepare_style_reference(
        model,
        [source],
        target,
        text_length=3,
    )

    assert prepared.target_tokens == 4
    assert prepared.source_length == 2
    assert prepared.frequencies.shape[2] == 3 + 4 + 2


def test_style_reference_forward_uses_t_zero_only_for_reference_tokens():
    model = tiny_dit()
    target = torch.zeros(1, 16, 4, 4)
    source = torch.ones(1, 16, 2, 4)
    context = torch.randn(1, 3, 32)
    prepared = style_reference.prepare_style_reference(
        model,
        [source],
        target,
        text_length=3,
    )
    captured = {}

    class RecordingBlock(torch.nn.Module):
        def forward(self, values, vectors, frequencies):
            captured["vectors"] = vectors.detach().clone()
            captured["frequencies"] = frequencies
            return values

    model.blocks[0] = RecordingBlock()
    output = style_reference.style_reference_forward(
        model,
        target,
        torch.ones(1),
        context,
        prepared,
    )

    vectors = captured["vectors"]
    target_end = context.shape[1] + prepared.target_tokens
    assert output.shape == target.shape
    assert vectors.shape[:2] == (1, target_end + prepared.source_length)
    assert torch.equal(vectors[:, :target_end], vectors[:, :1].expand(-1, target_end, -1))
    assert torch.equal(
        vectors[:, target_end:],
        vectors[:, target_end : target_end + 1].expand(
            -1,
            prepared.source_length,
            -1,
        ),
    )
    assert not torch.equal(vectors[:, 0], vectors[:, target_end])


def test_style_reference_forward_rejects_changed_target_resolution():
    model = tiny_dit()
    target = torch.zeros(1, 16, 4, 4)
    prepared = style_reference.prepare_style_reference(
        model,
        [torch.ones(1, 16, 2, 4)],
        target,
        text_length=3,
    )

    with pytest.raises(ValueError, match="resolution changed"):
        style_reference.style_reference_forward(
            model,
            torch.zeros(1, 16, 6, 4),
            torch.ones(1),
            torch.randn(1, 3, 32),
            prepared,
        )


def test_installed_style_reference_lora_matches_turbo_checkpoint(model_root):
    adapter = (
        Path(model_root)
        / "loras/_internal/ostris-krea2-style-reference__v1.0.0.safetensors"
    )
    checkpoint = (
        Path(model_root)
        / "diffusion_models/krea2_turbo_bf16.safetensors"
    )
    if not adapter.is_file() or not checkpoint.is_file():
        pytest.skip("style-reference adapter or Turbo checkpoint is not installed")
    with safe_open(adapter, framework="pt", device="cpu") as file:
        adapter_shapes = {
            key: file.get_slice(key).get_shape()
            for key in file.keys()
        }
    with safe_open(checkpoint, framework="pt", device="cpu") as file:
        checkpoint_shapes = {
            key: file.get_slice(key).get_shape()
            for key in file.keys()
        }

    pairs = {}
    for key, shape in adapter_shapes.items():
        for suffix, slot in (
            (".lora_A.weight", "A"),
            (".lora_B.weight", "B"),
        ):
            if key.endswith(suffix):
                target = (
                    lora._normalize_target(
                        key[: -len(suffix)],
                        "diffusion_model.",
                    )
                    + ".weight"
                )
                pairs.setdefault(target, {})[slot] = shape
                break

    assert len(adapter_shapes) == 512
    assert len(pairs) == 256
    assert all(set(pair) == {"A", "B"} for pair in pairs.values())
    for target, pair in pairs.items():
        assert target in checkpoint_shapes
        assert checkpoint_shapes[target] == [
            pair["B"][0],
            pair["A"][1],
        ]
