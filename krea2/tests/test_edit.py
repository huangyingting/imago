import pytest
import torch

from krea2pipe import edit
from krea2pipe.models.dit import Krea2Config, SingleStreamDiT
from krea2pipe.models.text_encoder import (
    _LinearPatchProjection,
    _use_linear_patch_projection,
    ANATOMY_VERIFICATION_SYSTEM_PROMPT,
    IMAGE_PAD,
    IMAGE_ANALYSIS_SYSTEM_PROMPT,
    IDENTITY_EDIT_SYSTEM_PROMPT,
    image_analysis_template,
    krea2_edit_template,
    multimodal_position_ids,
    prepare_grounding_image,
)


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


def test_fit_reference_pixels_matches_v12_fit_geometry():
    image = torch.rand(1, 800, 400, 3)

    fitted = edit.fit_reference_pixels(image, 128, 128)

    assert fitted.shape == (1, 1024, 512, 3)


def test_reference_mask_matches_fit_tolerance_crop():
    image = torch.zeros(1, 100, 108, 3)
    mask = torch.zeros(1, 100, 108)
    mask[..., :4] = 1
    mask[..., 4:54] = 0.75

    fitted = edit.fit_reference_mask(
        mask,
        image,
        latent_height=16,
        latent_width=16,
    )

    assert fitted.shape == (1, 128, 128)
    assert float(fitted[..., 0].mean()) == pytest.approx(0.75, abs=0.01)
    assert float(fitted[..., -1].mean()) < 0.01


def test_grounding_preparation_caps_and_patchifies_image():
    patches, grid = prepare_grounding_image(
        torch.rand(1, 800, 400, 3),
        grounding_px=768,
    )

    assert grid.tolist() == [[1, 48, 24]]
    assert patches.shape == (48 * 24, 3 * 2 * 16 * 16)
    assert -1 <= float(patches.min()) <= float(patches.max()) <= 1


def test_grounded_template_repeats_reference_slots():
    template = krea2_edit_template(2, "Inspect both references.")

    assert template.count(IMAGE_PAD) == 2
    assert "Inspect both references." in template
    assert template.endswith(
        "{}<|im_end|>\n<|im_start|>assistant\n"
    )


def test_grounded_template_defaults_to_face_identity_system_prompt():
    template = krea2_edit_template(1)

    assert IDENTITY_EDIT_SYSTEM_PROMPT in template
    assert "stable facial identity features" in template
    assert "Follow the user's generation prompt" in template


def test_image_analysis_template_has_one_slot_per_image():
    template = image_analysis_template(2)

    assert template.count(IMAGE_PAD) == 2
    assert IMAGE_ANALYSIS_SYSTEM_PROMPT in template
    assert "RESULT: PASS" in template
    assert "more than two arms" in template
    assert "obvious stump" in template
    assert "Never infer a missing limb" in template
    assert "isolated human head" in template
    assert "external genitalia attached to the chest" in template
    assert "flag a penis only when its" in template
    assert "another person's overlapping body must pass" in template
    assert "Another person's overlapping anatomy" in template
    assert "skeptical false-positive reviewer" in ANATOMY_VERIFICATION_SYSTEM_PROMPT
    assert "VERIFICATION: REJECTED" in ANATOMY_VERIFICATION_SYSTEM_PROMPT
    assert "multiple normal people" in template
    assert template.endswith(
        "{}<|im_end|>\n<|im_start|>assistant\n"
    )


def test_multimodal_positions_cover_image_grid_and_trailing_text():
    image_token = 99
    input_ids = torch.tensor([[10, 11, 99, 99, 99, 99, 12, 13]])
    grid = torch.tensor([[1, 4, 4]])

    positions = multimodal_position_ids(
        input_ids,
        [grid],
        image_token,
    )

    assert positions.shape == (3, 1, 8)
    assert positions[:, 0, :2].tolist() == [[0, 1], [0, 1], [0, 1]]
    assert positions[:, 0, 2:6].tolist() == [
        [2, 2, 2, 2],
        [2, 2, 3, 3],
        [2, 3, 2, 3],
    ]
    assert positions[:, 0, 6:].tolist() == [[4, 5], [4, 5], [4, 5]]


def test_prepare_edit_assigns_reference_frame_and_attention_boost():
    model = tiny_dit()
    target = torch.zeros(1, 16, 4, 4)
    source = torch.ones_like(target)

    prepared = edit.prepare_edit(
        model,
        [source],
        target,
        text_length=3,
        subject_boost=4.0,
    )

    assert prepared.source_length == 4
    assert prepared.target_tokens == 4
    assert prepared.frequencies.shape[2] == 3 + 4 + 4
    assert prepared.attention_bias.shape == (1, 1, 11, 11)
    assert torch.all(
        prepared.attention_bias[:, :, 7:, 3:7]
        == torch.log(torch.tensor(4.0))
    )
    assert torch.count_nonzero(
        prepared.attention_bias[:, :, :7]
    ) == 0


def test_edit_forward_returns_only_target_latent():
    model = tiny_dit()
    target = torch.zeros(2, 16, 4, 4)
    source = torch.ones(1, 16, 4, 4)
    context = torch.randn(2, 3, 32)
    prepared = edit.prepare_edit(
        model,
        [source],
        target,
        text_length=3,
    )

    output = edit.edit_forward(
        model,
        target,
        torch.ones(2),
        context,
        prepared,
    )

    assert output.shape == target.shape
    assert torch.isfinite(output).all()


def test_prepare_edit_uses_bfloat16_dit_compute_dtype():
    model = tiny_dit().to(torch.bfloat16)
    target = torch.zeros(1, 16, 4, 4, dtype=torch.float32)
    source = torch.ones_like(target)

    prepared = edit.prepare_edit(
        model,
        [source],
        target,
        text_length=3,
        subject_boost=4.0,
    )

    assert prepared.source_tokens[0].dtype == torch.bfloat16
    assert prepared.attention_bias.dtype == torch.bfloat16


def test_prepared_sources_support_different_cfg_text_lengths():
    model = tiny_dit()
    target = torch.zeros(1, 16, 4, 4)
    source = torch.ones_like(target)
    projected = edit.project_edit_sources(
        model,
        [source],
        target,
    )

    positive = edit.prepare_edit(
        model,
        [source],
        target,
        text_length=5,
        prepared_sources=projected,
    )
    negative = edit.prepare_edit(
        model,
        [source],
        target,
        text_length=2,
        prepared_sources=projected,
    )

    assert positive.source_tokens is projected.source_tokens
    assert negative.source_tokens is projected.source_tokens
    assert positive.frequencies.shape[2] == 5 + 4 + 4
    assert negative.frequencies.shape[2] == 2 + 4 + 4


class _FakePatchEmbed(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        defaults = dict(kernel_size=[2, 4, 4], stride=[2, 4, 4], bias=True)
        defaults.update(kwargs)
        self.proj = torch.nn.Conv3d(3, 8, **defaults)


class _FakeVisual(torch.nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.patch_embed = _FakePatchEmbed(**kwargs)


def test_linear_patch_projection_matches_conv3d():
    visual = _FakeVisual().to(torch.float32).eval()
    conv = visual.patch_embed.proj
    patches = torch.randn(6, 3 * 2 * 4 * 4)
    with torch.no_grad():
        expected = conv(patches.view(-1, 3, 2, 4, 4)).view(6, 8)

    assert _use_linear_patch_projection(visual) is True
    assert isinstance(visual.patch_embed.proj, _LinearPatchProjection)
    with torch.no_grad():
        actual = visual.patch_embed.proj(patches.view(-1, 3, 2, 4, 4))

    assert actual.shape == expected.shape
    assert torch.allclose(actual, expected, atol=1e-5)


def test_linear_patch_projection_preserves_weight_dtype_attribute():
    """The stock forward reads ``self.proj.weight.dtype``, so it must survive."""
    visual = _FakeVisual().to(torch.bfloat16)
    assert _use_linear_patch_projection(visual) is True
    assert visual.patch_embed.proj.weight.dtype is torch.bfloat16


def test_linear_patch_projection_is_idempotent():
    visual = _FakeVisual()
    assert _use_linear_patch_projection(visual) is True
    assert _use_linear_patch_projection(visual) is False


@pytest.mark.parametrize(
    "kwargs",
    [
        {"stride": [1, 1, 1]},
        {"padding": 1},
        {"dilation": 2, "padding": 0},
    ],
)
def test_linear_patch_projection_skips_non_degenerate_conv(kwargs):
    visual = _FakeVisual(**kwargs)
    assert _use_linear_patch_projection(visual) is False
    assert isinstance(visual.patch_embed.proj, torch.nn.Conv3d)


def test_linear_patch_projection_skips_missing_patch_embed():
    assert _use_linear_patch_projection(torch.nn.Module()) is False
