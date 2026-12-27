import math

import pytest

from imago.resolution import (
    ASPECT_RATIOS,
    PRESET_LONG_SIDE,
    PRESET_MULTIPLE,
    aspect_ratio_presets,
    expected_output_dimensions,
    megapixel_aspect_ratio_presets,
    preset_dimensions,
    resolve_dimensions,
)


def test_every_offered_framing_shares_one_long_side():
    for preset in aspect_ratio_presets():
        assert max(preset["width"], preset["height"]) == PRESET_LONG_SIDE, preset


def test_every_preset_is_aligned_to_the_workflow_granularity():
    for preset in aspect_ratio_presets():
        assert preset["width"] % PRESET_MULTIPLE == 0, preset
        assert preset["height"] % PRESET_MULTIPLE == 0, preset


def test_every_preset_stays_inside_the_job_limits():
    for preset in aspect_ratio_presets():
        assert 0 < preset["width"] <= 4_096, preset
        assert 0 < preset["height"] <= 4_096, preset
        assert preset["width"] * preset["height"] <= 16_777_216, preset


def test_snapping_the_short_side_keeps_the_ratio_error_small():
    for preset in aspect_ratio_presets():
        wanted, _, _ = preset["ratio"].partition(":")
        width_ratio, height_ratio = ASPECT_RATIOS[
            next(
                label
                for label in ASPECT_RATIOS
                if label.startswith(f"{preset['ratio']} ")
            )
        ]
        requested = width_ratio / height_ratio
        rendered = preset["width"] / preset["height"]
        assert math.isclose(rendered, requested, rel_tol=0.02), preset
        assert wanted == str(width_ratio)


def test_the_catalogue_covers_the_requested_framings():
    offered = {preset["ratio"] for preset in aspect_ratio_presets()}

    assert {"1:1", "2:3", "3:2", "16:9", "9:16", "3:5", "5:3"} <= offered


def test_megapixel_presets_match_comfy_resolution_selector():
    presets = {
        preset["ratio"]: preset
        for preset in megapixel_aspect_ratio_presets(3, 32)
    }

    assert (presets["9:16"]["width"], presets["9:16"]["height"]) == (
        1_344,
        2_368,
    )
    assert (presets["3:2"]["width"], presets["3:2"]["height"]) == (
        2_176,
        1_440,
    )


def test_presets_are_labelled_and_oriented():
    presets = {preset["ratio"]: preset for preset in aspect_ratio_presets()}

    assert presets["1:1"]["orientation"] == "square"
    assert presets["2:3"]["orientation"] == "portrait"
    assert presets["3:2"]["orientation"] == "landscape"
    assert presets["1:1"]["label"] == "Square"


def test_preset_dimensions_accept_a_labelled_ratio():
    assert preset_dimensions("16:9 (Widescreen)") == preset_dimensions("16:9")


def test_preset_dimensions_reject_an_unknown_ratio():
    with pytest.raises(ValueError, match="unsupported aspect ratio"):
        preset_dimensions("7:11")


def test_preset_dimensions_reject_a_misaligned_long_side():
    with pytest.raises(ValueError, match="positive multiple"):
        preset_dimensions("1:1", long_side=2_000)


def test_the_megapixel_solver_still_serves_the_configured_ratios():
    # The CLI resolves by pixel budget; the composer presets must not have
    # changed that path.
    assert resolve_dimensions("1:1", 4.0, 32) == (2_048, 2_048)
    assert resolve_dimensions("3:5", 4.0, 32) == (1_600, 2_656)


@pytest.mark.parametrize(
    ("settings", "expected"),
    [
        (
            {
                "tiled_redraw_enabled": False,
                "seedvr2_enabled": False,
            },
            (2_048, 2_048),
        ),
        (
            {
                "tiled_redraw_enabled": True,
                "seedvr2_enabled": False,
            },
            (4_096, 4_096),
        ),
        (
            {
                "tiled_redraw_enabled": False,
                "seedvr2_enabled": True,
            },
            (4_096, 2_720),
        ),
        (
            {
                "tiled_redraw_enabled": False,
                "seedvr2_enabled": True,
                "seedvr2_max_resolution": 8_192,
            },
            (7_680, 4_096),
        ),
    ],
)
def test_expected_output_dimensions_follow_enabled_pipeline_stages(
    settings,
    expected,
):
    settings = dict(settings)
    maximum = settings.pop("seedvr2_max_resolution", 4_096)
    assert expected_output_dimensions(
        (
            496
            if maximum == 8_192
            else 1_536
            if settings["seedvr2_enabled"]
            else 2_048
        ),
        (
            264
            if maximum == 8_192
            else 1_024
            if settings["seedvr2_enabled"]
            else 2_048
        ),
        tiled_redraw_upscale_by=2,
        tiled_redraw_multiple=16,
        seedvr2_resolution=4_096,
        seedvr2_max_resolution=maximum,
        **settings,
    ) == expected


@pytest.mark.parametrize(("multiple", "expected"), [(16, (1_520, 1_008)), (32, (1_504, 1_024))])
def test_a_redraw_rounds_to_its_model_tile_multiple(multiple, expected):
    # 1012 x 676 scaled 1.5x is 1518 x 1014: the redraw model's refine tiling
    # fixes the canvas.
    assert expected_output_dimensions(
        1_012, 676,
        tiled_redraw_enabled=True,
        tiled_redraw_upscale_by=1.5,
        tiled_redraw_multiple=multiple,
        seedvr2_enabled=False,
        seedvr2_resolution=4_096,
        seedvr2_max_resolution=4_096,
    ) == expected


@pytest.mark.parametrize(
    ("fit", "source", "resolution", "expected"),
    [
        ("qwen", (1920, 1080), 1024, (1376, 768)),
        ("qwen", (1080, 1920), None, (768, 1376)),
        ("qwen", (1000, 3000), 0, (992, 3008)),
        # Each side clamps on its own.
        ("qwen", (8000, 4000), 0, (4096, 4000)),
        ("qwen", (100, 9000), 4096, (416, 4096)),
        ("qwen", (4096, 4096), 2048, (2048, 2048)),
        ("ideogram-canvas", (1920, 1080), None, (1920, 1088)),
        ("ideogram-canvas", (1920, 1080), 1024, (1024, 576)),
        ("ideogram-canvas", (20000, 5000), None, (8192, 2048)),
        ("ideogram-canvas", (100, 40000), None, (256, 8192)),
        ("ideogram-canvas", (3000, 2000), 8192, (5008, 3344)),
        ("ideogram-canvas", (255, 257), None, (256, 256)),
        ("ideogram-reference", (640, 360), None, (640, 352)),
        ("ideogram-reference", (640, 360), 512, (512, 288)),
        ("ideogram-reference", (300, 300), 1024, (288, 288)),
        ("ideogram-reference", (100, 700), None, (256, 704)),
        ("ideogram-reference", (1000, 250), 600, (608, 256)),
    ],
)
def test_model_canvases_fit_through_one_function(fit, source, resolution, expected):
    import torch

    from imago.backends import ideogram46, registry

    width, height = source
    if fit == "qwen":
        assert registry.get_backend("qwen_image").edit_canvas_dimensions(width, height, resolution) == expected
    elif fit == "ideogram-canvas":
        assert registry.get_backend("ideogram46").edit_canvas_dimensions(width, height, resolution) == expected
    else:
        prepared = ideogram46.prepare_reference_image(torch.zeros(1, height, width, 3), resolution=resolution)
        assert (prepared.shape[2], prepared.shape[1]) == expected
