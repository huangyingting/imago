"""Tests for the image helpers and the TiledRedraw tiling maths."""

from __future__ import annotations

import pytest
import torch
from PIL import Image, ImageDraw, ImageFilter

from imago import image_ops, upscale, tiled_redraw


# --- tensor <-> PIL ------------------------------------------------------------------

def test_pil_tensor_round_trip():
    img = Image.new("RGB", (7, 5), (10, 200, 30))
    tensor = image_ops.pil_to_tensor(img)
    assert tensor.shape == (1, 5, 7, 3)
    assert tensor.dtype == torch.float32
    assert 0.0 <= float(tensor.min()) and float(tensor.max()) <= 1.0
    back = image_ops.tensor_to_pil(tensor)
    assert back.size == (7, 5)
    assert back.getpixel((0, 0)) == (10, 200, 30)


def test_tensor_to_pil_selects_batch_index():
    batch = torch.cat([torch.zeros(1, 4, 4, 3), torch.ones(1, 4, 4, 3)])
    assert image_ops.tensor_to_pil(batch, 0).getpixel((0, 0)) == (0, 0, 0)
    assert image_ops.tensor_to_pil(batch, 1).getpixel((0, 0)) == (
        255,
        255,
        255,
    )


def test_image_dimensions_returns_width_height_batch():
    assert image_ops.image_dimensions(torch.zeros(3, 5, 7, 3)) == (7, 5, 3)


# --- resizing --------------------------------------------------------------------------

@pytest.mark.parametrize("method", ["nearest-exact", "bilinear", "area", "bicubic", "lanczos"])
def test_resize_bhwc_methods(method):
    out = image_ops.resize_bhwc(
        torch.rand(1, 16, 16, 3),
        method,
        32,
        24,
    )
    assert out.shape == (1, 24, 32, 3)
    # Only the PIL-based Lanczos path clamps; bicubic may overshoot.
    tol = 0.0 if method != "bicubic" else 0.2
    assert -tol <= float(out.min()) and float(out.max()) <= 1.0 + tol


def test_lanczos_preserves_flat_colour():
    flat = torch.full((1, 3, 16, 16), 0.5)
    out = image_ops.resize_lanczos_bchw(flat, 32, 32)
    assert out.shape == (1, 3, 32, 32)
    # Lanczos round-trips through 8-bit PIL images.
    assert torch.allclose(out, torch.full_like(out, 0.5), atol=1 / 255)


def test_lanczos_batch_matches_serial_images():
    batch = torch.rand(4, 3, 24, 20)
    batched = image_ops.resize_lanczos_bchw(batch, 13, 17)
    serial = torch.cat([
        image_ops.resize_lanczos_bchw(image.unsqueeze(0), 13, 17)
        for image in batch
    ])

    assert torch.equal(batched, serial)


def test_resize_bchw_center_crop_keeps_aspect():
    image = torch.rand(1, 3, 16, 32)                       # wide
    out = image_ops.resize_bchw(image, 16, 16, "bilinear", "center")
    assert out.shape == (1, 3, 16, 16)


def test_resize_bchw_noop_when_size_matches():
    image = torch.rand(1, 3, 16, 24)
    assert image_ops.resize_bchw(image, 24, 16, "lanczos", "disabled") is image


def test_separable_lanczos_tensor_matches_pil_lanczos():
    y_grid, x_grid = torch.meshgrid(
        torch.linspace(0, 1, 64), torch.linspace(0, 1, 96), indexing="ij"
    )
    image = torch.stack(
        [
            torch.sin(x_grid * 20) * 0.5 + 0.5,
            torch.cos(y_grid * 15) * 0.5 + 0.5,
            (x_grid + y_grid) * 0.5,
        ],
        dim=0,
    ).unsqueeze(0)
    pil_out = image_ops.resize_lanczos_bchw(image, 48, 32)
    tensor_out = image_ops._resize_lanczos_tensor(image, 48, 32)
    assert torch.allclose(pil_out, tensor_out, atol=2 / 255)


def test_count_upscale_tiles():
    assert image_ops.count_upscale_tiles(1024, 1024, 512, 512, 32) > 0
    assert image_ops.count_upscale_tiles(512, 512, 512, 512, 0) == 1


@pytest.mark.parametrize("size,calls", [(1, 1), (8, 1), (32, 1), (56, 4), (57, 9)])
def test_upscale_skips_fully_covered_trailing_tiles(size, calls):
    image = torch.rand(1, 3, size, size)
    actual_calls = []
    output = image_ops.tiled_upscale(
        image,
        lambda tile: actual_calls.append(tile.shape) or tile,
        tile_x=32,
        tile_y=32,
        overlap=8,
        upscale_amount=1,
    )
    assert len(actual_calls) == calls
    assert image_ops.count_upscale_tiles(size, size, 32, 32, 8) == calls
    torch.testing.assert_close(output, image)


@pytest.mark.parametrize("overlap", [-1, 32, 33])
def test_upscale_rejects_invalid_tile_geometry(overlap):
    with pytest.raises(ValueError, match="overlap"):
        image_ops.count_upscale_tiles(64, 64, 32, 32, overlap)


def test_tiled_upscale_matches_direct_upscale_for_identity():
    image = torch.rand(1, 3, 64, 64)
    out = image_ops.tiled_upscale(
        image,
        lambda x: x,
        tile_x=32,
        tile_y=32,
        overlap=8,
        upscale_amount=1.0,
    )
    assert out.shape == image.shape
    assert torch.allclose(out, image, atol=2e-2)


@pytest.mark.parametrize(
    "height,width",
    [(64, 64), (48, 64), (36, 64), (64, 44), (20, 48), (12, 20)],
)
def test_uniform_batched_tiled_upscale_handles_all_aspect_ratios(height, width):
    image = torch.rand(1, 3, height, width)
    seen_shapes = []

    def double(tile):
        seen_shapes.append(tuple(tile.shape[2:]))
        return tile.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)

    unbatched = image_ops.tiled_upscale(
        image,
        double,
        tile_x=32,
        tile_y=32,
        overlap=8,
        upscale_amount=2.0,
        uniform_tiles=True,
        tile_batch=1,
    )
    batched_shapes = []

    def double_batched(tile):
        batched_shapes.append(tuple(tile.shape))
        return tile.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)

    batched = image_ops.tiled_upscale(
        image,
        double_batched,
        tile_x=32,
        tile_y=32,
        overlap=8,
        upscale_amount=2.0,
        uniform_tiles=True,
        tile_batch=4,
    )
    expected = image.repeat_interleave(2, dim=2).repeat_interleave(2, dim=3)
    assert set(seen_shapes) == {(32, 32)}
    assert all(shape[2:] == (32, 32) for shape in batched_shapes)
    torch.testing.assert_close(unbatched, expected, atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(batched, expected, atol=1e-5, rtol=1e-5)


def test_tiled_upscale_batches_matching_tiles_across_images():
    seen = []

    def identity(tile):
        seen.append(tuple(tile.shape))
        return tile

    image = torch.rand(3, 3, 64, 64)
    out = image_ops.tiled_upscale(
        image, identity, tile_x=32, tile_y=32, overlap=8, upscale_amount=1.0
    )
    assert torch.allclose(out, image, atol=2e-2)
    assert seen and all(shape[0] == 3 for shape in seen)


def test_tiled_upscale_reuses_broadcast_feather_mask_without_output_drift():
    image = torch.rand(3, 3, 70, 66)

    def upscale(tile):
        return tile.repeat_interleave(2, 2).repeat_interleave(2, 3)

    def reference_tiled_upscale():
        out = torch.zeros(3, 3, 140, 132)
        out_div = torch.zeros_like(out)
        for y in range(0, 70, 24):
            for x in range(0, 66, 24):
                x = max(0, min(66 - 8, x))
                y = max(0, min(70 - 8, y))
                ps = upscale(image[:, :, y:y + 32, x:x + 32])
                mask = torch.ones_like(ps)
                for t in range(16):
                    factor = (t + 1) / 16
                    mask[:, :, t:t + 1, :] *= factor
                    mask[:, :, -1 - t:mask.shape[2] - t, :] *= factor
                    mask[:, :, :, t:t + 1] *= factor
                    mask[:, :, :, -1 - t:mask.shape[3] - t] *= factor
                oy, ox = y * 2, x * 2
                out[:, :, oy:oy + ps.shape[2], ox:ox + ps.shape[3]] += ps * mask
                out_div[:, :, oy:oy + ps.shape[2], ox:ox + ps.shape[3]] += mask
        return out / out_div

    optimized = image_ops.tiled_upscale(
        image,
        upscale,
        tile_x=32,
        tile_y=32,
        overlap=8,
        upscale_amount=2,
    )

    assert torch.equal(optimized, reference_tiled_upscale())


def test_upscale_model_defaults_to_aligned_tile_and_retries_halved_on_oom(monkeypatch):
    class IdentityUpscaler:
        scale = 1

        def to(self, _device):
            return self

    attempted_tiles = []

    def fake_tiled_upscale(samples, _function, *, tile_x, tile_y, **_kwargs):
        attempted_tiles.append((tile_x, tile_y))
        if tile_x == upscale.DEFAULT_TILE:
            raise torch.cuda.OutOfMemoryError
        return samples

    monkeypatch.setattr(upscale, "tiled_upscale", fake_tiled_upscale)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)

    image = torch.rand(1, 16, 16, 3)
    output = upscale.upscale_with_model(
        IdentityUpscaler(), image, device="cpu"
    )

    assert attempted_tiles == [
        (upscale.DEFAULT_TILE, upscale.DEFAULT_TILE),
        (upscale.DEFAULT_TILE // 2, upscale.DEFAULT_TILE // 2),
    ]
    assert torch.equal(output, image)


def test_upscale_stitching_respects_available_gpu_memory(monkeypatch):
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 256 * 1024**2)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 128 * 1024**2)
    image = torch.empty(1, 2048, 2048, 3, device="meta")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (4 * 1024**3, 80 * 1024**3))
    assert upscale._stitch_device(image, 4, "cuda") == "cuda"
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (128 * 1024**2, 80 * 1024**3))
    assert upscale._stitch_device(image, 4, "cuda") == "cpu"
    assert upscale._stitch_device(image, 4, "cpu") == "cpu"


def test_upscale_retries_cpu_stitching_before_reducing_tile(monkeypatch):
    class IdentityUpscaler:
        scale = 1

        def to(self, _device):
            return self

    attempts = []

    def fake_tiled(samples, _function, *, output_device, tile_x, **_kwargs):
        attempts.append((output_device, tile_x))
        if output_device == "cuda":
            raise torch.cuda.OutOfMemoryError
        return samples

    monkeypatch.setattr(upscale, "_stitch_device", lambda *_args: "cuda")
    monkeypatch.setattr(upscale, "tiled_upscale", fake_tiled)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    image = torch.rand(1, 16, 16, 3)
    assert torch.equal(upscale.upscale_with_model(IdentityUpscaler(), image, device="cpu"), image)
    assert attempts == [("cuda", upscale.DEFAULT_TILE), ("cpu", upscale.DEFAULT_TILE)]


# --- TiledRedraw helpers -----------------------------------------------------------

def test_round_length_snaps_to_multiple_of_8():
    assert tiled_redraw.round_length(96) == 96
    assert tiled_redraw.round_length(100) == 96      # round(12.5) uses banker's rounding
    assert tiled_redraw.round_length(101) == 104
    assert tiled_redraw.round_length(1248 * 1.5) == 1872


def test_get_crop_region_of_a_mask():
    mask = Image.new("L", (64, 64), 0)
    for x in range(10, 20):
        for y in range(30, 40):
            mask.putpixel((x, y), 255)
    # fix_crop_region shaves one pixel off edges that are inside the image
    assert tiled_redraw.get_crop_region(mask, pad=0) == (10, 30, 19, 39)
    assert tiled_redraw.get_crop_region(mask, pad=5) == (5, 25, 24, 44)


def test_get_crop_region_clamps_padding_to_the_image():
    mask = Image.new("L", (16, 16), 0)
    mask.putpixel((0, 0), 255)
    x1, y1, x2, y2 = tiled_redraw.get_crop_region(mask, pad=8)
    assert (x1, y1) == (0, 0)
    assert x2 <= 16 and y2 <= 16


def test_fix_crop_region_shrinks_interior_edges():
    """Interior edges lose one pixel while image borders do not."""
    assert tiled_redraw.fix_crop_region((0, 0, 32, 32), (64, 64)) == (0, 0, 31, 31)
    assert tiled_redraw.fix_crop_region((0, 0, 64, 64), (64, 64)) == (0, 0, 64, 64)


def test_expand_crop_reaches_the_target_size():
    x1, y1, x2, y2 = 10, 10, 20, 20
    (nx1, ny1, nx2, ny2), (w, h) = tiled_redraw.expand_crop((x1, y1, x2, y2), 64, 64, 32, 32)
    assert (w, h) == (32, 32)
    assert nx2 - nx1 == 32 and ny2 - ny1 == 32
    assert 0 <= nx1 and nx2 <= 64 and 0 <= ny1 and ny2 <= 64


def test_expand_crop_is_clamped_by_the_image():
    (nx1, ny1, nx2, ny2), size = tiled_redraw.expand_crop((0, 0, 8, 8), 16, 16, 64, 64)
    assert (nx1, ny1, nx2, ny2) == (0, 0, 16, 16)   # cannot grow past the image
    assert size == (64, 64)                        # retain the requested tile size


def test_get_factors_multiply_to_the_scale():
    for scale in (2, 3, 4, 6, 8):
        factors = tiled_redraw.get_factors(scale)
        product = 1
        for f in factors:
            product *= f
        assert product == scale
        assert all(f <= 4 for f in factors)


def test_tiled_redraw_params_defaults_match_the_workflow():
    params = tiled_redraw.TiledRedrawParams()
    assert params.order == "checkerboard"
    assert params.tile_padding >= 0


def test_tiled_redraw_parallel_lanczos_matches_serial_resize():
    images = [
        Image.new("RGB", (17, 13), (index * 40, 100, 200))
        for index in range(4)
    ]
    worker = tiled_redraw.TiledRedraw(
        pipeline=None,
        cond=None,
        upscale_model=None,
        params=tiled_redraw.TiledRedrawParams(),
    )

    parallel = worker._upscale(images, (31, 29))
    serial = [
        image.resize((31, 29), resample=Image.Resampling.LANCZOS)
        for image in images
    ]

    assert all(
        actual.tobytes() == expected.tobytes()
        for actual, expected in zip(parallel, serial)
    )


def test_tiled_redraw_model_upscale_keeps_512_tiles(monkeypatch):
    attempted_tiles = []

    def fake_upscale(_model, tensor, *, tile, device):
        attempted_tiles.append((tile, device))
        return tensor

    monkeypatch.setattr(tiled_redraw, "upscale_with_model", fake_upscale)
    worker = tiled_redraw.TiledRedraw(
        pipeline=type("Pipeline", (), {"device": "cuda"})(),
        cond=None,
        upscale_model=object(),
        params=tiled_redraw.TiledRedrawParams(),
    )

    output = worker._upscale([Image.new("RGB", (8, 8))], (16, 16))

    assert attempted_tiles == [(512, "cuda")]
    assert output[0].size == (16, 16)


def test_tiled_redraw_parallel_tile_processing_matches_serial(monkeypatch):
    sample_calls = []

    class FakePipeline:
        device = "cpu"

        @staticmethod
        def vae_encode(image):
            return image

        @staticmethod
        def sample(_cond, latent, **kwargs):
            sample_calls.append(
                (
                    kwargs["negative_cond"],
                    kwargs["negative_guidance_strength"],
                    kwargs["negative_guidance_steps"],
                )
            )
            return latent

        @staticmethod
        def vae_decode(latent):
            return latent

    images = [
        Image.new("RGB", (64, 64), (index * 40, 80, 160))
        for index in range(4)
    ]
    mask = Image.new("L", (64, 64), 0)
    ImageDraw.Draw(mask).rectangle((0, 0, 31, 31), fill="white")
    params = tiled_redraw.TiledRedrawParams(
        tile_width=32,
        tile_height=32,
        tile_padding=0,
        mask_blur=0,
        force_uniform_tiles=False,
    )
    negative_cond = torch.ones(1, 3, 8)
    worker = tiled_redraw.TiledRedraw(
        FakePipeline(),
        None,
        None,
        params,
        negative_cond=negative_cond,
        negative_guidance_strength=0.2,
        negative_guidance_steps=4,
    )
    parallel = worker._process_tile(images, mask)

    monkeypatch.setattr(
        tiled_redraw,
        "_parallel_map",
        lambda function, values: [function(value) for value in values],
    )
    serial = worker._process_tile(images, mask)

    assert all(
        actual.tobytes() == expected.tobytes()
        for actual, expected in zip(parallel, serial)
    )
    assert all(
        cond is negative_cond and strength == 0.2 and steps == 4
        for cond, strength, steps in sample_calls
    )


@pytest.mark.parametrize("blur", [0, 2, 8])
@pytest.mark.parametrize("box", [(0, 0, 31, 31), (13, 15, 40, 44)])
def test_redraw_roi_composite_matches_full_canvas(blur, box):
    class FakePipeline:
        @staticmethod
        def vae_encode(image):
            return image

        @staticmethod
        def sample(_cond, latent, **_kwargs):
            return torch.full_like(latent, 0.7)

        @staticmethod
        def vae_decode(latent):
            return latent

    image = image_ops.tensor_to_pil(torch.rand(1, 64, 64, 3))
    original = image.tobytes()
    mask = Image.new("L", image.size, 0)
    ImageDraw.Draw(mask).rectangle(box, fill=255)
    worker = tiled_redraw.TiledRedraw(
        FakePipeline(), None, None,
        tiled_redraw.TiledRedrawParams(
            tile_width=32, tile_height=32, tile_padding=0,
            mask_blur=blur, force_uniform_tiles=False,
        ),
    )
    crop = tiled_redraw.get_crop_region(mask, 0)
    tile = Image.new("RGB", (crop[2] - crop[0], crop[3] - crop[1]), (178,) * 3)
    full = Image.new("RGBA", image.size)
    full.paste(tile, crop[:2])
    temporary = full.copy()
    temporary.putalpha(mask.filter(ImageFilter.GaussianBlur(blur)) if blur else mask)
    full.paste(temporary, full)
    reference = image.convert("RGBA")
    reference.alpha_composite(full)
    actual = worker._process_tile([image], mask)[0]
    assert actual.tobytes() == reference.convert("RGB").tobytes()
    assert image.tobytes() == original


def test_tiled_redraw_passes_the_outer_image_batch_to_one_worker(monkeypatch):
    seen = []

    def fake_run(self, image):
        seen.append(tuple(image.shape))
        return image + 1

    monkeypatch.setattr(tiled_redraw.TiledRedraw, "run", fake_run)
    image = torch.zeros(3, 4, 4, 3)
    out = tiled_redraw.run_tiled_redraw(None, image, None, None, tiled_redraw.TiledRedrawParams())

    assert seen == [(3, 4, 4, 3)]
    assert torch.equal(out[:, 0, 0, 0], torch.ones(3))


def test_lanczos_resizes_a_single_channel_alpha_plane():
    alpha = torch.full((1, 16, 16, 1), 0.5)
    out = image_ops.resize_bhwc(alpha, "lanczos", 32, 24)
    assert out.shape == (1, 24, 32, 1)
    assert torch.allclose(out, torch.full_like(out, 128 / 255), atol=1 / 255)
