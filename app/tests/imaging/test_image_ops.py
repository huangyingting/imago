"""Tests for the image helpers and the tiled-redraw stage settings."""

from __future__ import annotations

import pytest
import torch
from PIL import Image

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


def test_oom_retry_releases_memory_outside_the_handler(monkeypatch):
    import sys

    from imago.gpu_memory import retry_on_oom

    released = []
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: released.append(sys.exc_info()[0]))

    def attempt(size):
        if size > 1:
            raise torch.cuda.OutOfMemoryError
        return size

    assert retry_on_oom(attempt, 8, lambda size: size // 2) == 1
    # Released three times, each with no exception (and its traceback) alive.
    assert released == [None, None, None]
    with pytest.raises(torch.cuda.OutOfMemoryError):
        retry_on_oom(attempt, 8, lambda size: None if size <= 4 else size // 2)


def test_upscale_stitching_respects_available_gpu_memory(monkeypatch):
    from imago.gpu_memory import stitch_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _device: 256 * 1024**2)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _device: 128 * 1024**2)
    required = upscale._output_bytes(torch.empty(1, 2048, 2048, 3, device="meta"), 4)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (4 * 1024**3, 80 * 1024**3))
    assert stitch_device("cuda", required) == torch.device("cuda")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _device: (128 * 1024**2, 80 * 1024**3))
    assert stitch_device("cuda", required) == torch.device("cpu")
    assert stitch_device("cpu", required) == torch.device("cpu")


def test_upscale_retries_cpu_stitching_before_reducing_tile(monkeypatch):
    class IdentityUpscaler:
        scale = 1

        def to(self, _device):
            return self

    attempts = []

    def fake_tiled(samples, _function, *, output_device, tile_x, **_kwargs):
        attempts.append((output_device.type, tile_x))
        if output_device.type == "cuda":
            raise torch.cuda.OutOfMemoryError
        return samples

    monkeypatch.setattr(upscale, "stitch_device", lambda *_args: torch.device("cuda"))
    monkeypatch.setattr(upscale, "tiled_upscale", fake_tiled)
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: None)
    image = torch.rand(1, 16, 16, 3)
    assert torch.equal(upscale.upscale_with_model(IdentityUpscaler(), image, device="cpu"), image)
    assert attempts == [("cuda", upscale.DEFAULT_TILE), ("cpu", upscale.DEFAULT_TILE)]


# --- tiled-redraw stage settings -------------------------------------------------

def test_tiled_redraw_params_defaults_match_the_workflow():
    params = tiled_redraw.TiledRedrawParams(upscale_by=2.0, steps=2, sampler_name="euler", scheduler="simple", denoise=0.1)
    assert params.order == "checkerboard"


def test_lanczos_resizes_a_single_channel_alpha_plane():
    alpha = torch.full((1, 16, 16, 1), 0.5)
    out = image_ops.resize_bhwc(alpha, "lanczos", 32, 24)
    assert out.shape == (1, 24, 32, 1)
    assert torch.allclose(out, torch.full_like(out, 128 / 255), atol=1 / 255)


def test_lanczos_runs_one_float32_kernel_for_every_device_and_dtype():
    generator = torch.Generator().manual_seed(2)
    image = torch.rand(2, 3, 37, 52, generator=generator)
    resized = image_ops.resize_lanczos_bchw(image, 101, 64)
    # No 8-bit rounding on the CPU any more.
    assert not torch.equal(resized, (resized * 255).round() / 255)
    # Half inputs sum their taps in float32 and round once at the end.
    half = image.to(torch.bfloat16)
    expected = image_ops.resize_lanczos_bchw(half.float(), 101, 64).to(torch.bfloat16)
    assert torch.equal(image_ops.resize_lanczos_bchw(half, 101, 64), expected)
