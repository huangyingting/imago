"""The shared refine tiling every backend declares its parameters for."""

from __future__ import annotations

import pytest
import torch

from imago.backends.base import RefineTiling
from imago.backends.descriptors import BUILTIN_DESCRIPTORS
from imago.backends.refine_tiling import _axis_layout, _tile_size, refine_tiled


def recorder():
    calls = []

    def refine(frame, seed):
        calls.append((tuple(frame.shape), seed))
        return frame.clone()

    return calls, refine


def test_a_canvas_within_the_limit_is_refined_in_one_pass():
    calls, refine = recorder()
    image = torch.rand(1, 64, 64, 3)
    out = refine_tiled(image, refine, RefineTiling(whole_frame_max_pixels=64 * 64), seed=7, device="cpu")
    assert calls == [((1, 64, 64, 3), 7)]
    assert torch.equal(out, image)


def test_the_disabled_traversal_keeps_the_image_for_every_backend():
    calls, refine = recorder()
    image = torch.rand(1, 64, 64, 3)
    for tiling in (RefineTiling(), RefineTiling(honors_traversal=True)):
        assert torch.equal(refine_tiled(image, refine, tiling, seed=7, device="cpu", traversal="disabled"), image)
    assert calls == []


@pytest.mark.parametrize("feather", ["cosine", "linear", "cosine-full"])
def test_tiles_blend_back_to_the_unchanged_image(feather):
    calls, refine = recorder()
    image = torch.rand(1, 96, 160, 3)
    tiling = RefineTiling(whole_frame_max_pixels=1, max_tile=64, overlap=16, feather=feather)
    out = refine_tiled(image, refine, tiling, seed=0, device="cpu")
    assert len(calls) > 1 and all(shape[1:3] == (64, 64) for shape, _ in calls)
    torch.testing.assert_close(out, image)


def test_seeds_follow_tiles_and_wrap_at_the_declared_modulus():
    calls, refine = recorder()
    tiling = RefineTiling(whole_frame_max_pixels=1, max_tile=64, overlap=16, seed_modulus=1 << 63)
    refine_tiled(torch.rand(1, 64, 112, 3), refine, tiling, seed=(1 << 63) - 1, device="cpu")
    assert [seed for _, seed in calls] == [(1 << 63) - 1, 0]


def test_batches_are_refined_one_image_at_a_time_from_their_own_seeds():
    """A batch image's redraw equals the redraw of that image alone: every
    model encodes, samples and tiles it on its own."""
    calls, refine = recorder()
    image = torch.rand(2, 64, 64, 3)
    refine_tiled(image, refine, RefineTiling(whole_frame_max_pixels=1 << 20), seed=5, device="cpu")
    assert calls == [((1, 64, 64, 3), 5), ((1, 64, 64, 3), 6)]
    calls.clear()
    refine_tiled(image, refine, RefineTiling(whole_frame_max_pixels=1, max_tile=64, overlap=16), seed=5, device="cpu")
    assert calls == [((1, 64, 64, 3), 5), ((1, 64, 64, 3), 6)]


def test_only_backends_that_honour_traversal_reorder_tiles():
    image = torch.arange(64 * 160, dtype=torch.float32).reshape(1, 64, 160, 1).expand(1, 64, 160, 3) / (64 * 160)
    orders = {}
    for honours in (False, True):
        starts = []

        def refine(frame, seed, starts=starts):
            starts.append(round(float(frame[0, 0, 0, 0]) * 64 * 160))
            return frame.clone()

        tiling = RefineTiling(whole_frame_max_pixels=1, max_tile=64, overlap=16, honors_traversal=honours)
        refine_tiled(image, refine, tiling, seed=0, device="cpu", traversal="checkerboard")
        orders[honours] = starts
    assert orders[False] == sorted(orders[False])
    assert orders[True] != orders[False] and sorted(orders[True]) == orders[False]


def test_krea2_refines_a_frame_like_every_model():
    from types import SimpleNamespace

    from imago.backends.base import RedrawRequest
    from imago.backends.krea2_contract import DESCRIPTOR
    from imago.backends.krea2_pipeline import Krea2Pipeline
    from imago.backends.refine_tiling import redraw
    from imago.backends.render_planning import GuidancePlan
    from imago.tiled_redraw import TiledRedrawParams

    sampled = []
    pipe = Krea2Pipeline.__new__(Krea2Pipeline)
    pipe.models = SimpleNamespace(device="cpu")
    pipe.descriptor = DESCRIPTOR
    pipe.encode_vae = lambda frame: frame.movedim(-1, 1)
    pipe.decode_vae = lambda latent, degrid=True: latent.movedim(1, -1)

    def sample(cond, latent, **kwargs):
        sampled.append((tuple(latent.shape), kwargs["seed"], kwargs["denoise"]))
        return latent

    pipe.sample = sample
    image = torch.rand(1, 64, 96, 3)
    params = TiledRedrawParams(upscale_by=1.5, seed=11, steps=8, denoise=0.3, order="linear", sampler_name="euler", scheduler="simple")

    out = redraw(DESCRIPTOR.refine_tiling, pipe, RedrawRequest(image, "cond", None, None, params, GuidancePlan()))

    # Like every other backend, a canvas within the declared limit is one pass.
    assert out.shape == (1, 96, 144, 3)
    assert sampled == [((1, 3, 96, 144), 11, 0.3)]


def test_a_refine_runs_exactly_the_requested_steps_on_every_schedule():
    from imago import sampling

    def schedule(count):
        return torch.linspace(1.0, 0.0, count + 1)

    for steps, denoise in ((2, 0.1), (5, 0.2), (4, 0.35), (12, 1.0)):
        sigmas = sampling.executed_sigmas(schedule, steps, denoise)
        assert len(sigmas) == steps + 1
        assert float(sigmas[-1]) == 0.0
        if denoise < 1.0:
            assert torch.equal(sigmas, schedule(int(steps / denoise))[-(steps + 1):])


@pytest.mark.parametrize("backend_id", sorted(BUILTIN_DESCRIPTORS))
@pytest.mark.parametrize("side", [1024, 2048, 3072, 4096, 5000])
def test_tiles_cover_each_side_evenly_with_the_declared_overlap(backend_id, side):
    tiling = BUILTIN_DESCRIPTORS[backend_id].refine_tiling
    tile, overlap, starts = _axis_layout(tiling, side)
    assert tile <= _tile_size(tiling, side) and tile % tiling.multiple == 0
    assert starts[0] == 0 and starts[-1] + tile == max(side, tile)
    gaps = [after - before for before, after in zip(starts, starts[1:])]
    assert all(tile - gap >= overlap for gap in gaps)
    assert max(gaps, default=0) - min(gaps, default=0) <= 1
