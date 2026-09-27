from __future__ import annotations

import importlib.util
from pathlib import Path

import torch


SCRIPT = Path(__file__).parents[1] / "tools" / "evaluate_restoration_models.py"
SPEC = importlib.util.spec_from_file_location("evaluate_restoration_models", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
evaluate = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(evaluate)


def _fixture() -> torch.Tensor:
    image = torch.linspace(0, 1, 64).view(1, 1, 8, 8)
    return torch.cat((image, image.square(), image.flip(-1)), dim=1)


def test_grayscale_edge_metric_accepts_single_channel_images():
    reference = evaluate._grayscale(_fixture())
    candidate = reference.roll(1, dims=-1)

    error = evaluate._edge_mae(reference, candidate)

    assert error > 0


def test_denoise_degradation_is_deterministic_and_channel_aware():
    clean = _fixture()

    first, reference = evaluate._degrade(
        clean,
        "denoise",
        channels=1,
        scale=1,
        noise_sigma=25 / 255,
        jpeg_quality=20,
    )
    second, _ = evaluate._degrade(
        clean,
        "denoise",
        channels=1,
        scale=1,
        noise_sigma=25 / 255,
        jpeg_quality=20,
    )

    assert first.shape == reference.shape == (1, 1, 8, 8)
    torch.testing.assert_close(first, second)
    assert not torch.equal(first, reference)


def test_super_resolution_degradation_uses_model_scale():
    clean = _fixture()

    source, reference = evaluate._degrade(
        clean,
        "super-resolution",
        channels=3,
        scale=4,
        noise_sigma=0,
        jpeg_quality=20,
    )

    assert source.shape == (1, 3, 2, 2)
    assert reference.shape == clean.shape
