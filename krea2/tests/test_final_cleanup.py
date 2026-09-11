import pytest
import torch

from krea2pipe import final_cleanup


def _high_frequency(image):
    luminance = (
        image[..., 0] * 0.299
        + image[..., 1] * 0.587
        + image[..., 2] * 0.114
    )
    center = luminance[:, 1:-1, 1:-1]
    neighbors = (
        luminance[:, :-2, 1:-1]
        + luminance[:, 2:, 1:-1]
        + luminance[:, 1:-1, :-2]
        + luminance[:, 1:-1, 2:]
    ) / 4
    return (center - neighbors).abs()


def test_finish_reduces_flat_noise_without_softening_a_strong_edge():
    generator = torch.Generator().manual_seed(7)
    image = torch.full((1, 64, 64, 3), 0.35)
    image[:, :, 32:] = 0.75
    image += torch.randn(image.shape, generator=generator) * 0.002
    image.clamp_(0, 1)

    result = final_cleanup.finish(image)

    flat = torch.ones((1, 62, 62), dtype=torch.bool)
    flat[:, :, 28:34] = False
    assert _high_frequency(result)[flat].mean() < _high_frequency(image)[flat].mean()
    original_edge = image[:, :, 32].mean() - image[:, :, 31].mean()
    cleaned_edge = result[:, :, 32].mean() - result[:, :, 31].mean()
    assert cleaned_edge / original_edge > 0.995
    assert result.shape == image.shape
    assert result.dtype == image.dtype
    assert result.device == image.device


def test_finish_processes_batch_items_independently():
    first = torch.linspace(0.2, 0.8, 32 * 32 * 3).reshape(1, 32, 32, 3)
    second = first.flip(1)

    together = final_cleanup.finish(torch.cat((first, second)))
    separately = torch.cat(
        (final_cleanup.finish(first), final_cleanup.finish(second))
    )

    assert torch.allclose(together, separately, atol=1e-6)


def test_finish_zero_strength_is_an_exact_noop():
    image = torch.rand(1, 16, 16, 3)

    assert final_cleanup.finish(image, 0) is image


@pytest.mark.parametrize("strength", [-0.01, 1.01, float("inf")])
def test_finish_rejects_invalid_strength(strength):
    with pytest.raises(ValueError, match="between 0 and 1"):
        final_cleanup.finish(torch.zeros(1, 16, 16, 3), strength)


def test_finish_rejects_non_rgb_or_integer_input():
    with pytest.raises(ValueError, match="BHWC RGB"):
        final_cleanup.finish(torch.zeros(1, 3, 16, 16))
    with pytest.raises(ValueError, match="floating point"):
        final_cleanup.finish(torch.zeros(1, 16, 16, 3, dtype=torch.uint8))
