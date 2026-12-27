import pytest
import torch

from imago import tonal_balance
from imago.color_space import rgb_to_lab


def _mean_chroma(image):
    lab = rgb_to_lab(image.movedim(-1, 1).float())
    return torch.sqrt(lab[:, 1].square() + lab[:, 2].square()).mean()


def test_finish_reaches_black_and_white_without_discarding_color():
    ramp = torch.linspace(0.08, 0.92, 256).reshape(1, 16, 16)
    image = torch.stack((ramp, ramp * 0.92, ramp * 0.76), dim=-1)
    image[:, 6:10, 6:10] = torch.tensor([0.85, 0.12, 0.08])

    result = tonal_balance.finish(image, 0, 100)

    assert result.shape == image.shape
    assert result.min().item() == pytest.approx(0)
    assert result.max().item() == pytest.approx(1)
    assert (result == 0).all(dim=-1).any()
    assert (result == 1).all(dim=-1).any()
    red = result[:, 6:10, 6:10].mean(dim=(0, 1, 2))
    assert red[0] > red[1] * 2
    assert red[0] > red[2] * 2


def test_finish_reduces_a_yellow_cast_on_near_neutral_pixels():
    ramp = torch.linspace(0.15, 0.85, 1024).reshape(1, 32, 32)
    yellow_cast = torch.stack((ramp, ramp * 0.96, ramp * 0.82), dim=-1)

    result = tonal_balance.finish(yellow_cast, 0, 100)

    assert _mean_chroma(result) < _mean_chroma(yellow_cast)


def test_finish_stretches_each_batch_item_independently():
    first = torch.linspace(0.2, 0.4, 16).reshape(1, 4, 4, 1).expand(-1, -1, -1, 3)
    second = torch.linspace(0.6, 0.8, 16).reshape(1, 4, 4, 1).expand(-1, -1, -1, 3)

    result = tonal_balance.finish(torch.cat((first, second)), 0, 100)

    assert torch.allclose(result.amin(dim=(1, 2, 3)), torch.zeros(2), atol=1e-6)
    assert torch.allclose(result.amax(dim=(1, 2, 3)), torch.ones(2), atol=1e-6)


def test_finish_handles_a_flat_image_without_dividing_by_zero():
    image = torch.full((1, 8, 8, 3), 0.4)

    result = tonal_balance.finish(image)

    assert torch.isfinite(result).all()


@pytest.mark.parametrize(
    ("black", "white", "message"),
    [
        (-0.1, 99.5, "black"),
        (5.1, 99.5, "black"),
        (0.5, 94.9, "white"),
        (0.5, 100.1, "white"),
        (float("nan"), 99.5, "black"),
        (True, 99.5, "black"),
        (0.5, float("nan"), "white"),
    ],
)
def test_finish_rejects_destructive_percentiles(black, white, message):
    with pytest.raises(ValueError, match=message):
        tonal_balance.finish(torch.zeros(1, 2, 2, 3), black, white)


def test_finish_rejects_non_rgb_layout():
    with pytest.raises(ValueError, match="BHWC RGB"):
        tonal_balance.finish(torch.zeros(1, 3, 4, 4))


@pytest.mark.parametrize("strength", [1.1, float("nan"), True])
def test_finish_rejects_invalid_neutral_strength(strength):
    with pytest.raises(ValueError, match="neutral-strength"):
        tonal_balance.finish(torch.zeros(1, 2, 2, 3), neutral_strength=strength)
