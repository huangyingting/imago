from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from krea2pipe import restoration


def _psnr(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    error = (reference.float() - candidate.float()).square().mean()
    return float(-10 * torch.log10(error.clamp_min(1e-12)))


def _fixture() -> torch.Tensor:
    y = torch.linspace(0.1, 0.9, 64).view(1, 64, 1, 1)
    x = torch.linspace(0.0, 0.2, 64).view(1, 1, 64, 1)
    base = (y + x).clamp(0, 1)
    image = torch.cat((base, base * 0.85, base * 0.7), dim=-1)
    image[:, 16:48, 31:] = torch.tensor([0.8, 0.3, 0.15])
    return image


@pytest.mark.parametrize(
    "operation",
    [
        lambda image: restoration.smart_sharpen(image, amount=0),
        lambda image: restoration.wavelet_denoise(image, strength=0),
        lambda image: restoration.non_local_means(image, strength=0),
    ],
)
def test_zero_strength_is_exact_noop(operation):
    image = _fixture()
    assert operation(image) is image


@pytest.mark.parametrize(
    "operation",
    [
        restoration.smart_sharpen,
        restoration.wavelet_denoise,
        restoration.non_local_means,
    ],
)
def test_restoration_preserves_shape_dtype_device_and_batch_independence(operation):
    first = _fixture()
    second = first.flip(1)
    batch = torch.cat((first, second)).half()

    together = operation(batch)
    separate = torch.cat((operation(batch[:1]), operation(batch[1:])))

    assert together.shape == batch.shape
    assert together.dtype == batch.dtype
    assert together.device == batch.device
    assert torch.isfinite(together).all()
    assert 0 <= float(together.min()) <= float(together.max()) <= 1
    torch.testing.assert_close(together, separate, atol=2e-3, rtol=2e-3)


def test_wavelet_denoise_improves_gaussian_noise_psnr():
    clean = _fixture()
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(7)) * 0.025
    noisy = (clean + noise).clamp(0, 1)

    denoised = restoration.wavelet_denoise(noisy, strength=0.65)

    assert _psnr(clean, denoised) > _psnr(clean, noisy)


def test_non_local_means_improves_gaussian_noise_psnr():
    clean = _fixture()
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(11)) * 0.025
    noisy = (clean + noise).clamp(0, 1)

    denoised = restoration.non_local_means(
        noisy,
        strength=0.8,
        search_radius=2,
        filtering_h=0.05,
    )

    assert _psnr(clean, denoised) > _psnr(clean, noisy)


def test_smart_sharpen_increases_a_soft_edge_without_color_shift():
    clean = _fixture()
    soft = torch.nn.functional.avg_pool2d(
        clean.movedim(-1, 1),
        5,
        stride=1,
        padding=2,
    ).movedim(1, -1)

    sharpened = restoration.smart_sharpen(
        soft,
        amount=0.8,
        radius=1.2,
        threshold=0.002,
    )

    edge_before = (soft[:, :, 32] - soft[:, :, 30]).abs().mean()
    edge_after = (sharpened[:, :, 32] - sharpened[:, :, 30]).abs().mean()
    assert edge_after > edge_before


@pytest.mark.parametrize(
    ("operation", "kwargs", "message"),
    [
        (restoration.smart_sharpen, {"amount": 1.1}, "amount"),
        (restoration.wavelet_denoise, {"levels": 0}, "levels"),
        (restoration.non_local_means, {"search_radius": 6}, "search-radius"),
        (restoration.non_local_means, {"filtering_h": 0}, "filtering-h"),
    ],
)
def test_restoration_rejects_invalid_parameters(operation, kwargs, message):
    with pytest.raises(ValueError, match=message):
        operation(_fixture(), **kwargs)


@pytest.mark.parametrize(
    "image",
    [
        torch.zeros(1, 3, 8, 8),
        torch.zeros(1, 8, 8, 3, dtype=torch.uint8),
        torch.full((1, 8, 8, 3), float("nan")),
    ],
)
def test_restoration_rejects_invalid_images(image):
    with pytest.raises(ValueError):
        restoration.smart_sharpen(image)


def test_restoration_mode_maps_only_neural_modes_to_models():
    assert restoration.required_model_name("off") is None
    assert restoration.required_model_name("smart-sharpen") is None
    assert (
        restoration.required_model_name("scunet-real-psnr")
        == "scunet_color_real_psnr.pth"
    )
    assert (
        restoration.required_model_name("scunet-real-gan")
        == "scunet_color_real_gan.pth"
    )
    assert (
        restoration.required_model_name("dncnn-color-blind")
        == "dncnn_color_blind.pth"
    )


def test_restoration_apply_off_and_zero_strength_are_exact_noops():
    image = _fixture()

    assert restoration.apply(image, "off") is image
    assert restoration.apply(image, "scunet-real-psnr", 0) is image


def test_restoration_apply_blends_a_same_resolution_neural_model():
    class Model:
        architecture = SimpleNamespace(id="DnCNN")
        scale = 1
        input_channels = 3
        output_channels = 3

        def to(self, _device):
            return self

        def __call__(self, image):
            return torch.zeros_like(image)

    image = torch.full((2, 128, 128, 3), 0.8)

    output = restoration.apply(
        image,
        "dncnn-color-blind",
        0.25,
        model=Model(),
        device="cpu",
    )

    assert output.shape == image.shape
    assert output.dtype == image.dtype
    assert output.device == image.device
    torch.testing.assert_close(output, torch.full_like(image, 0.6))


def test_restoration_apply_rejects_wrong_checkpoint_architecture():
    model = SimpleNamespace(
        architecture=SimpleNamespace(id="SCUNet"),
        scale=1,
        input_channels=3,
        output_channels=3,
    )

    with pytest.raises(ValueError, match="requires a DnCNN checkpoint"):
        restoration.apply(
            torch.zeros(1, 128, 128, 3),
            "dncnn-color-blind",
            model=model,
            device="cpu",
        )


@pytest.mark.parametrize("mode", ["unknown", "", None])
def test_restoration_rejects_unknown_modes(mode):
    with pytest.raises(ValueError, match="restoration-mode"):
        restoration.apply(_fixture(), mode)
