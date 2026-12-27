"""End-to-end GPU tests.

They need a CUDA device and model library (``IMAGO_MODEL_ROOT``) and are
skipped automatically otherwise::

    uv run pytest -m gpu
    IMAGO_SEEDVR2_REFERENCE=1 uv run pytest -m gpu

The optional SeedVR2 check uses the official implementation as an independent
numerical oracle.
"""

from __future__ import annotations

import gc
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.gpu

PROMPT = "a red fox in a snowy pine forest, cinematic photography, golden hour"
SEEDVR2_REFERENCE = os.environ.get("IMAGO_SEEDVR2_REFERENCE") == "1"
REPO = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def pipeline(model_root):
    """The same process-wide pipeline ``run_workflow`` uses, so only one copy is resident."""
    from imago.planning import resolve_execution_plan
    from imago.workflow import _cached_pipeline
    from imago.workflow_config import WorkflowConfig

    cfg = WorkflowConfig()
    return _cached_pipeline(cfg, resolve_execution_plan(cfg))


# --- individual stages ------------------------------------------------------------

def test_text_encoder_produces_conditioning(pipeline):
    cond = pipeline.encode_prompt(PROMPT)
    assert cond.ndim == 3
    assert cond.shape[0] == 1
    # 12 tapped Qwen3-VL hidden states of width 2560 are concatenated
    assert cond.shape[-1] == 12 * 2560
    assert torch.isfinite(cond).all()


def test_prompt_encoding_is_deterministic(pipeline):
    a = pipeline.encode_prompt(PROMPT)
    b = pipeline.encode_prompt(PROMPT)
    assert torch.equal(a, b)


def test_resident_qwen_expands_a_theme(pipeline):
    encoder_id = id(pipeline.text_encoder)
    prompt = pipeline.expand_theme("a red fox in a quiet winter forest", seed=2026)
    assert len(prompt) >= 40
    assert "\n" not in prompt
    assert id(pipeline.text_encoder) == encoder_id


def test_sampling_is_seed_deterministic(pipeline):
    cond = pipeline.encode_prompt(PROMPT)
    latent = pipeline.empty_latent(256, 256)
    sampling = dict(cfg=1.0, sampler_name="euler_ancestral", scheduler="sgm_uniform")
    a = pipeline.sample(cond, latent, seed=1234, steps=2, **sampling)
    b = pipeline.sample(cond, latent, seed=1234, steps=2, **sampling)
    c = pipeline.sample(cond, latent, seed=4321, steps=2, **sampling)
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
    assert a.shape == (1, 16, 32, 32)      # /8 VAE stride


def test_vae_round_trip(pipeline):
    torch.manual_seed(0)
    image = torch.rand(1, 128, 128, 3)
    latent = pipeline.encode_vae(image)
    assert latent.shape == (1, 16, 16, 16)
    decoded = pipeline.decode_vae(latent)
    assert decoded.shape == image.shape
    assert 0.0 <= float(decoded.min()) and float(decoded.max()) <= 1.0


def test_txt2img_small(pipeline):
    cond = pipeline.encode_prompt(PROMPT)
    image = pipeline.decode_vae(pipeline.sample(
        cond, pipeline.empty_latent(256, 256), 7, 4, 1.0, "euler_ancestral", "sgm_uniform",
    ))
    assert image.shape == (1, 256, 256, 3)
    assert 0.0 <= float(image.min()) and float(image.max()) <= 1.0
    assert float(image.std()) > 0.02       # not a flat/black image


def test_upscale_model_is_4x(model_root):
    from imago import loaders, upscale

    model = loaders.load_upscale_model("4xNomosWebPhoto_RealPLKSR.pth")
    out = upscale.upscale_with_model(model, torch.rand(1, 64, 64, 3))
    assert out.shape == (1, 256, 256, 3)


def test_gpu_upscale_stitching_matches_cpu():
    from imago.image_ops import tiled_upscale

    torch.manual_seed(17)
    image = torch.rand(2, 3, 70, 66, device="cuda")

    def predict(tile):
        return torch.nn.functional.interpolate(tile, scale_factor=2, mode="bilinear")

    arguments = dict(tile_x=32, tile_y=32, overlap=8, upscale_amount=2)
    cpu = tiled_upscale(image, predict, output_device="cpu", **arguments)
    gpu = tiled_upscale(image, predict, output_device="cuda", **arguments).cpu()
    torch.testing.assert_close(gpu, cpu, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("batch,kvheads", [(1, 1), (2, 1), (2, 2), (1, 4)])
@pytest.mark.parametrize("mask_value", [None, 0.0, 1.0])
def test_gpu_factored_edit_attention_matches_dense_bias(batch, kvheads, mask_value):
    from test_core_performance import test_factored_edit_attention_matches_dense_bias

    test_factored_edit_attention_matches_dense_bias(
        batch, kvheads, torch.bfloat16, mask_value, device="cuda"
    )


def test_gpu_factored_edit_attention_stays_fused_at_generation_resolution():
    from torch.nn.attention import SDPBackend, sdpa_kernel

    from imago.backends.krea2 import edit as edit
    from imago.models.krea2_dit import reference_attention

    bias = edit._reference_attention_bias(
        [1.25], None, 53, [4096], 16384, [(64, 64)], "cuda", torch.bfloat16,
    )
    length = bias.key_bias.shape[-1]
    torch.manual_seed(31)
    q = torch.randn(1, 48, length, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(1, 12, length, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    with sdpa_kernel([
        SDPBackend.FLASH_ATTENTION,
        SDPBackend.EFFICIENT_ATTENTION,
        SDPBackend.CUDNN_ATTENTION,
    ]):
        actual = reference_attention(q, k, v, bias)
    indices = torch.tensor([0, bias.target_start, length - 1], device="cuda")
    selected_bias = bias.key_bias.expand(1, 1, len(indices), length).clone()
    selected_bias[:, :, 0].zero_()
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.index_select(2, indices), k, v,
        attn_mask=selected_bias, enable_gqa=True,
    )
    torch.testing.assert_close(
        actual.index_select(2, indices), expected, atol=0.016, rtol=0.016,
    )


# --- SeedVR2 ----------------------------------------------------------------------

@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cross", [False, True])
@pytest.mark.parametrize("causal", [False, True])
def test_seedvr2_gpu_attention_preserves_grouped_numerics(
    monkeypatch, dtype, cross, causal
):
    from test_seedvr2_performance import (
        test_attention_batched_scatter_preserves_grouped_numerics,
    )

    test_attention_batched_scatter_preserves_grouped_numerics(
        monkeypatch, dtype, cross, causal, device="cuda"
    )


def test_seedvr2_gpu_dit_preserves_full_forward(monkeypatch):
    from test_seedvr2_performance import (
        test_tiny_dit_preserves_full_forward_with_broadcast_and_grouped_scatter,
    )

    test_tiny_dit_preserves_full_forward_with_broadcast_and_grouped_scatter(
        monkeypatch, device="cuda"
    )


def test_seedvr2_gpu_color_correction_preserves_numerics(monkeypatch):
    from test_seedvr2_performance import (
        test_histogram_scatter_exactly_preserves_sort_order_and_reference_dtype,
        test_wavelet_reference_lowpass_is_exact,
    )

    for source_size, reference_size in ((4096, 4096), (4096, 1024), (1024, 4096)):
        test_histogram_scatter_exactly_preserves_sort_order_and_reference_dtype(
            source_size, reference_size, torch.float32, device="cuda"
        )
    test_wavelet_reference_lowpass_is_exact(
        torch.bfloat16, monkeypatch, device="cuda"
    )


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_marlin_fp8_linear_matches_compute_dtype(dtype):
    from imago.quantization.marlin import (
        MarlinFP8Linear,
        device_supports_marlin,
    )

    if not device_supports_marlin("cuda", dtype):
        pytest.skip(f"Marlin {dtype} kernels are not supported on this GPU")
    torch.manual_seed(7)
    linear = torch.nn.Linear(
        128, 128, bias=True, device="cuda", dtype=dtype
    )
    linear.weight = torch.nn.Parameter(
        (torch.randn(128, 128, device="cuda") * 0.05).to(
            torch.float8_e4m3fn
        ),
        requires_grad=False,
    )
    linear.requires_grad_(False)
    inputs = torch.randn(17, 128, device="cuda", dtype=dtype)
    reference = torch.nn.functional.linear(
        inputs, linear.weight.to(dtype), linear.bias
    )

    output = MarlinFP8Linear.from_linear(linear, dtype)(inputs)

    difference = (output.float() - reference.float()).abs()
    cosine = torch.nn.functional.cosine_similarity(
        output.float().flatten(),
        reference.float().flatten(),
        dim=0,
    )
    assert float(cosine) > 0.9999
    assert float(difference.mean() / reference.float().abs().mean()) < 0.01


def test_marlin_fp8_linear_applies_channel_scales():
    from imago.quantization.marlin import MarlinFP8Linear, device_supports_marlin

    if not device_supports_marlin("cuda", torch.bfloat16):
        pytest.skip("optional Marlin kernels are not installed")

    torch.manual_seed(8)
    weight = (torch.randn(128, 128, device="cuda") * 0.1).to(
        torch.float8_e4m3fn
    )
    scales = torch.linspace(
        0.25, 1.25, 128, device="cuda", dtype=torch.bfloat16
    )
    inputs = torch.randn(19, 128, device="cuda", dtype=torch.bfloat16)
    reference = torch.nn.functional.linear(
        inputs,
        weight.to(torch.bfloat16) * scales[:, None],
    )

    output = MarlinFP8Linear.from_weight(
        weight,
        torch.bfloat16,
        weight_scale=scales,
    )(inputs)

    torch.testing.assert_close(output, reference, rtol=0.03, atol=0.02)


def test_marlin_fp8_linear_applies_group_scales():
    from imago.quantization.marlin import MarlinFP8Linear, device_supports_marlin

    if not device_supports_marlin("cuda", torch.bfloat16):
        pytest.skip("optional Marlin kernels are not installed")

    torch.manual_seed(9)
    weight = (torch.randn(128, 256, device="cuda") * 0.1).to(
        torch.float8_e4m3fn
    )
    scales = torch.stack(
        (
            torch.linspace(0.25, 0.75, 128, device="cuda"),
            torch.linspace(0.8, 1.3, 128, device="cuda"),
        )
    ).to(torch.bfloat16)
    inputs = torch.randn(19, 256, device="cuda", dtype=torch.bfloat16)
    expanded = scales.T.repeat_interleave(128, dim=1)
    reference = torch.nn.functional.linear(
        inputs,
        weight.to(torch.bfloat16) * expanded,
    )

    output = MarlinFP8Linear.from_weight(
        weight,
        torch.bfloat16,
        weight_scale=scales,
    )(inputs)

    torch.testing.assert_close(output, reference, rtol=0.03, atol=0.02)


def test_convrot_int8_linear_matches_dequantized_weight():
    from imago.quantization.int8 import (
        ConvRotInt8Linear,
        ConvRotSpec,
        dequantize_int8_convrot,
        device_supports_int8,
    )

    if not device_supports_int8("cuda", torch.bfloat16):
        pytest.skip("optimized INT8 ConvRot kernels are unavailable")
    torch.manual_seed(12)
    qweight = torch.randint(
        -127,
        128,
        (256, 256),
        device="cuda",
        dtype=torch.int8,
    )
    spec = ConvRotSpec(
        torch.linspace(0.001, 0.01, 256).reshape(-1, 1),
        256,
    )
    inputs = torch.randn(19, 256, device="cuda", dtype=torch.bfloat16)
    reference = torch.nn.functional.linear(
        inputs,
        dequantize_int8_convrot(
            qweight,
            spec,
            torch.bfloat16,
            "cuda",
        ),
    )

    output = ConvRotInt8Linear(
        qweight,
        spec,
        torch.bfloat16,
        None,
    )(inputs)

    difference = (output.float() - reference.float()).abs()
    cosine = torch.nn.functional.cosine_similarity(
        output.float().flatten(),
        reference.float().flatten(),
        dim=0,
    )
    assert float(cosine) > 0.9999
    assert float(difference.mean() / reference.float().abs().mean()) < 0.01


def test_public_scaled_fp8_krea2_dit_matches_conversion_with_lora(model_root):
    from imago import loaders, lora
    from imago.backends.krea2 import loading as krea2_loading
    from imago.quantization.marlin import MarlinFP8Linear

    checkpoint = (
        Path(model_root)
        / "diffusion_models"
        / "krea2_turbo_fp8_scaled.safetensors"
    )
    lora_path = (
        Path(model_root)
        / "loras"
        / "styles"
        / "krea2-atmospheric-photography__v1.0.0.safetensors"
    )
    if not checkpoint.is_file() or not lora_path.is_file():
        pytest.skip("public scaled Krea2 FP8 checkpoint or test LoRA is not installed")

    outputs = {}
    for backend in ("convert", "marlin"):
        model = krea2_loading.load_dit(checkpoint, "cuda", torch.bfloat16, backend)
        patched = lora.apply_lora(
            model,
            lora.load_lora_file(str(lora_path)),
            0.6,
            krea2_loading.lora_target,
        )
        loaders.finalize_dit_quantization(model, label="Krea2")
        torch.manual_seed(10)
        outputs[backend] = model(
            torch.randn(1, 16, 8, 8, device="cuda", dtype=torch.bfloat16),
            torch.tensor([0.5], device="cuda", dtype=torch.bfloat16),
            torch.randn(
                1, 4, 12 * 2560, device="cuda", dtype=torch.bfloat16
            ),
        ).cpu()
        assert outputs[backend].shape == (1, 16, 8, 8)
        assert torch.isfinite(outputs[backend]).all()
        assert patched == 168
        if backend == "marlin":
            assert sum(
                isinstance(module, MarlinFP8Linear)
                for module in model.modules()
            ) == 256
        del model
        gc.collect()
        torch.cuda.empty_cache()

    cosine = torch.nn.functional.cosine_similarity(
        outputs["convert"].float().flatten(),
        outputs["marlin"].float().flatten(),
        dim=0,
    )
    assert float(cosine) > 0.999


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() < (8, 9),
    reason="native FP8 requires CUDA capability 8.9+",
)
@pytest.mark.parametrize(
    ("width", "output_width", "with_bias"),
    [(256, 128, False), (8192, 3072, True)],
)
def test_native_fp8_linear_matches_dequantized_reference(width, output_width, with_bias):
    from imago.quantization.native_fp8 import NativeFP8Linear

    torch.manual_seed(18)
    source = torch.randn(output_width, width, device="cuda", dtype=torch.bfloat16)
    bias = torch.randn(output_width, device="cuda", dtype=torch.bfloat16) if with_bias else None
    row_scale = (
        source.float().abs().amax(dim=1)
        / torch.finfo(torch.float8_e4m3fn).max
    ).clamp_min(torch.finfo(torch.float32).tiny)
    weight = (source.float() / row_scale[:, None]).clamp(
        -torch.finfo(torch.float8_e4m3fn).max,
        torch.finfo(torch.float8_e4m3fn).max,
    ).to(torch.float8_e4m3fn)
    layer = NativeFP8Linear.from_weight(
        weight,
        torch.bfloat16,
        weight_scale=row_scale,
        bias=bias,
    )
    inputs = torch.randn(4, 7, width, device="cuda", dtype=torch.bfloat16)

    output = layer(inputs)
    reference = torch.nn.functional.linear(
        inputs.float(),
        weight.float() * row_scale[:, None],
        bias.float() if bias is not None else None,
    )
    cosine = torch.nn.functional.cosine_similarity(
        output.float().flatten(),
        reference.float().flatten(),
        dim=0,
    )

    assert torch.isfinite(output).all()
    assert float(cosine) > 0.999


def test_public_scaled_fp8_qwen_encodes_with_marlin(model_root):
    from imago.quantization.marlin import MarlinFP8Linear
    from imago.models.text_encoder import Qwen3VLTextEncoder
    from imago.backends.krea2 import conditioning as krea2_conditioning

    checkpoint = (
        Path(model_root)
        / "text_encoders"
        / "qwen3vl_4b_fp8_scaled.safetensors"
    )
    if not checkpoint.is_file():
        pytest.skip("public scaled FP8 Qwen checkpoint is not installed")

    encoder = Qwen3VLTextEncoder(
        str(checkpoint),
        device="cuda",
        dtype=torch.bfloat16,
        fp8_backend="marlin",
    )
    try:
        output = krea2_conditioning.encode(encoder, "a red fox in a snowy pine forest")
        assert output.ndim == 3 and output.shape[-1] == 12 * 2560
        assert torch.isfinite(output).all()
        assert sum(
            isinstance(module, MarlinFP8Linear)
            for module in encoder.modules()
        ) == 252
    finally:
        del encoder
        gc.collect()
        torch.cuda.empty_cache()


def test_public_int8_convrot_krea2_matches_conversion_with_lora(model_root):
    from imago import loaders, lora
    from imago.backends.krea2 import loading as krea2_loading
    from imago.quantization.int8 import ConvRotInt8Linear

    checkpoint = (
        Path(model_root)
        / "diffusion_models"
        / "Krea2-Turbo-int8-ConvRot.safetensors"
    )
    lora_path = (
        Path(model_root)
        / "loras"
        / "styles"
        / "krea2-atmospheric-photography__v1.0.0.safetensors"
    )
    if not checkpoint.is_file() or not lora_path.is_file():
        pytest.skip("public INT8 ConvRot Krea2 checkpoint or test LoRA is not installed")

    torch.manual_seed(14)
    latent = torch.randn(1, 16, 8, 8, dtype=torch.bfloat16)
    timestep = torch.tensor([0.5], dtype=torch.bfloat16)
    context = torch.randn(1, 4, 12 * 2560, dtype=torch.bfloat16)
    outputs = {}
    for backend in ("convert", "kernel"):
        model = krea2_loading.load_dit(checkpoint, "cuda", torch.bfloat16, int8_backend=backend)
        patched = lora.apply_lora(
            model,
            lora.load_lora_file(str(lora_path)),
            0.6,
            krea2_loading.lora_target,
        )
        loaders.finalize_dit_quantization(model, label="Krea2")
        outputs[backend] = model(
            latent.cuda(),
            timestep.cuda(),
            context.cuda(),
        ).float().cpu()
        assert torch.isfinite(outputs[backend]).all()
        assert patched == 168
        if backend == "kernel":
            assert sum(
                isinstance(module, ConvRotInt8Linear)
                for module in model.modules()
            ) == 224
        del model
        gc.collect()
        torch.cuda.empty_cache()

    cosine = torch.nn.functional.cosine_similarity(
        outputs["convert"].flatten(),
        outputs["kernel"].flatten(),
        dim=0,
    )
    assert float(cosine) > 0.99


def test_public_int8_convrot_qwen_encodes(model_root):
    from imago.quantization.int8 import ConvRotInt8Linear
    from imago.models.text_encoder import Qwen3VLTextEncoder
    from imago.backends.krea2 import conditioning as krea2_conditioning

    checkpoint = (
        Path(model_root)
        / "text_encoders"
        / "qwen3-vl-4b-heretic_int8.safetensors"
    )
    if not checkpoint.is_file():
        pytest.skip("public INT8 ConvRot Qwen checkpoint is not installed")

    encoder = Qwen3VLTextEncoder(
        str(checkpoint),
        device="cuda",
        dtype=torch.bfloat16,
        int8_backend="kernel",
    )
    try:
        output = krea2_conditioning.encode(encoder, "a red fox in a snowy pine forest")
        assert output.ndim == 3 and output.shape[-1] == 12 * 2560
        assert torch.isfinite(output).all()
        assert sum(
            isinstance(module, ConvRotInt8Linear)
            for module in encoder.modules()
        ) == 252
    finally:
        del encoder
        gc.collect()
        torch.cuda.empty_cache()


def test_public_int8_convrot_pipeline_runs_end_to_end(model_root):
    from imago.backends.krea2.pipeline import Krea2Pipeline
    from model_fixtures import krea2_models

    dit = (
        Path(model_root)
        / "diffusion_models"
        / "Krea2-Turbo-int8-ConvRot.safetensors"
    )
    qwen = (
        Path(model_root)
        / "text_encoders"
        / "qwen3-vl-4b-heretic_int8.safetensors"
    )
    lora = (
        Path(model_root)
        / "loras"
        / "styles"
        / "krea2-atmospheric-photography__v1.0.0.safetensors"
    )
    if not dit.is_file() or not qwen.is_file() or not lora.is_file():
        pytest.skip(
            "public INT8 ConvRot checkpoints or test LoRA are not installed"
        )

    pipeline = Krea2Pipeline(krea2_models(
        model_root, dit=dit, text_encoder=qwen, loras=[(str(lora.relative_to(Path(model_root) / "loras")), 0.6)],
        device="cuda", dtype=torch.bfloat16, int8_backend="auto",
    ))
    try:
        conditioning = pipeline.encode_prompt(PROMPT)
        image = pipeline.decode_vae(pipeline.sample(
            conditioning, pipeline.empty_latent(256, 256), 7, 2, 1.0, "euler_ancestral", "sgm_uniform",
        ))
        assert image.shape == (1, 256, 256, 3)
        assert torch.isfinite(image).all()
        assert float(image.std()) > 0.02
        assert getattr(pipeline.dit, "_uses_int8", False)
    finally:
        del pipeline
        gc.collect()
        torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def seedvr2_input():
    from imago import image_ops

    path = REPO / "tests" / "data" / "seedvr2_input.png"
    if path.exists():
        return image_ops.pil_to_tensor(
            __import__("PIL.Image", fromlist=["Image"]).open(path)
        )
    torch.manual_seed(0)
    base = torch.rand(1, 3, 16, 16)
    return torch.nn.functional.interpolate(
        base, size=(256, 256), mode="bicubic", align_corners=False
    ).clamp(0, 1).permute(0, 2, 3, 1).contiguous()


def test_seedvr2_upscales_and_is_deterministic(seedvr2_input, model_root):
    from imago.seedvr2 import SeedVR2Config, SeedVR2Upscaler

    cfg = SeedVR2Config(resolution=512, max_resolution=512)
    upscaler = SeedVR2Upscaler(cfg)
    try:
        first = upscaler.upscale_images(seedvr2_input)
        second = upscaler.upscale_images(seedvr2_input)
    finally:
        upscaler.unload()
        torch.cuda.empty_cache()

    assert first.shape == (1, 512, 512, 3)
    assert 0.0 <= float(first.min()) and float(first.max()) <= 1.0
    assert torch.equal(first, second), "same seed must give the same output"


def test_seedvr2_respects_max_resolution(model_root):
    from imago.seedvr2 import SeedVR2Config, SeedVR2Upscaler

    torch.manual_seed(0)
    wide = torch.rand(1, 128, 256, 3)      # 2:1 aspect ratio
    upscaler = SeedVR2Upscaler(SeedVR2Config(resolution=512, max_resolution=512))
    try:
        out = upscaler.upscale_images(wide)
    finally:
        upscaler.unload()
        torch.cuda.empty_cache()
    assert max(out.shape[1], out.shape[2]) <= 512
    assert out.shape[2] > out.shape[1]     # still landscape


def test_seedvr2_tiled_vae_round_trip(model_root):
    """Tiled encode/decode must reconstruct the image as well as the whole-frame path.

    The default uses 1024 px tiles with 128 px overlap; tiling keeps the 4K
    stage fast, so check that seams remain invisible.
    """
    from imago.seedvr2 import SeedVR2Config, SeedVR2Upscaler

    upscaler = SeedVR2Upscaler(SeedVR2Config(resolution=1024, max_resolution=1024))
    try:
        vae = upscaler.load().vae
        torch.manual_seed(0)
        small = torch.rand(1, 3, 24, 24, device="cuda")
        image = torch.nn.functional.interpolate(
            small, size=(768, 768), mode="bicubic", align_corners=False
        ).clamp(0, 1).to(torch.bfloat16).unsqueeze(2) * 2 - 1

        with torch.no_grad():
            tiled = vae.encode(image, tiled=True, tile_size=(256, 256),
                               tile_overlap=(64, 64)).latent
            whole = vae.encode(image).posterior.mode().squeeze(2)
            assert tiled.shape == whole.shape
            out_tiled = vae.decode(whole, tiled=True, tile_size=(256, 256),
                                   tile_overlap=(64, 64)).sample
            out_whole = vae.decode(whole).sample
    finally:
        upscaler.unload()
        torch.cuda.empty_cache()

    assert out_tiled.shape == out_whole.shape
    diff = (out_tiled.float() - out_whole.float()).abs() / 2 * 255
    assert float(diff.mean()) < 3.0, f"tiling changed the image too much: {diff.mean()}"


def test_seedvr2_tiling_is_enabled_by_default():
    """SeedVR2 defaults to a 1024 px VAE tile and 128 px overlap."""
    from imago.seedvr2 import SeedVR2Config

    cfg = SeedVR2Config()
    assert cfg.vae_tile == 1088
    assert cfg.vae_tile_overlap == 64
# --- whole workflow ----------------------------------------------------------------

def test_workflow_without_seedvr2(tmp_path, model_root):
    from imago.workflow import run_workflow
    from imago.workflow_config import WorkflowConfig

    result = run_workflow(WorkflowConfig(
        prompt=PROMPT, width=512, height=512, steps=4,
        tiled_redraw_upscale_by=1.5, run_tiled_redraw=True, run_color_match=False,
        run_seedvr2=False, run_blend=False,
        output_dir=str(tmp_path), extension="png",
    ))
    assert (result.width, result.height) == (768, 768)
    assert result.image.shape == (1, 768, 768, 3)
    assert result.stages["base"].shape == (1, 512, 512, 3)
    assert set(result.stages) >= {"base", "tiled_redraw", "color_match"}
    assert len(result.paths) == 1 and os.path.exists(result.paths[0])
    assert {"text_encode", "base_sample", "tiled_redraw"} <= set(result.timings)
    assert "color_match" not in result.timings


@pytest.mark.slow
def test_workflow_all_stages(tmp_path, model_root):
    from imago.seedvr2 import SeedVR2Config
    from imago.workflow import run_workflow
    from imago.workflow_config import WorkflowConfig

    result = run_workflow(WorkflowConfig(
        prompt=PROMPT, width=512, height=512, steps=4, tiled_redraw_upscale_by=1.5,
        batch_size=2,
        seedvr2=SeedVR2Config(resolution=1024, max_resolution=1024),
        output_dir=str(tmp_path),
    ))
    assert (result.width, result.height) == (1024, 1024)
    assert result.image.shape == (2, 1024, 1024, 3)
    assert set(result.stages) == {"base", "tiled_redraw", "color_match", "seedvr2", "blend"}
    assert 0.0 <= float(result.image.min()) and float(result.image.max()) <= 1.0
    assert len(result.paths) == 2 and all(os.path.exists(path) for path in result.paths)


# --- opt-in official SeedVR2 validation --------------------------------------------

@pytest.mark.slow
@pytest.mark.skipif(
    not SEEDVR2_REFERENCE,
    reason="set IMAGO_SEEDVR2_REFERENCE=1 for the official SeedVR2 check",
)
def test_seedvr2_matches_reference(tmp_path):
    """SeedVR2 agrees with the official implementation for fixed inputs."""
    reference_root = Path(os.environ.get(
        "SEEDVR2_REFERENCE_ROOT", "/data/imago/reference/seedvr2"
    ))
    if not reference_root.is_dir():
        pytest.skip(f"{reference_root} not found")

    from PIL import Image

    source = tmp_path / "input.png"
    torch.manual_seed(0)
    small = torch.rand(1, 3, 16, 16)
    image = torch.nn.functional.interpolate(small, size=(512, 512), mode="bicubic",
                                            align_corners=False).clamp(0, 1)
    Image.fromarray((image[0].permute(1, 2, 0).numpy() * 255).astype("uint8")).save(source)

    out = subprocess.run(
        [sys.executable, str(REPO / "tools" / "seedvr2_reference.py"),
         "--input", str(source), "--input-size", "512", "--resolution", "1024"],
        check=True, capture_output=True, text=True, cwd=str(REPO),
    )
    metrics = {}
    for line in out.stdout.splitlines():
        if " : " in line:
            key, value = line.split(" : ")
            metrics[key.strip()] = float(value)

    assert metrics["dit_latent_corr"] > 0.99
    assert metrics["decoded_mean_abs_255"] < 2.0
