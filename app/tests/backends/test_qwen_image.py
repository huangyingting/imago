"""Unit tests for Qwen-Image-2.1 backend, model math, editing, and RGBA output."""

from __future__ import annotations

from pathlib import Path

from PIL import Image
import pytest
import torch

from imago.backends.qwen_image import (
    QWEN_IMAGE21_SHIFT_TERMINAL,
    build_qwen_schedule,
    dynamic_shift_mu,
    prepare_reference_image,
    prompt_requests_alpha,
    stretch_sigmas_to_terminal,
)
from imago.backends.qwen_image_contract import (
    DEFAULT_QWEN_IMAGE_NEGATIVE_PROMPT,
    REMOVE_BACKGROUND_PROMPT,
)
from imago.backends.registry import descriptor_for, get_backend
from imago.backends.render_planning import guidance_plan
from imago.bundles import declared_bundle
from imago.image_ops import pil_to_tensor
from imago.image_output import save_image_batch
from imago.jobs import SubmittedJobQueue
from imago.job_requests import InvalidJobRequest
from imago.models.qwen_image21 import (
    PrefixKVCache,
    QwenImage21Transformer2DModel,
    process_latent_in,
    process_latent_out,
)
from imago.planning import resolve_execution_plan
from imago.storage import outputs
from imago.workflow_config import WorkflowConfig


def _write_png(path: Path, size: tuple[int, int] = (640, 480), *, rgba: bool = False) -> Path:
    mode = "RGBA" if rgba else "RGB"
    color = (120, 40, 200, 128) if rgba else (120, 40, 200)
    Image.new(mode, size, color).save(path, format="PNG")
    return path


def test_qwen_image_descriptor_and_bundle_metadata():
    desc = descriptor_for("qwen_image")
    assert desc.backend_id == "qwen_image"
    assert desc.output_alpha is True
    assert desc.resolution.multiple == 32
    assert [mode.id for mode in desc.reference_modes] == ["instruction", "remove_background"]
    instruction = desc.reference_mode("instruction")
    assert [(role.role, role.min, role.max) for role in instruction.roles] == [
        ("source", 1, 1), ("reference", 0, 9),
    ]
    assert desc.reference_mode("remove_background").alpha_output is True
    assert "text_to_image" in desc.tasks
    assert "edit" in desc.tasks
    assert "refine" in desc.tasks

    bundle = declared_bundle("qwen-image-21")
    assert bundle is not None
    assert bundle.backend == "qwen_image"
    roles = {c.role: c.asset for c in bundle.components}
    assert roles["dit"] == "diffusion_models/qwen_image/qwen-image-2.1__bf16.safetensors"
    assert roles["text_encoder"] == "text_encoders/qwen3-vl-8b__bf16.safetensors"
    assert roles["vae"] == "vae/qwen-image-64ch-rgba__f32.safetensors"


def test_qwen_image_canvas_and_reference_sizing():
    edit_canvas_dimensions = get_backend("qwen_image").edit_canvas_dimensions
    assert edit_canvas_dimensions(1920, 1080, 1024) == (1376, 768)
    assert edit_canvas_dimensions(1000, 1000, 0) == (992, 992)
    assert edit_canvas_dimensions(1000, 2000, 2048)[0] % 32 == 0
    assert edit_canvas_dimensions(1000, 2000, 2048)[1] % 32 == 0

    rgba = pil_to_tensor(Image.new("RGBA", (640, 480), (10, 20, 30, 128)), keep_alpha=True)
    vlm_rgb, prepared = prepare_reference_image(rgba, resolution=512)
    assert vlm_rgb.shape[-1] == 3
    assert prepared.shape[0] == 1
    assert prepared.shape[3] == 4
    assert prepared.shape[1] % 32 == 0 and prepared.shape[2] % 32 == 0
    assert abs(float(prepared[..., 3].mean()) - 128 / 255.0) < 0.02

    rgb = pil_to_tensor(Image.new("RGB", (640, 480), (10, 20, 30)), keep_alpha=True)
    _, prepared_rgb = prepare_reference_image(rgb, resolution=512)
    assert prepared_rgb.shape[3] == 4
    assert float(prepared_rgb[..., 3].min()) == pytest.approx(1.0)


@pytest.mark.parametrize("resolution", [None, 0, 512, 1024, 1328, 2048])
def test_qwen_source_canvas_is_the_prepared_reference_size(resolution):
    """The request builders size a source-canvas render with
    ``edit_canvas_dimensions``; Qwen once took the canvas from its prepared
    reference instead, so both must agree for every source and resolution."""
    edit_canvas_dimensions = get_backend("qwen_image").edit_canvas_dimensions
    for width, height in ((64, 64), (200, 136), (640, 480), (1000, 500), (1080, 1920), (3000, 1999), (5000, 900)):
        _, prepared = prepare_reference_image(torch.zeros(1, height, width, 3), resolution=resolution)
        assert edit_canvas_dimensions(width, height, resolution) == (prepared.shape[2], prepared.shape[1])


def test_prompt_requests_alpha_detection():
    assert prompt_requests_alpha("Remove the background, and output a PNG image")
    assert prompt_requests_alpha("导出透明背景贴纸")
    assert not prompt_requests_alpha("A cozy autumn cabin in the woods")


def test_qwen_image_latent_norm_roundtrip():
    x = torch.randn(1, 64, 1, 4, 4, dtype=torch.float32)
    normed = process_latent_in(x)
    restored = process_latent_out(normed)
    assert torch.allclose(x, restored, atol=1e-5)


def test_qwen_image_transformer_t2i_and_prefix_kv_cache_parity():
    torch.manual_seed(0)
    model = QwenImage21Transformer2DModel(
        in_channels=64,
        out_channels=64,
        num_layers=2,
        attention_head_dim=32,
        num_attention_heads=4,
        context_in_dim=64,
        axes_dims_rope=(8, 12, 12),
        mlp_ratio=2,
    ).eval()

    x = torch.randn(1, 64, 4, 4)
    t = torch.tensor([0.5])
    ctx = torch.randn(1, 10, 64)

    with torch.no_grad():
        out_t2i = model(x, t, ctx)
    assert out_t2i.shape == x.shape

    ref1 = torch.randn(1, 64, 2, 2)
    ref2 = torch.randn(1, 64, 2, 4)
    slots = (3, 7)

    with torch.no_grad():
        uncached = model(x, t, ctx, ref_latents=[ref1, ref2], image_slots=slots)

        cache = PrefixKVCache()
        cached_step1 = model(
            x, t, ctx, ref_latents=[ref1, ref2], image_slots=slots,
            prefix_cache=cache, cache_key="pos",
        )
        assert cache.get("pos") is not None

        t2 = torch.tensor([0.25])
        x2 = torch.randn(1, 64, 4, 4)
        uncached_step2 = model(x2, t2, ctx, ref_latents=[ref1, ref2], image_slots=slots)
        cached_step2 = model(
            x2, t2, ctx, ref_latents=[ref1, ref2], image_slots=slots,
            prefix_cache=cache, cache_key="pos",
        )

    assert torch.allclose(uncached, cached_step1, atol=1e-4)
    assert torch.allclose(uncached_step2, cached_step2, atol=1e-4)

    # Fused QKV must be numerically identical to unfused to_q/to_k/to_v.
    model.optimize_for_inference(int8_turbo=False)
    with torch.no_grad():
        fused_cache = PrefixKVCache()
        fused_step1 = model(
            x, t, ctx, ref_latents=[ref1, ref2], image_slots=slots,
            prefix_cache=fused_cache, cache_key="pos",
        )
        fused_step2 = model(
            x2, t2, ctx, ref_latents=[ref1, ref2], image_slots=slots,
            prefix_cache=fused_cache, cache_key="pos",
        )
    assert torch.allclose(uncached, fused_step1, atol=1e-4)
    assert torch.allclose(uncached_step2, fused_step2, atol=1e-4)


def test_qwen_image_planning_and_validation(tmp_path: Path):
    src = _write_png(tmp_path / "src.png", (640, 480))
    cfg = WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="qwen_image/qwen-image-2.1__bf16.safetensors",
        prompt="Edit <image1>",
        width=1024,
        height=1024,
        steps=25,
        cfg=1.0,
        sampler_name="euler",
        scheduler="simple",
        loras=[],
        decode_vae_name=None,
    ).with_references("instruction", (("source", str(src), ""),))
    plan = resolve_execution_plan(cfg)
    assert plan.render.foundation.backend_id == "qwen_image"
    assert plan.render.conditioning.protocol == "edit"
    assert plan.render.denoise.program_id == "qwen-image-2.1"

    bad_size = WorkflowConfig(prompt_adherence_strength=0.0, 
        dit_model_name="qwen_image/qwen-image-2.1__bf16.safetensors",
        prompt="hi",
        width=1000,
        height=1024,
        steps=25,
        cfg=1.0,
        sampler_name="euler",
        scheduler="simple",
        loras=[],
        decode_vae_name=None,
    )
    with pytest.raises(ValueError, match="multiples of 32"):
        resolve_execution_plan(bad_size)


def test_qwen_image_job_queue_multi_ref_and_remove_background(tmp_path: Path):
    refs_dir = tmp_path / "refs"
    refs_dir.mkdir()
    ref_paths = {
        f"ref{i}": _write_png(refs_dir / f"ref{i}.png", (640, 480))
        for i in range(1, 12)
    }

    models_root = tmp_path / "models"
    for rel in (
        "diffusion_models/qwen_image/qwen-image-2.1__bf16.safetensors",
        "text_encoders/qwen3-vl-8b__bf16.safetensors",
        "vae/qwen-image-64ch-rgba__f32.safetensors",
    ):
        p = models_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stub")

    queue = SubmittedJobQueue(tmp_path / "jobs.sqlite3")
    base = WorkflowConfig(prompt_adherence_strength=0.0, 
        model_root=str(models_root),
        dit_model_name="qwen_image/qwen-image-2.1__bf16.safetensors",
        width=1024,
        height=1024,
        steps=25,
        cfg=1.0,
        sampler_name="euler",
        scheduler="simple",
        loras=[],
        decode_vae_name=None,
    )

    # Multi-image edit (3 references total) preserves all IDs in active_reference_ids
    job = queue.submit(
        {
            "prompt": "Combine <image1>, <image2>, and <image3>",
            "params": {"model": "qwen_image/qwen-image-2.1__bf16.safetensors"},
            "references": {
                "mode": "instruction",
                "images": {"source": ["ref1"], "reference": ["ref2", "ref3"]},
                "resolution": 1024,
                "use_source_size": True,
            },
        },
        base_config=base,
        identity_resolver=lambda rid: ref_paths[rid],
    )
    assert queue.active_reference_ids() >= {"ref1", "ref2", "ref3"}
    job_json = job.as_json()
    assert job_json["request"]["references"]["images"]["reference"] == ["ref2", "ref3"]
    assert job_json["request"]["references"]["resolution"] == 1024
    assert job_json["request"]["references"]["use_source_size"] is True

    # The instruction mode takes one source and at most nine more references.
    with pytest.raises(InvalidJobRequest, match="at most 9 'reference'"):
        queue.submit(
            {
                "prompt": "Too many images",
                "params": {"model": "qwen_image/qwen-image-2.1__bf16.safetensors"},
                "references": {
                    "mode": "instruction",
                    "images": {"source": ["ref1"], "reference": [f"ref{i}" for i in range(2, 12)]},
                },
            },
            base_config=base,
            identity_resolver=lambda rid: ref_paths[rid],
        )

    # One-click remove_background accepts blank prompt and forces PNG output
    rb_job = queue.submit(
        {
            "prompt": "",
            "params": {"model": "qwen_image/qwen-image-2.1__bf16.safetensors"},
            "references": {
                "mode": "remove_background",
                "images": {"source": ["ref1"]},
                "resolution": 1024,
                "use_source_size": True,
            },
            "output": {"subdir": "", "format": "jpg"},
        },
        base_config=base,
        identity_resolver=lambda rid: ref_paths[rid],
    )
    rb_json = rb_job.as_json()
    assert rb_json["request"]["prompt"] == REMOVE_BACKGROUND_PROMPT
    assert rb_json["effective"]["output"]["format"] == "png"


def test_save_image_batch_promotes_rgba_to_png(tmp_path: Path):
    rgba = torch.zeros((1, 32, 32, 4), dtype=torch.float32)
    rgba[..., 0] = 1.0
    rgba[:, :16, :, 3] = 1.0
    rgba[:, 16:, :, 3] = 0.0

    saved = save_image_batch(rgba, str(tmp_path), filename="cutout", extension="jpg")
    assert len(saved) == 1
    out_path = outputs.target(tmp_path)[0].root / saved[0]
    assert out_path.suffix == ".png"
    with Image.open(out_path) as img:
        assert img.mode == "RGBA"
        assert img.getpixel((4, 4))[3] == 255
        assert img.getpixel((4, 24))[3] == 0


class _RecordingVAE:
    def __init__(self):
        self.calls = []

    def decode(self, z):
        self.calls.append(tuple(z.shape[-2:]))
        batch, _, frames, height, width = z.shape
        return type("Out", (), {"sample": torch.zeros(batch, 4, frames, height * 16, width * 16)})()


@pytest.mark.parametrize("free_gib, one_pass", [(64, True), (8, False)])
def test_qwen_decode_goes_straight_to_tiled_when_free_memory_is_short(monkeypatch, free_gib, one_pass):
    """A 2048x2048 one-pass decode needs ~27 GiB; with less free memory it is
    decoded in 1024 px tiles without a doomed one-pass attempt."""

    from imago.backends.qwen_image import QwenImageModels, QwenImageRuntime
    from imago import vae_decode

    # The decision only needs the device's free memory, so the decode runs on
    # the CPU with that reading faked.
    runtime = QwenImageRuntime(QwenImageModels(
        dit=Path("dit"), text_encoder=Path("te"), vae=Path("vae"), device="cpu", dtype=torch.float32,
    ))
    runtime.install("vae", vae := _RecordingVAE())
    monkeypatch.setattr(vae_decode, "available_cuda_bytes", lambda _device: free_gib * 1024**3)

    decoded = runtime.decode_vae(torch.zeros(1, 64, 128, 128), preserve_alpha=True)

    assert decoded.shape == (1, 2048, 2048, 4)
    if one_pass:
        assert vae.calls == [(128, 128)]
    else:
        assert len(vae.calls) > 1 and all(h <= 64 and w <= 64 for h, w in vae.calls)


def test_qwen_normalizes_and_denormalizes_latents_in_float32():
    """Like every model, Qwen normalizes the VAE's latents in float32 and
    casts once: a BF16 model rounds neither side twice."""
    from types import SimpleNamespace

    from imago.backends.qwen_image import QwenImageModels, QwenImageRuntime

    runtime = QwenImageRuntime(QwenImageModels(
        dit=Path("dit"), text_encoder=Path("te"), vae=Path("vae"), device="cpu", dtype=torch.bfloat16,
    ))
    raw = torch.randn(1, 64, 2, 2).to(torch.bfloat16)
    decoded = []

    class VAE(torch.nn.Module):
        def encode(self, _pixels):
            return SimpleNamespace(latent_dist=SimpleNamespace(mode=lambda: raw.unsqueeze(2)))

        def decode(self, latent):
            decoded.append(latent)
            return SimpleNamespace(sample=torch.zeros(1, 4, 1, 32, 32, dtype=latent.dtype))

    runtime.install("vae", VAE())
    encoded = runtime.encode_vae(torch.zeros(1, 32, 32, 3))
    assert encoded.dtype == torch.float32
    assert torch.equal(encoded, process_latent_in(raw.float()))

    sampled = torch.randn(1, 64, 2, 2)
    runtime.decode_vae(sampled, degrid=False)
    assert torch.equal(decoded[0].squeeze(2), process_latent_out(sampled).to(torch.bfloat16))


def test_qwen_decode_vae_returns_rgb_for_opaque_alpha_noise_and_rgba_for_transparency():
    from types import SimpleNamespace

    from imago.backends.qwen_image import QwenImageModels, QwenImageRuntime

    def make_runtime(alpha_tensor: torch.Tensor) -> QwenImageRuntime:
        class FixedAlphaVAE(torch.nn.Module):
            def decode(self, _latent):
                rgb = torch.full((1, 3, 1, 32, 32), 0.5)
                return SimpleNamespace(sample=torch.cat([rgb, alpha_tensor], dim=1))

        runtime = QwenImageRuntime(QwenImageModels(
            dit=Path("dit"), text_encoder=Path("te"), vae=Path("vae"), device="cpu", dtype=torch.float32,
        ))
        runtime.install("vae", FixedAlphaVAE())
        return runtime

    # Minor VAE noise (~246/255 on a few pixels; VAE outputs [-1, 1]) on an
    # opaque photo must decode to RGB so JPEG stays JPEG.
    opaque_noisy = torch.ones(1, 1, 1, 32, 32)
    opaque_noisy[0, 0, 0, 0, 0] = 2.0 * (246.0 / 255.0) - 1.0
    assert make_runtime(opaque_noisy).decode_vae(torch.zeros(1, 64, 2, 2), degrid=False).shape == (1, 32, 32, 3)

    # Explicit preserve_alpha always retains 4 channels.
    assert make_runtime(opaque_noisy).decode_vae(torch.zeros(1, 64, 2, 2), preserve_alpha=True, degrid=False).shape == (1, 32, 32, 4)

    # Genuine transparency (alpha -1.0 -> 0.0 across a meaningful region) retains 4 channels automatically.
    cutout = torch.ones(1, 1, 1, 32, 32)
    cutout[0, 0, 0, :4, :4] = -1.0
    assert make_runtime(cutout).decode_vae(torch.zeros(1, 64, 2, 2), degrid=False).shape == (1, 32, 32, 4)


def test_qwen_image_dynamic_shift_and_terminal_schedule():
    mu_1k = dynamic_shift_mu(1024, 1024)
    mu_2k = dynamic_shift_mu(2400, 1600)
    assert mu_1k == pytest.approx(0.693548, abs=1e-4)
    assert mu_2k == pytest.approx(1.243145, abs=1e-4)
    assert mu_2k > mu_1k

    ms_2k, sigmas_2k = build_qwen_schedule("beta", 2400, 1600, steps=25, denoise=1.0)
    assert ms_2k.shift == pytest.approx(mu_2k)
    assert len(sigmas_2k) == 26
    assert float(sigmas_2k[-1]) == 0.0
    assert float(sigmas_2k[-2]) == pytest.approx(QWEN_IMAGE21_SHIFT_TERMINAL, abs=1e-5)

    # Partial-denoise refine slices the tail of the terminal-stretched schedule cleanly.
    _, refine_sigmas = build_qwen_schedule("beta", 2048, 2048, steps=12, denoise=0.35)
    assert len(refine_sigmas) == 13
    assert float(refine_sigmas[0]) < 0.7
    assert float(refine_sigmas[-2]) == pytest.approx(QWEN_IMAGE21_SHIFT_TERMINAL, abs=1e-5)
    assert float(refine_sigmas[-1]) == 0.0

    # Degenerate 1-step schedule with tail == 0 does not divide by zero.
    single = torch.tensor([1.0, 0.0], dtype=torch.float32)
    assert torch.equal(stretch_sigmas_to_terminal(single), single)


def test_qwen_image_tapered_cfg_skips_negative_after_cutoff():
    from imago.backends.qwen_image import QwenImageModels, QwenImageRuntime

    calls: list[str] = []

    class _RecordingDiT:
        def __call__(self, x, sigma, cond, *, cache_key=None, **_kwargs):
            calls.append(str(cache_key))
            return torch.zeros_like(x)

    runtime = QwenImageRuntime(QwenImageModels(
        dit=Path("dit"), text_encoder=Path("te"), vae=Path("vae"), device="cpu", dtype=torch.float32,
    ))
    runtime.install("dit", _RecordingDiT())
    pos = torch.zeros((1, 4, 8), dtype=torch.float32)
    neg = torch.ones((1, 4, 8), dtype=torch.float32)

    runtime.sample_latent(
        pos,
        negative=neg,
        ref_latents=(),
        image_slots=(),
        negative_image_slots=(),
        width=64,
        height=64,
        steps=8,
        guidance=guidance_plan(1.6, cutoff=0.75),
        sampler_name="euler",
        scheduler="beta",
        seed=7,
    )
    assert calls.count("pos") == 8
    assert calls.count("neg") == 6

    calls.clear()
    runtime.sample_latent(
        pos,
        negative=neg,
        ref_latents=(),
        image_slots=(),
        negative_image_slots=(),
        width=64,
        height=64,
        steps=8,
        guidance=guidance_plan(1.0),
        sampler_name="euler",
        scheduler="beta",
        seed=7,
    )
    assert calls.count("pos") == 8
    assert calls.count("neg") == 0
    assert "merged bodies" in DEFAULT_QWEN_IMAGE_NEGATIVE_PROMPT



def test_conditioning_is_remembered_by_prompt_and_reference_content(monkeypatch):
    from imago.backends import qwen_image
    from imago.backends.qwen_image import QwenImageModels, QwenImageRuntime

    runtime = QwenImageRuntime(QwenImageModels(
        dit=Path("dit"), text_encoder=Path("te"), vae=Path("vae"), device="cpu", dtype=torch.float32,
    ))
    runtime.install("text_encoder", object())
    calls = []

    def encode(_encoder, prompt, images=(), *, reference_keys=None):
        calls.append((prompt, len(images), reference_keys))
        return torch.zeros(1, 4, 8), [1]

    monkeypatch.setattr(qwen_image, "encode_text", encode)
    image = torch.zeros(1, 64, 64, 3)

    for _ in range(2):
        runtime.encode_conditioning("edit", [image], reference_keys=("a",))
        runtime.encode_conditioning("plain")
    assert len(calls) == 2
    # Another size or other references encode again.
    runtime.encode_conditioning("edit", [torch.zeros(1, 32, 32, 3)], reference_keys=("a",))
    runtime.encode_conditioning("edit", [image], reference_keys=("b",))
    assert len(calls) == 4
