import pytest
import torch

from imago import lora
from imago.backends import krea2_conditioning, krea2_pipeline as pipeline_module
from imago.backends.krea2_pipeline import Krea2Models, Krea2Pipeline
from imago.backends.render_planning import RuntimeAdapterWindow


class RecordingVAE:
    def __init__(self):
        self.encoded_shape = None
        self.decoded_shape = None
        self.decoded_shapes = []

    def encode(self, image):
        self.encoded_shape = tuple(image.shape)
        batch, _, frames, height, width = image.shape
        return torch.zeros(batch, 16, frames, height // 8, width // 8)

    def decode(self, latent):
        self.decoded_shape = tuple(latent.shape)
        self.decoded_shapes.append(self.decoded_shape)
        batch, _, frames, height, width = latent.shape
        # Each item decodes to its latent's first value, so order is observable.
        fill = latent[:, :1, :, :1, :1].float().clamp(0.0, 1.0)
        return fill.expand(batch, 3, frames, height * 8, width * 8) * 2.0 - 1.0


class TinyDiT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.layer = torch.nn.Linear(1, 1, bias=False)
        self.layer.weight.data.zero_()
        self.blocks = torch.nn.ModuleList()

    def optimize_for_inference(self, *, int8_turbo=False):
        pass


class PreparedDiT(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.prepare_context_calls = 0
        self.prepare_context_settings = []
        self.prepare_frequencies_calls = 0
        self.forward_calls = 0

    def prepare_context(
        self,
        context,
        batch_size,
        prompt_adherence_strength=0.0,
        prompt_adherence_text_scale=1.0,
    ):
        self.prepare_context_calls += 1
        self.prepare_context_settings.append(
            (prompt_adherence_strength, prompt_adherence_text_scale)
        )
        return torch.zeros(batch_size, context.shape[1], 4)

    def prepare_frequencies(
        self, batch_size, latent_height, latent_width, text_length, device
    ):
        self.prepare_frequencies_calls += 1
        return torch.zeros(batch_size, 1, text_length + 1, 1, 2, 2)

    def forward(
        self,
        x,
        timesteps,
        context,
        *,
        context_is_prepared=False,
        freqs=None,
    ):
        self.forward_calls += 1
        assert context_is_prepared
        assert freqs is not None
        return torch.zeros_like(x)


def test_model_config_is_immutable_hashable_cache_identity():
    config = Krea2Models(
        loras=[("portrait.safetensors", 0.5)],
        fp8_backend="convert",
    )

    assert config.loras == (("portrait.safetensors", 0.5),)
    assert {config: "pipeline"}[config] == "pipeline"
    assert config != Krea2Models(
        loras=[("portrait.safetensors", 0.5)],
        fp8_backend="marlin",
    )


def test_runtime_adapters_are_part_of_model_cache_identity():
    configured = Krea2Models(
        runtime_loras=[("diversity.sda", "sda.safetensors", 1.0)]
    )

    assert configured.runtime_loras == (
        ("diversity.sda", "sda.safetensors", 1.0),
    )
    assert pipeline_module._components(configured)["dit"] != pipeline_module._components(Krea2Models())["dit"]


def test_runtimes_with_the_same_dit_share_it_and_its_adapter_gates():
    models = Krea2Models(
        runtime_loras=[
            ("diversity.sda", "sda.safetensors", 1.0),
        ],
        device="cpu",
        dtype=torch.float32,
    )
    previous = Krea2Pipeline(models)
    current = Krea2Pipeline(models)
    dit = TinyDiT()
    gate = torch.tensor(0.0)
    previous.install("dit", (dit, {"diversity.sda": gate}))

    assert current.dit is dit
    assert current._runtime_adapter_gates == {"diversity.sda": gate}
    assert previous._runtime_adapter_gates["diversity.sda"] is gate


def test_runtime_adapter_window_tracks_one_shared_sigma_schedule(monkeypatch):
    pipe = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    gate = torch.tensor(0.0)
    pipe.install("dit", (TinyDiT(), {"diversity.sda": gate}))
    observed = []

    def make_denoiser(_latent, _sigmas):
        def denoise(x, _sigma):
            observed.append(float(gate))
            return torch.zeros_like(x)

        return denoise

    def sample(
        denoise_fn,
        _noise,
        latent_image,
        sigmas,
        _sampler_name,
        _model_sampling,
        **_kwargs,
    ):
        for sigma in sigmas[:-1]:
            denoise_fn(latent_image, sigma.unsqueeze(0))
        return latent_image

    monkeypatch.setattr(pipeline_module.sampling, "sample", sample)
    pipe._run_sample(
        make_denoiser,
        torch.zeros(1, 1, 2, 2),
        seed=1,
        steps=8,
        sampler_name="euler",
        scheduler="simple",
        denoise=1.0,
        disable_pbar=True,
        latent_is_empty=True,
        runtime_adapter_windows=(
            RuntimeAdapterWindow("diversity.sda", 0, 2),
        ),
    )

    assert observed == [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    assert float(gate) == 0.0


def lora_update(value):
    return lora.LoraFile({
        "diffusion_model.layer.lora_A.weight": torch.ones(1, 1),
        "diffusion_model.layer.lora_B.weight": torch.tensor([[value]]),
    })


def test_qwen_vae_preserves_independent_image_batch():
    pipeline = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    vae = RecordingVAE()
    pipeline.install("vae", vae)

    latent = pipeline.encode_vae(torch.rand(4, 16, 24, 3))
    marked = latent.clone()
    marked[:, 0, 0, 0] = torch.tensor([0.1, 0.2, 0.3, 0.4])
    decoded = pipeline.decode_vae(marked, degrid=False)

    assert vae.encoded_shape == (4, 3, 1, 16, 24)
    assert latent.shape == (4, 16, 2, 3)
    # Items decode one at a time and keep their order.
    assert vae.decoded_shapes == [(1, 16, 1, 2, 3)] * 4
    assert decoded.shape == (4, 16, 24, 3)
    torch.testing.assert_close(decoded[:, 0, 0, 0], torch.tensor([0.1, 0.2, 0.3, 0.4]))


def test_decode_vae_can_differ_from_encoding_vae():
    pipeline = Krea2Pipeline(
        Krea2Models(
            vae_name="encoder.safetensors",
            decode_vae_name="decoder.pth",
            device="cpu",
            dtype=torch.float32,
        )
    )
    encoder = RecordingVAE()
    decoder = RecordingVAE()
    pipeline.install("vae", encoder)
    pipeline.install("decode_vae", decoder)

    latent = pipeline.encode_vae(torch.rand(1, 16, 24, 3))
    decoded = pipeline.decode_vae(latent)

    assert encoder.encoded_shape == (1, 3, 1, 16, 24)
    assert encoder.decoded_shape is None
    assert decoder.encoded_shape is None
    assert decoder.decoded_shape == (1, 16, 1, 2, 3)
    assert decoded.shape == (1, 16, 24, 3)


def test_matching_decode_vae_reuses_the_encoding_vae_without_loading_a_decoder():
    pipeline = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    encoder = RecordingVAE()
    pipeline.install("vae", encoder)

    assert pipeline.decode_vae_model is encoder
    # No second VAE is declared, so admission reserves no room for one.
    assert "decode_vae" not in pipeline.components


def test_text_encoder_receives_quantization_backends(monkeypatch):
    calls = []
    sentinel = object()
    monkeypatch.setattr(
        pipeline_module.krea2_loading,
        "load_text_encoder",
        lambda *args: calls.append(args) or sentinel,
    )
    pipe = Krea2Pipeline(
        Krea2Models(
            device="cpu",
            dtype=torch.float32,
            fp8_backend="convert",
            int8_backend="kernel",
        )
    )

    assert pipe.text_encoder is sentinel
    assert calls[0][-2:] == ("convert", "kernel")


def test_dit_publishes_only_after_all_loras_and_retries_cleanly(monkeypatch):
    models = []
    compiled = []
    second_loads = 0

    def load_dit(*_args):
        model = TinyDiT()
        models.append(model)
        return model

    def load_lora_file(path):
        nonlocal second_loads
        if path == "second.safetensors":
            second_loads += 1
            if second_loads == 1:
                raise RuntimeError("corrupt LoRA")
            return lora_update(2.0)
        return lora_update(1.0)

    monkeypatch.setattr(pipeline_module.krea2_loading, "load_dit", load_dit)
    monkeypatch.setattr(
        pipeline_module.loaders,
        "require_model",
        lambda _kind, name, _root, _description: name,
    )
    monkeypatch.setattr(lora, "load_lora_file", load_lora_file)
    monkeypatch.setattr(
        pipeline_module.accel,
        "compile_repeated_blocks",
        lambda _blocks: compiled.append(True),
    )
    pipe = Krea2Pipeline(
        Krea2Models(
            loras=[
                ("first.safetensors", 1.0),
                ("second.safetensors", 1.0),
            ],
            device="cpu",
            dtype=torch.float32,
        )
    )

    with pytest.raises(RuntimeError, match="corrupt LoRA"):
        _ = pipe.dit

    assert pipe.loaded("dit") is None
    assert models[0].layer.weight.item() == 1.0
    assert compiled == []

    dit = pipe.dit

    assert dit is models[1]
    assert pipe.loaded("dit")[0] is dit
    assert dit.layer.weight.item() == 3.0
    assert len(models) == 2
    assert compiled == [True]


def test_runtime_adapter_gates_retry_after_partial_dit_load(monkeypatch):
    models = []
    finalize_calls = 0

    def load_dit(*_args):
        model = TinyDiT()
        models.append(model)
        return model

    def finalize(_dit, *, label):
        nonlocal finalize_calls
        finalize_calls += 1
        if finalize_calls == 1:
            raise RuntimeError("finalization failed")

    monkeypatch.setattr(pipeline_module.krea2_loading, "load_dit", load_dit)
    monkeypatch.setattr(
        pipeline_module.loaders,
        "require_model",
        lambda _kind, name, _root, _description: name,
    )
    monkeypatch.setattr(lora, "load_lora_file", lambda _path: lora.LoraFile({}))
    monkeypatch.setattr(lora, "apply_lora", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(
        pipeline_module.loaders,
        "finalize_dit_quantization",
        finalize,
    )
    monkeypatch.setattr(
        pipeline_module.accel,
        "compile_repeated_blocks",
        lambda _blocks: None,
    )
    pipe = Krea2Pipeline(
        Krea2Models(
            runtime_loras=[
                ("diversity.sda", "sda.safetensors", 1.0),
            ],
            device="cpu",
            dtype=torch.float32,
        )
    )

    with pytest.raises(RuntimeError, match="finalization failed"):
        _ = pipe.dit

    assert pipe.loaded("dit") is None
    assert pipe._runtime_adapter_gates == {}

    dit = pipe.dit

    assert dit is models[1]
    assert pipe.loaded("dit")[0] is dit
    assert set(pipe._runtime_adapter_gates) == {"diversity.sda"}


def test_dit_rejects_zero_weight_lora_without_caching(monkeypatch):
    models = []

    def load_dit(*_args):
        model = TinyDiT()
        models.append(model)
        return model

    monkeypatch.setattr(pipeline_module.krea2_loading, "load_dit", load_dit)
    monkeypatch.setattr(
        pipeline_module.loaders,
        "require_model",
        lambda _kind, name, _root, _description: name,
    )
    monkeypatch.setattr(
        lora,
        "load_lora_file",
        lambda _path: lora.LoraFile({
            "diffusion_model.unknown.lora_A.weight": torch.ones(1, 1),
            "diffusion_model.unknown.lora_B.weight": torch.ones(1, 1),
        }),
    )
    pipe = Krea2Pipeline(
        Krea2Models(
            loras=[("incompatible.safetensors", 1.0)],
            device="cpu",
            dtype=torch.float32,
        )
    )

    for _ in range(2):
        with pytest.raises(
            ValueError,
            match=(
                "Enabled LoRA 'incompatible.safetensors' patched zero model "
                "weights"
            ),
        ):
            _ = pipe.dit
        assert pipe.loaded("dit") is None

    assert len(models) == 2


def test_sampling_prepares_static_dit_inputs_once(monkeypatch):
    pipe = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    dit = PreparedDiT()
    pipe.install("dit", (dit, {}))
    cond = torch.zeros(1, 3, 8)
    latent = pipe.empty_latent(32, 32)
    calculate_sigmas = pipeline_module.sampling.calculate_sigmas
    schedule_calls = 0

    def counted_calculate_sigmas(*args, **kwargs):
        nonlocal schedule_calls
        schedule_calls += 1
        return calculate_sigmas(*args, **kwargs)

    monkeypatch.setattr(
        pipeline_module.sampling,
        "calculate_sigmas",
        counted_calculate_sigmas,
    )

    for _ in range(2):
        pipe.sample(
            cond,
            latent,
            seed=1,
            steps=3,
            sampler_name="euler",
            disable_pbar=True,
            latent_is_empty=True,
            cfg=1.0,
            scheduler="sgm_uniform",
        )

    assert dit.prepare_context_calls == 1
    assert dit.prepare_frequencies_calls == 1
    assert dit.forward_calls == 6
    assert schedule_calls == 1


def test_sampling_cache_separates_prompt_adherence_settings():
    pipe = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    dit = PreparedDiT()
    pipe.install("dit", (dit, {}))
    cond = torch.zeros(1, 3, 8)
    latent = pipe.empty_latent(32, 32)

    for strength in (0.0, 0.5, 0.5):
        pipe.sample(
            cond,
            latent,
            seed=1,
            steps=1,
            sampler_name="euler",
            disable_pbar=True,
            prompt_adherence_strength=strength,
            latent_is_empty=True,
            cfg=1.0,
            scheduler="sgm_uniform",
        )

    assert dit.prepare_context_settings == [(0.0, 1.0), (0.5, 1.0)]


def test_sampling_cache_invalidates_mutated_conditioning():
    pipe = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    dit = PreparedDiT()
    pipe.install("dit", (dit, {}))
    cond = torch.zeros(1, 3, 8)
    latent = pipe.empty_latent(32, 32)

    pipe.sample(
        cond,
        latent,
        seed=1,
        steps=1,
        sampler_name="euler",
        disable_pbar=True,
        latent_is_empty=True,
        cfg=1.0,
        scheduler="sgm_uniform",
    )
    cond.add_(1)
    pipe.sample(
        cond,
        latent,
        seed=1,
        steps=1,
        sampler_name="euler",
        disable_pbar=True,
        latent_is_empty=True,
        cfg=1.0,
        scheduler="sgm_uniform",
    )

    assert dit.prepare_context_calls == 2
    assert dit.prepare_frequencies_calls == 1


def test_cfg_runs_positive_and_negative_denoisers(monkeypatch):
    pipe = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    calls = []

    def make_denoiser(cond, *_args):
        value = float(cond.item())

        def denoise(x, _sigma):
            calls.append(value)
            return torch.full_like(x, value)

        return denoise

    monkeypatch.setattr(pipe, "_make_denoiser", make_denoiser)
    latent = pipe.empty_latent(32, 32)
    output = pipe.sample(
        torch.tensor(3.0),
        latent,
        seed=1,
        steps=1,
        cfg=2.0,
        sampler_name="euler",
        disable_pbar=True,
        negative_cond=torch.tensor(1.0),
        latent_is_empty=True,
        scheduler="sgm_uniform",
    )

    assert output.shape == latent.shape
    assert calls == [1.0, 3.0]


def test_negative_conditioning_guidance_applies_unmodified_direction():
    positive_output = torch.tensor([[[[1.0, 2.0, 4.0]]]])
    guidance_direction = torch.tensor([[[[1.0, 0.0, 3.0]]]])
    negative_output = positive_output - guidance_direction

    denoiser = Krea2Pipeline._negative_conditioning_denoiser(
        lambda _x, _sigma: positive_output,
        lambda _x, _sigma: negative_output,
        0.2,
        5,
        torch.tensor([1.0, 0.5, 0.0]),
    )
    output = denoiser(
        torch.zeros_like(positive_output),
        torch.tensor(1.0),
    )

    assert torch.allclose(
        output,
        positive_output + 0.2 * guidance_direction,
    )
    assert output.mean() != positive_output.mean()
    assert output.std(unbiased=False) != positive_output.std(unbiased=False)


def test_negative_conditioning_guidance_stops_after_configured_steps():
    calls = {"positive": 0, "negative": 0}

    def positive(x, _sigma):
        calls["positive"] += 1
        return torch.full_like(x, 3.0)

    def negative(x, _sigma):
        calls["negative"] += 1
        return torch.full_like(x, 1.0)

    denoiser = Krea2Pipeline._negative_conditioning_denoiser(
        positive,
        negative,
        0.2,
        2,
        torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]),
    )
    # Steps, not calls: the second step is evaluated twice (as a two-stage
    # sampler does), and both calls are guided.
    outputs = [
        denoiser(torch.zeros(1), torch.tensor(sigma))
        for sigma in (1.0, 0.75, 0.6, 0.5, 0.25)
    ]

    assert calls == {"positive": 5, "negative": 3}
    assert [output.item() for output in outputs] == pytest.approx(
        [3.4, 3.4, 3.4, 3.0, 3.0]
    )


def test_zero_negative_guidance_does_not_build_negative_denoiser(monkeypatch):
    pipe = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    built = []

    def make_denoiser(cond, *_args):
        value = float(cond.item())
        built.append(value)
        return lambda x, _sigma: torch.full_like(x, value)

    def run_sample(make_denoiser, latent, **_kwargs):
        denoiser = make_denoiser(latent, torch.tensor([1.0, 0.5, 0.0]))
        return denoiser(latent, torch.tensor(1.0))

    monkeypatch.setattr(pipe, "_make_denoiser", make_denoiser)
    monkeypatch.setattr(pipe, "_run_sample", run_sample)
    latent = pipe.empty_latent(32, 32)

    output = pipe.sample(
        torch.tensor(3.0),
        latent,
        seed=1,
        steps=1,
        negative_cond=torch.tensor(1.0),
        negative_guidance_strength=0.0,
        latent_is_empty=True,
        cfg=1.0,
        sampler_name="euler_ancestral",
        scheduler="sgm_uniform",
    )

    assert built == [3.0]
    assert torch.equal(output, torch.full_like(latent, 3.0))


def test_prepare_edit_sources_encodes_pixel_fit_before_sampling(monkeypatch):
    pipe = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    encoded_shapes = []

    def encode(image):
        encoded_shapes.append(tuple(image.shape))
        return torch.zeros(1, 16, image.shape[1] // 8, image.shape[2] // 8)

    monkeypatch.setattr(pipe, "encode_vae", encode)
    sources = pipe.prepare_edit_sources(
        [torch.rand(1, 800, 400, 3)],
        width=1024,
        height=1024,
    )

    assert encoded_shapes == [(1, 1024, 512, 3)]
    assert sources[0].shape == (1, 16, 128, 64)


def _counting_conditioning(monkeypatch):
    """Krea 2's conditioning replaced by a counter on the installed encoder."""
    class Encoder:
        calls = 0

    def encode(encoder, *_args, **_kwargs):
        encoder.calls += 1
        return torch.full((1, 2, 8), float(encoder.calls))

    monkeypatch.setattr(krea2_conditioning, "encode", encode)
    return Encoder()


def test_grounded_conditioning_cache_uses_reference_hashes(monkeypatch):
    pipe = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    encoder = _counting_conditioning(monkeypatch)
    pipe.install("text_encoder", encoder)
    reference = torch.zeros(1, 16, 16, 3)

    first = pipe.encode_grounded(
        "prompt",
        [reference],
        reference_keys=("sha256-a",),
    )
    second = pipe.encode_grounded(
        "prompt",
        [reference.clone()],
        reference_keys=("sha256-a",),
    )
    third = pipe.encode_grounded(
        "different prompt",
        [reference],
        reference_keys=("sha256-a",),
    )

    assert encoder.calls == 2
    assert second is first
    assert third is not first


def test_style_reference_conditioning_cache_uses_reference_hashes(monkeypatch):
    pipe = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    encoder = _counting_conditioning(monkeypatch)
    pipe.install("text_encoder", encoder)
    reference = torch.zeros(1, 16, 16, 3)

    first = pipe.encode_style_references(
        "prompt",
        [reference],
        reference_keys=("sha256-a",),
    )
    second = pipe.encode_style_references(
        "prompt",
        [reference.clone()],
        reference_keys=("sha256-a",),
    )
    third = pipe.encode_style_references(
        "different prompt",
        [reference],
        reference_keys=("sha256-a",),
    )

    assert encoder.calls == 2
    assert second is first
    assert third is not first


def test_weighted_negative_conditioning_cache_uses_prompt_text(monkeypatch):
    pipe = Krea2Pipeline(
        Krea2Models(device="cpu", dtype=torch.float32)
    )

    class Encoder:
        calls = []

    def encode(encoder, prompt, *_args, weighted=False, **_kwargs):
        assert weighted
        encoder.calls.append(prompt)
        return torch.full((1, 1, 1), float(len(encoder.calls)))

    monkeypatch.setattr(krea2_conditioning, "encode", encode)
    encoder = Encoder()
    pipe.install("text_encoder", encoder)

    first = pipe.encode_negative("(extra limbs:1.5)")
    second = pipe.encode_negative("(extra limbs:1.5)")
    third = pipe.encode_negative("(reversed foot:1.5)")

    assert encoder.calls == [
        "(extra limbs:1.5)",
        "(reversed foot:1.5)",
    ]
    assert second is first
    assert third is not first


def test_grounded_weighted_cache_includes_negative_prompt(monkeypatch):
    pipe = Krea2Pipeline(
        Krea2Models(device="cpu", dtype=torch.float32)
    )

    class Encoder:
        calls = []

    def encode(encoder, prompt, _template, *, images, weighted=False, **_kwargs):
        assert weighted and len(images) == 1
        encoder.calls.append(prompt)
        return prompt

    monkeypatch.setattr(krea2_conditioning, "encode", encode)
    encoder = Encoder()
    pipe.install("text_encoder", encoder)
    reference = torch.zeros(1, 16, 16, 3)

    first = pipe.encode_grounded_weighted(
        "extra fingers",
        [reference],
        reference_keys=("sha256-a",),
    )
    second = pipe.encode_grounded_weighted(
        "extra fingers",
        [reference.clone()],
        reference_keys=("sha256-a",),
    )
    third = pipe.encode_grounded_weighted(
        "blurry face",
        [reference],
        reference_keys=("sha256-a",),
    )

    assert encoder.calls == ["extra fingers", "blurry face"]
    assert second is first
    assert third is not first


def test_edit_source_cache_skips_repeated_vae_encoding(monkeypatch):
    pipe = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    calls = 0

    def encode(image):
        nonlocal calls
        calls += 1
        return torch.zeros(1, 16, image.shape[1] // 8, image.shape[2] // 8)

    monkeypatch.setattr(pipe, "encode_vae", encode)
    reference = torch.rand(1, 800, 400, 3)
    first = pipe.prepare_edit_sources(
        [reference],
        1024,
        1024,
        reference_keys=("sha256-a",),
    )
    second = pipe.prepare_edit_sources(
        [reference.clone()],
        1024,
        1024,
        reference_keys=("sha256-a",),
    )

    assert calls == 1
    assert second[0] is first[0]


def test_style_reference_source_cache_skips_repeated_vae_encoding(monkeypatch):
    pipe = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    calls = 0

    def encode(image):
        nonlocal calls
        calls += 1
        return torch.zeros(1, 16, image.shape[1] // 8, image.shape[2] // 8)

    monkeypatch.setattr(pipe, "encode_vae", encode)
    reference = torch.rand(1, 1600, 800, 3)
    first = pipe.prepare_style_reference_sources(
        [reference],
        reference_keys=("sha256-a",),
    )
    second = pipe.prepare_style_reference_sources(
        [reference.clone()],
        reference_keys=("sha256-a",),
    )

    assert calls == 1
    assert first[0].shape == (1, 16, 182, 90)
    assert second[0] is first[0]


def test_edit_cfg_reuses_projected_source_tokens(monkeypatch):
    pipe = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    pipe.install("dit", (object(), {}))
    projected = object()
    prepared = []

    monkeypatch.setattr(
        pipeline_module.edit,
        "project_edit_sources",
        lambda *_args, **_kwargs: projected,
    )

    def make_edit_denoiser(*_args, prepared_sources=None, **_kwargs):
        prepared.append(prepared_sources)
        return lambda x, _sigma: x

    def run_sample(make_denoiser, latent, **_kwargs):
        make_denoiser(latent, torch.tensor([1.0, 0.5, 0.0]))
        return latent

    monkeypatch.setattr(pipe, "_make_edit_denoiser", make_edit_denoiser)
    monkeypatch.setattr(pipe, "_run_sample", run_sample)

    latent = pipe.empty_latent(32, 32)
    result = pipe.sample_edit(
        torch.zeros(1, 3, 8),
        [torch.zeros_like(latent)],
        latent,
        seed=1,
        steps=1,
        cfg=2.0,
        sampler_name="euler",
        scheduler="simple",
        negative_cond=torch.ones(1, 2, 8),
    )

    assert result is latent
    assert prepared == [projected, projected]


def test_edit_sampling_cache_reuses_projected_sources(monkeypatch):
    pipe = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    pipe.install("dit", (object(), {}))
    projection_calls = 0

    def project(*_args, **_kwargs):
        nonlocal projection_calls
        projection_calls += 1
        return object()

    def make_edit_denoiser(*_args, **_kwargs):
        return lambda x, _sigma: x

    def run_sample(make_denoiser, latent, **_kwargs):
        make_denoiser(latent, torch.tensor([1.0, 0.5, 0.0]))
        return latent

    monkeypatch.setattr(pipeline_module.edit, "project_edit_sources", project)
    monkeypatch.setattr(pipe, "_make_edit_denoiser", make_edit_denoiser)
    monkeypatch.setattr(pipe, "_run_sample", run_sample)
    latent = pipe.empty_latent(32, 32)

    for scheduler in ("normal", "simple", "beta"):
        pipe.sample_edit(
            torch.zeros(1, 3, 8),
            [torch.zeros_like(latent)],
            latent,
            seed=1,
            steps=1,
            cfg=1.0,
            sampler_name="euler",
            scheduler=scheduler,
            source_cache_key=(("sha256-a",), 32, 32, "fit"),
        )

    assert projection_calls == 1


def test_style_reference_sampling_cache_reuses_projected_sources(monkeypatch):
    pipe = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    pipe.install("dit", (object(), {}))
    projection_calls = 0

    def project(*_args, **_kwargs):
        nonlocal projection_calls
        projection_calls += 1
        return object()

    def make_denoiser(*_args, **_kwargs):
        return lambda x, _sigma: x

    def run_sample(make_denoiser, latent, **_kwargs):
        make_denoiser(latent, torch.tensor([1.0, 0.5, 0.0]))
        return latent

    monkeypatch.setattr(pipeline_module.edit, "project_edit_sources", project)
    monkeypatch.setattr(
        pipe,
        "_make_style_reference_denoiser",
        make_denoiser,
    )
    monkeypatch.setattr(pipe, "_run_sample", run_sample)
    latent = pipe.empty_latent(32, 32)

    for scheduler in ("normal", "simple", "beta"):
        pipe.sample_style_reference(
            torch.zeros(1, 3, 8),
            [torch.zeros_like(latent)],
            latent,
            seed=1,
            steps=1,
            sampler_name="euler",
            scheduler=scheduler,
            source_cache_key=(("sha256-a",), "area-fit"),
        )

    assert projection_calls == 1


def test_suppress_vae_nyquist_grid_eliminates_2px_lattice_and_preserves_edges():
    from imago.degrid import suppress_vae_nyquist_grid

    h, w = 32, 32
    y = torch.arange(h).view(1, 1, h, 1)
    x = torch.arange(w).view(1, 1, 1, w)
    base = torch.full((1, 3, h, w), 0.5)

    # Pure 2px horizontal stripes, vertical stripes, and checkerboard at +/-0.015
    for pattern in (
        torch.where((x % 2) == 0, 0.015, -0.015),
        torch.where((y % 2) == 0, 0.015, -0.015),
        torch.where(((x + y) % 2) == 0, 0.015, -0.015),
    ):
        cleaned = suppress_vae_nyquist_grid(base + pattern)
        # Interior pixels (away from reflect-padded 4px border) are completely flat
        assert (cleaned[:, :, 4:-4, 4:-4] - 0.5).abs().max().item() < 1e-6

    # Smooth linear gradient has near-zero response (exact DC preservation)
    grad = torch.linspace(0.1, 0.9, w).view(1, 1, 1, w).expand(1, 3, h, w).clone()
    assert (suppress_vae_nyquist_grid(grad)[:, :, 4:-4, 4:-4] - grad[:, :, 4:-4, 4:-4]).abs().max().item() < 1e-6

    # High-contrast 2px pattern is clamped to the per-image cap so real detail survives
    from imago.degrid import _AUTO_LIMIT_RANGE

    strong = (base + torch.where((x % 2) == 0, 0.4, -0.4)).clamp(0.0, 1.0)
    cleaned_strong = suppress_vae_nyquist_grid(strong)
    assert (cleaned_strong - strong).abs().max().item() <= _AUTO_LIMIT_RANGE[1] + 1e-6

    # Small tensors (< 5px) return safely without reflect-padding errors
    tiny = torch.rand(1, 3, 4, 4)
    assert torch.equal(suppress_vae_nyquist_grid(tiny), tiny)


def test_suppress_vae_nyquist_grid_passes_clean_images_through_untouched():
    from imago.degrid import suppress_vae_nyquist_grid

    generator = torch.Generator().manual_seed(0)
    # Fine texture with energy in the notch band but no phase-locked lattice.
    detailed = torch.nn.functional.avg_pool2d(
        torch.rand((2, 3, 260, 260), generator=generator), 5, stride=1,
    ) * 0.6 + 0.2
    assert torch.equal(suppress_vae_nyquist_grid(detailed), detailed)


def test_suppress_vae_nyquist_grid_removes_a_lattice_over_texture_with_auto_limit():
    from imago.degrid import (
        NYQUIST_GRID_FLOOR,
        _lattice_amplitude,
        suppress_vae_nyquist_grid,
    )

    generator = torch.Generator().manual_seed(1)
    h = w = 96
    y = torch.arange(h).view(1, 1, h, 1)
    x = torch.arange(w).view(1, 1, 1, w)
    smooth = torch.nn.functional.avg_pool2d(
        torch.rand((1, 3, h + 8, w + 8), generator=generator), 9, stride=1,
    ) * 0.6 + 0.2
    lattice = torch.where(((x + y) % 2) == 0, 2 / 255, -2 / 255)
    gridded = smooth + lattice
    cleaned = suppress_vae_nyquist_grid(gridded)
    interior = (slice(None), slice(None), slice(8, -8), slice(8, -8))
    # The phase-locked lattice is gone; only incoherent texture was touched.
    assert _lattice_amplitude((gridded - smooth)[interior]).item() > 3.9 / 255
    assert _lattice_amplitude((cleaned - smooth)[interior]).item() < NYQUIST_GRID_FLOOR


def test_krea2_decode_vae_suppresses_2px_checkerboard():
    class CheckerboardVAE:
        def decode(self, z):
            b, _, t, h, w = z.shape
            hh, ww = h * 8, w * 8
            yy = torch.arange(hh).view(1, 1, 1, hh, 1)
            xx = torch.arange(ww).view(1, 1, 1, 1, ww)
            # +/-0.03 in [-1, 1] -> +/-0.015 in [0, 1]
            return torch.where(((xx + yy) % 2) == 0, 0.03, -0.03).expand(b, 3, t, hh, ww).clone()

    pipe = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    pipe.install("vae", CheckerboardVAE())
    decoded = pipe.decode_vae(torch.zeros(1, 16, 4, 4))

    assert decoded.shape == (1, 32, 32, 3)
    assert (decoded[:, 4:-4, 4:-4, :] - 0.5).abs().max().item() < 1e-6

    raw = pipe.decode_vae(torch.zeros(1, 16, 4, 4), degrid=False)
    assert (raw[:, 4:-4, 4:-4, :] - 0.5).abs().min().item() > 0.014


def test_qwen_image_decode_vae_degrids_rgb_only_without_touching_alpha():
    from types import SimpleNamespace
    from pathlib import Path

    from imago.backends.qwen_image import QwenImageModels, QwenImageRuntime

    class CheckerboardRgbaVAE:
        def decode(self, z):
            b, _, t, h, w = z.shape
            hh, ww = h * 16, w * 16
            yy = torch.arange(hh).view(1, 1, 1, hh, 1)
            xx = torch.arange(ww).view(1, 1, 1, 1, ww)
            grid = torch.where(((xx + yy) % 2) == 0, 0.03, -0.03).expand(b, 3, t, hh, ww)
            alpha = torch.where(((xx + yy) % 2) == 0, 0.03, -0.03).expand(b, 1, t, hh, ww)
            return SimpleNamespace(sample=torch.cat([grid, alpha], dim=1))

    runtime = QwenImageRuntime(QwenImageModels(
        dit=Path("dit"), text_encoder=Path("te"), vae=Path("vae"), device="cpu", dtype=torch.float32,
    ))
    runtime.install("vae", CheckerboardRgbaVAE())
    decoded = runtime.decode_vae(torch.zeros(1, 64, 2, 2), preserve_alpha=True)

    assert decoded.shape == (1, 32, 32, 4)
    # RGB checkerboard eliminated
    assert (decoded[:, 4:-4, 4:-4, :3] - 0.5).abs().max().item() < 1e-6
    # Alpha channel untouched (still +/-0.015 around 0.5)
    assert (decoded[:, 4:-4, 4:-4, 3] - 0.5).abs().min().item() > 0.014


def _pointwise_decode(latent):
    """A VAE stand-in whose output depends only on each latent pixel."""
    pixels = latent[:, :3].repeat_interleave(8, dim=-2).repeat_interleave(8, dim=-1)
    return torch.tanh(pixels)


def test_tiled_decode_matches_untiled_and_bounds_tile_size():
    from imago import vae_decode

    z = torch.randn(1, 16, 1, 300, 170)
    seen = []

    def decode(latent):
        seen.append(tuple(latent.shape[-2:]))
        return _pointwise_decode(latent)

    tiled = vae_decode.decode_tiled(decode, z, scale=8, tile=128, overlap=32)

    torch.testing.assert_close(tiled, _pointwise_decode(z))
    assert max(h for h, _ in seen) <= 128 and max(w for _, w in seen) <= 128
    assert len(seen) > 1


def test_krea_decode_goes_straight_to_tiled_when_free_memory_is_short(monkeypatch):
    from imago import vae_decode

    pipeline = Krea2Pipeline(Krea2Models(device="cpu", dtype=torch.float32))
    vae = RecordingVAE()
    pipeline.install("vae", vae)
    calls = []
    monkeypatch.setattr(vae_decode, "available_cuda_bytes", lambda _device: 1024)
    monkeypatch.setattr(
        vae_decode, "decode_tiled",
        lambda decode, latent, **_tiling: calls.append(tuple(latent.shape)) or decode(latent),
    )

    pipeline.decode_vae(torch.zeros(2, 16, 4, 6), degrid=False)

    assert calls == [(1, 16, 1, 4, 6)] * 2


def test_every_sampling_run_names_its_options():
    """``_run_sample`` takes its options by keyword, so a caller cannot pass
    them in a stale order (the relay once did, and failed only on the GPU)."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "backend" / "imago"
    calls = [
        (path.name, node.lineno, len(node.args))
        for path in root.rglob("*.py")
        for node in ast.walk(ast.parse(path.read_text()))
        if isinstance(node, ast.Call) and getattr(node.func, "attr", None) == "_run_sample"
    ]
    assert calls
    assert [call for call in calls if call[2] > 2] == []


def test_cfg_cutoff_runs_the_negative_prediction_only_on_guided_steps():
    calls = {"negative": 0}

    def negative(x, _sigma):
        calls["negative"] += 1
        return torch.zeros_like(x)

    denoiser = Krea2Pipeline._guided_denoiser(
        lambda x, _sigma: torch.ones_like(x), negative, 3.0,
        torch.tensor([1.0, 0.75, 0.5, 0.25, 0.0]), 0.5,
    )
    outputs = [denoiser(torch.zeros(1), torch.tensor(sigma)).item() for sigma in (1.0, 0.75, 0.5, 0.25)]

    assert outputs == [3.0, 3.0, 1.0, 1.0]
    assert calls["negative"] == 2
