from dataclasses import replace
from types import SimpleNamespace
import os

import pytest
import torch
import torch.nn.functional as F
from PIL import Image

from imago import workflow, workflow_config
from imago.quantization import native_fp8
from imago.lru import LruCache
from imago.backends.krea2 import edit as edit
from imago.models.krea2_dit import (
    Krea2Config, LastLayer, SingleStreamDiT, SwiGLU, reference_attention,
)
from imago.models.qwen_chat import IMAGE_PAD
from imago.models.text_encoder import LayerOutputs, Qwen3VLTextEncoder, multimodal_position_ids
from imago.negative_prompt import TokenWeight
from imago.backends import registry as backend_registry
from imago.backends.krea2 import conditioning as krea2_conditioning, loading as krea2_loading
from imago.backends.krea2_contract import TEXT_DECODER_LAYERS
from imago.backends.krea2 import Krea2Backend
from imago.backends.krea2.pipeline import Krea2Pipeline
from imago.quantization import LowRankAdapter
from imago.components import Component, ComponentCache
from imago.residency import HostTier, MemoryReservation, ResidencyManager, tensor_bytes
from model_fixtures import krea2_models


def isolated_cache(manager=None):
    return ComponentCache(manager or ResidencyManager(), HostTier(budget_bytes=0))


def fresh_krea2_backend(monkeypatch):
    backend = Krea2Backend(components=isolated_cache())
    monkeypatch.setitem(backend_registry._INSTANCES, "krea2", backend)
    return backend


def cpu_config(**kwargs):
    return workflow_config.WorkflowConfig(
        device="cpu", dtype=torch.float32, width=32, height=32,
        loras=[], run_tiled_redraw=False, run_seedvr2=False, run_blend=False,
        **kwargs,
    )


def _planned(cfg):
    """``cfg`` and its execution plan, as the workflow asks for a runtime."""
    return cfg, workflow.resolve_execution_plan(cfg)


def test_model_switch_shares_components_and_conditioning(monkeypatch):
    backend = fresh_krea2_backend(monkeypatch)
    loads = []

    class Encoder:
        calls = 0

    def encode(encoder, _prompt, *_args, **_kwargs):
        encoder.calls += 1
        return torch.ones(1, 3, 8)

    encoder = Encoder()
    monkeypatch.setattr(krea2_conditioning, "encode", encode)
    vae = object()
    monkeypatch.setattr(
        krea2_loading, "load_text_encoder",
        lambda *args: loads.append("text") or encoder,
    )
    monkeypatch.setattr(
        krea2_loading, "load_vae", lambda *args: loads.append("vae") or vae,
    )
    cfg = cpu_config(save=False)
    first = workflow._cached_pipeline(*_planned(cfg))
    first.install("dit", (torch.nn.Linear(1, 1), {}))
    conditioning = first.encode_prompt("same prompt")
    assert first.vae is vae
    first._cache("prepared_contexts").put((1,), (conditioning, conditioning))
    second = workflow._cached_pipeline(*_planned(replace(cfg, loras=[("new.safetensors", 0.5)])))
    # The old DiT stays cached until memory pressure evicts it; the new
    # adapter set is a different DiT.
    assert first.loaded("dit") is not None and second.loaded("dit") is None
    assert second.text_encoder is encoder
    assert second.vae is vae
    assert second.encode_prompt("same prompt") is conditioning
    assert encoder.calls == 1
    assert loads == ["text", "vae"]
    assert backend.runtimes.current() is second
    assert not len(second._cache("prepared_contexts"))
    assert workflow._conditioning_pipeline(cfg) is second


def test_component_cache_does_not_cache_a_failed_load():
    cache = isolated_cache()
    component = Component("krea2", "text_encoder", (), ("one",), "cpu")

    def fail():
        raise RuntimeError("failed load")

    with pytest.raises(RuntimeError, match="failed load"):
        cache.get(component, fail)
    assert cache.resident(component) is None
    loaded = cache.get(component, object)
    assert cache.get(component, lambda: pytest.fail("reload")) is loaded
    cache.drop()
    assert cache.resident(component) is None


def test_krea_residency_measures_loaded_components_and_evicts_them():
    manager = ResidencyManager(budget_bytes=1_000_000)
    pipe = Krea2Pipeline(krea2_models(), components=isolated_cache(manager))
    assert manager.resident_bytes() == 0

    dit = torch.nn.Linear(2, 2)
    encoder = torch.nn.Linear(3, 3)
    vae = torch.nn.Linear(4, 4)
    pipe.install("dit", (dit, {}))
    pipe.install("text_encoder", encoder)
    pipe.install("vae", vae)
    sizes = {item["role"]: item["bytes"] for item in manager.resident()}
    assert sizes == {
        "dit": tensor_bytes(dit),
        "text_encoder": tensor_bytes(encoder),
        "vae": tensor_bytes(vae),
    }

    incoming = MemoryReservation("fake", "fake:request", 1, 1, keep_foreign=True)
    assert manager.activate("fake", incoming) == []
    assert pipe.loaded("dit")[0] is dit
    manager.release_all()
    assert pipe.loaded("dit") is None and pipe.loaded("vae") is None
    assert manager.resident_bytes() == 0


def test_descriptions_use_the_active_vision_language_runtime_without_replacing_its_dit(monkeypatch):
    backend = fresh_krea2_backend(monkeypatch)
    cfg = cpu_config(save=False, fp8_backend="convert", int8_backend="convert")
    pipe = workflow._cached_pipeline(*_planned(cfg))
    pipe.install("dit", (torch.nn.Linear(1, 1), {}))
    conditioning = workflow._conditioning_pipeline(cfg)
    assert conditioning is pipe
    conditioning.install("text_encoder", torch.nn.Linear(1, 1))
    assert pipe.loaded("dit") is not None
    residency = backend.components.residency
    assert {item["role"] for item in residency.resident()} == {"dit", "text_encoder"}
    assert pipe.models.fp8_backend == "convert"
    assert pipe.models.int8_backend == "convert"


def test_changing_only_text_encoder_preserves_one_dit(monkeypatch):
    backend = fresh_krea2_backend(monkeypatch)
    cfg = cpu_config(save=False)
    first = workflow._cached_pipeline(*_planned(cfg))
    model = torch.nn.Linear(1, 1)
    first.install("dit", (model, {}))
    first.prompt_cache().put("old", (0, torch.zeros(1)))
    second = workflow._cached_pipeline(*_planned(replace(cfg, text_encoder_model_name="other.safetensors")))
    assert second.dit is model
    assert first.loaded("dit")[0] is model
    assert not len(second.prompt_cache())
    assert backend.runtimes.current() is second


def test_changing_only_vae_keeps_prepared_text_but_not_source_projections(monkeypatch):
    backend = fresh_krea2_backend(monkeypatch)
    cfg = cpu_config(save=False)
    first = workflow._cached_pipeline(*_planned(cfg))
    first.install("dit", (torch.nn.Linear(1, 1), {}))
    cond = torch.zeros(1, 3, 8)
    first._cache("prepared_contexts").put((id(cond), 1, 0.0, 1.0), (cond, cond + 1))
    first.reference_cache().put(("ref",), cond)
    first._cache("projected_sources").put(("ref",), object())
    prepared = list(first._cache("prepared_contexts"))
    second = workflow._cached_pipeline(*_planned(replace(cfg, vae_name="other.safetensors")))
    assert list(second._cache("prepared_contexts")) == prepared
    assert not len(second.reference_cache())
    assert not len(second._cache("projected_sources"))


def test_positive_cache_is_bounded(monkeypatch):
    pipe = Krea2Pipeline(krea2_models())
    calls = []
    monkeypatch.setattr(
        krea2_conditioning, "encode",
        lambda _encoder, prompt, *_args, **_kwargs: calls.append(prompt) or torch.zeros(1, 2, 8),
    )
    pipe.install("text_encoder", SimpleNamespace())
    first = pipe.encode_prompt("repeat")
    assert pipe.encode_prompt("repeat") is first
    for index in range(20):
        pipe.encode_prompt(str(index))
    assert len(pipe.prompt_cache()) == pipe.prompt_cache().max_entries == 16
    assert calls.count("repeat") == 1


def test_conditioning_cache_byte_bound_evicts_oldest_and_oversized_values():
    cache = LruCache(4, max_bytes=16)
    first, second = torch.zeros(4), torch.ones(4)
    cache.put("first", (0, first))
    cache.put("second", (0, second))
    assert list(cache) == ["second"]
    oversized = torch.zeros(8)
    assert cache.put("large", oversized) is oversized
    # Too large to keep, it is returned without evicting what fits.
    assert list(cache) == ["second"]


def test_prepared_context_cache_keeps_both_guidance_sources():
    pipe = Krea2Pipeline(krea2_models())
    calls = []

    def prepare(cond, batch_size, *settings):
        calls.append((id(cond), batch_size, settings))
        return cond + 1

    pipe.install("dit", (SimpleNamespace(prepare_context=prepare), {}))
    positive, negative = torch.zeros(1, 3, 8), torch.ones(1, 3, 8)
    for _ in range(3):
        pipe._prepare_context(positive, 1, 0.0, 1.0)
        pipe._prepare_context(negative, 1, 0.0, 1.0)
    assert len(calls) == 2
    for batch in range(2, 12):
        pipe._prepare_context(positive, batch, 0.0, 1.0)
    assert len(pipe._cache("prepared_contexts")) == 8


def test_prepared_context_cache_hits_per_item_conditioning_slices():
    """Seed variance renders a batch item by item from slices of one batch
    conditioning: each slice is a new view, yet the same item hits."""
    from imago import sampling

    pipe = Krea2Pipeline(krea2_models())
    calls = []
    pipe.install("dit", (SimpleNamespace(prepare_context=lambda cond, *_args: calls.append(1) or cond + 1), {}))
    batch = torch.arange(3.0).reshape(3, 1, 1).expand(3, 2, 4).contiguous()
    for _ in range(2):
        contexts = [pipe._prepare_context(sampling.batch_item(batch, index, 3), 1, 0.0, 1.0) for index in range(3)]
    assert len(calls) == 3
    assert [float(context.mean()) for context in contexts] == [1.0, 2.0, 3.0]
    assert len(pipe._cache("prepared_contexts")) == 3


def test_lru_bounds_count_tensors_inside_dataclasses():
    from dataclasses import dataclass

    @dataclass(frozen=True)
    class Prepared:
        tokens: tuple[torch.Tensor, ...]
        grid: tuple[int, int]
        extra: dict

    cache = LruCache(4, max_bytes=100)
    value = Prepared((torch.zeros(10),), (1, 1), {"bias": torch.zeros(10)})
    cache.put("a", value)
    assert cache._bytes == 80
    cache.put("b", value)
    assert list(cache) == ["b"]


def fake_scaled_mm(a, b, *, scale_a, scale_b, bias, out_dtype, **kwargs):
    output = ((a.float() * scale_a) @ (b.float() * scale_b)).to(out_dtype)
    return output if bias is None else output + bias


def native_linear(width, output_width):
    adapter = LowRankAdapter(
        torch.randn(2, width), torch.randn(output_width, 2),
        0.25, torch.bfloat16, torch.device("cpu"),
    )
    return native_fp8.NativeFP8Linear(
        torch.randn(output_width, width).to(torch.float8_e4m3fn),
        torch.linspace(0.1, 0.2, output_width).reshape(1, -1),
        torch.bfloat16, None, torch.nn.ModuleList([adapter]),
    )


def test_native_projection_group_shares_quantization_and_preserves_adapters(monkeypatch):
    quantized_calls = []

    def record_mm(a, b, **kwargs):
        quantized_calls.append((a.view(torch.uint8).clone(), kwargs["scale_a"].clone()))
        return fake_scaled_mm(a, b, **kwargs)

    monkeypatch.setattr(torch, "_scaled_mm", record_mm)
    linears = tuple(native_linear(16, size) for size in (16, 32, 16, 16))
    inputs = torch.randn(2, 3, 16, dtype=torch.bfloat16)
    inputs[0, 0].zero_()
    original_inputs = inputs.clone()
    expected = tuple(linear(inputs) for linear in linears)
    expected_quantized = quantized_calls.copy()
    quantized_calls.clear()
    original = native_fp8._dynamic_per_row_quantize
    calls = []

    def quantize(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(native_fp8, "_dynamic_per_row_quantize", quantize)
    actual = native_fp8.linear_group(inputs, linears)
    assert len(calls) == 1
    for before, after in zip(expected, actual):
        assert torch.equal(before, after)
    for (expected_bits, expected_scale), (actual_bits, actual_scale) in zip(
        expected_quantized, quantized_calls,
    ):
        assert torch.equal(expected_bits, actual_bits)
        assert torch.equal(expected_scale, actual_scale)
    assert torch.equal(inputs, original_inputs)
    assert all(layer.adapters[0].down.dtype == torch.bfloat16 for layer in linears)


def test_native_swiglu_shares_gate_up_quantization(monkeypatch):
    monkeypatch.setattr(torch, "_scaled_mm", fake_scaled_mm)
    module = SwiGLU(16, 1)
    module.gate, module.up = native_linear(16, 32), native_linear(16, 32)
    module.down = torch.nn.Linear(32, 16, bias=False).to(torch.bfloat16)
    inputs = torch.randn(1, 5, 16, dtype=torch.bfloat16)
    expected = module.down(F.silu(module.gate(inputs)) * module.up(inputs))
    original = native_fp8._dynamic_per_row_quantize
    calls = []
    monkeypatch.setattr(
        native_fp8, "_dynamic_per_row_quantize",
        lambda *args: calls.append(True) or original(*args),
    )
    actual = module(inputs)
    assert len(calls) == 1
    assert torch.equal(actual, expected)


@pytest.mark.parametrize("batch,kvheads", [(1, 1), (2, 1), (2, 2), (1, 4)])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mask_value", [None, 0.0, 1.0])
def test_factored_edit_attention_matches_dense_bias(
    batch, kvheads, dtype, mask_value, device="cpu"
):
    mask = (
        None if mask_value is None
        else torch.full((1, 4, 4), mask_value, device=device)
    )
    bias = edit._reference_attention_bias(
        [1.25, 2.0], mask, 3, [4, 4], 6, [(2, 2), (2, 2)], device, dtype,
    )
    length = 17
    q = torch.randn(batch, length, 4, 8, dtype=dtype, device=device).transpose(1, 2)
    k = torch.randn(batch, length, kvheads, 8, dtype=dtype, device=device).transpose(1, 2)
    v = torch.randn_like(k)
    dense = torch.zeros(1, 1, length, length, dtype=dtype, device=device)
    dense[:, :, bias.target_start:] = bias.key_bias
    expected = F.scaled_dot_product_attention(q, k, v, attn_mask=dense, enable_gqa=True)
    actual = reference_attention(q, k, v, bias)
    tolerance = 2e-6 if dtype == torch.float32 else 0.016
    torch.testing.assert_close(actual, expected, atol=tolerance, rtol=tolerance)
    assert bias.key_bias.numel() == length
    assert bias.target_start == 11


def test_edit_head_only_projects_target_and_plain_head_layout_is_preserved():
    model = SingleStreamDiT(Krea2Config(
        features=32, tdim=8, txtdim=16, heads=2, kvheads=1,
        multiplier=1, layers=1, patch=2, channels=16, txtlayers=2,
        txtheads=2, txtkvheads=1,
    )).eval()
    lengths = []
    hook = model.last.register_forward_pre_hook(lambda module, args: lengths.append(args[0].shape[1]))
    latent = torch.randn(1, 16, 4, 4)
    context = torch.randn(1, 3, 32)
    with torch.no_grad():
        model(latent, torch.ones(1), context, context_is_prepared=True)
        prepared = edit.prepare_edit(model, [latent, latent], latent, 3)
        edit.edit_forward(model, latent, torch.ones(1), context, prepared)
    hook.remove()
    assert lengths == [7, 4]
    last = LastLayer(32, 2, 16)
    values, time = torch.randn(2, 15, 32), torch.randn(2, 2, 32)
    torch.testing.assert_close(last(values, time)[:, 10:], last(values[:, 10:], time))


def stub_encoder():
    encoder = Qwen3VLTextEncoder.__new__(Qwen3VLTextEncoder)
    torch.nn.Module.__init__(encoder)
    encoder.device = torch.device("cpu")
    encoder.dtype = torch.float32
    encoder._visual_features = LruCache(8, max_bytes=128 * 1024**2)
    return encoder


def test_reference_feature_cache_is_independent_of_prompt_and_bounded():
    encoder = stub_encoder()

    class Visual(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.ones(1))
            self.calls = 0

        def forward(self, patches, grid_thw):
            self.calls += 1
            features = torch.ones(int(grid_thw.prod()) // 4, 8)
            return features, [features + 1]

    visual = Visual()
    image = torch.zeros(1, 64, 64, 3)
    first = encoder._reference_features(visual, image, 768, "sha-a")
    again = encoder._reference_features(visual, image.clone(), 768, "sha-a")
    # A hit is the cached host copy moved to the encoder's device.
    assert torch.equal(again[0], first[0]) and torch.equal(again[1][0], first[1][0])
    encoder._reference_features(visual, image, 512, "sha-a")
    encoder._reference_features(visual, image, 768, "sha-b")
    assert visual.calls == 3
    for index in range(10):
        encoder._reference_features(visual, image, 768, str(index))
    assert len(encoder._visual_features) == 8


def test_grounded_metadata_stays_on_cpu_before_device_transfer(monkeypatch):
    encoder = stub_encoder()
    encoder.device = torch.device("meta")
    encoder.config = SimpleNamespace(
        image_token_id=99, vision_config=SimpleNamespace(spatial_merge_size=2),
    )
    encoder.tokenizer = lambda conversation, **kwargs: {
        "input_ids": [1] + [99] * conversation.count(IMAGE_PAD) + [2]
    }
    encoder.model = SimpleNamespace(
        embed_tokens=lambda ids: torch.empty(*ids.shape, 8, device="meta")
    )
    encoder._load_visual = lambda: object()
    encoder._reference_features = lambda *args: (
        torch.empty(4, 8, device="meta"),
        [torch.empty(4, 8, device="meta")],
        torch.tensor([[1, 4, 4]]),
    )
    prepared = encoder._prepare_multimodal_prompt(
        f"reference {IMAGE_PAD} prompt", [torch.zeros(1, 32, 32, 3)], 768,
        reference_keys=("sha-a",),
    )
    assert prepared.input_ids.device.type == "meta"
    assert prepared.position_ids.device.type == "meta"
    assert isinstance(prepared.next_position, int)
    assert prepared.attention_mask.device.type == "meta"


def test_grounded_qwen_preserves_explicit_mask_for_repeated_mrope_positions():
    from transformers import Qwen3VLTextConfig, Qwen3VLTextModel

    config = Qwen3VLTextConfig(
        vocab_size=128, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8,
        rope_scaling={
            "rope_type": "default", "mrope_section": [1, 1, 2],
            "mrope_interleaved": True,
        },
    )
    model = Qwen3VLTextModel(config).eval()
    ids = torch.tensor([[1, 2, 99, 99, 99, 99, 3]])
    positions = multimodal_position_ids(ids, [torch.tensor([[1, 4, 4]])], 99)
    encoder = stub_encoder()
    encoder.config = SimpleNamespace(
        image_token_id=99, vision_config=SimpleNamespace(spatial_merge_size=2),
    )
    encoder.model = model
    encoder.tokenizer = lambda *args, **kwargs: {"input_ids": ids[0].tolist()}
    encoder._load_visual = lambda: object()
    encoder._reference_features = lambda *args: (
        torch.zeros(4, 16), [], torch.tensor([[1, 4, 4]]),
    )
    prepared = encoder._prepare_multimodal_prompt(
        IMAGE_PAD, [torch.zeros(1, 32, 32, 3)], 768,
    )
    with torch.no_grad():
        expected = model(
            input_ids=ids, position_ids=positions,
            attention_mask=torch.ones_like(ids), output_hidden_states=True, use_cache=False,
        )
        actual = model(
            input_ids=ids, position_ids=positions,
            attention_mask=prepared.attention_mask,
            output_hidden_states=True, use_cache=False,
        )
    for before, after in zip(expected.hidden_states, actual.hidden_states):
        assert torch.equal(before, after)


def test_layer_outputs_match_hidden_states_and_neutral_padding():
    """Decoder-layer outputs are ``hidden_states[layer + 1]`` of the same
    forward, and the neutral reference runs the padding token in their place."""
    from transformers import Qwen3VLTextConfig, Qwen3VLTextModel

    torch.manual_seed(0)
    config = Qwen3VLTextConfig(
        vocab_size=128, hidden_size=16, intermediate_size=32,
        num_hidden_layers=3, num_attention_heads=2, num_key_value_heads=1,
        head_dim=8,
        rope_scaling={
            "rope_type": "default", "mrope_section": [1, 1, 2],
            "mrope_interleaved": True,
        },
    )
    model = Qwen3VLTextModel(config).eval()
    ids = [1, 2, 7, 9, 3]

    class Tokenizer:
        pad_token_id = 5

        def __call__(self, *_args, **_kwargs):
            return {"input_ids": list(ids)}

    encoder = stub_encoder()
    encoder.model = model
    encoder.tokenizer = Tokenizer()
    with torch.no_grad():
        plain = model(
            input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
            output_hidden_states=True, use_cache=False,
        )
        padded = model(
            input_ids=torch.full((1, len(ids)), 5), attention_mask=torch.ones(1, len(ids), dtype=torch.long),
            output_hidden_states=True, use_cache=False,
        )
        masks = []
        hook = model.register_forward_pre_hook(
            lambda module, inputs, kwargs: masks.append(kwargs["attention_mask"]),
            with_kwargs=True,
        )
        try:
            result = encoder.layer_outputs("conversation", (0, 1), neutral=True)
        finally:
            hook.remove()
    assert len(masks) == 2 and all(torch.equal(mask, torch.ones(1, len(ids), dtype=torch.long)) for mask in masks)
    assert result.tokens == ids and result.conversation == "conversation"
    for slot, layer in enumerate((0, 1)):
        assert torch.equal(result.outputs[slot], plain.hidden_states[layer + 1])
        assert torch.equal(result.neutral[slot], padded.hidden_states[layer + 1])
    assert encoder.layer_outputs("conversation", (0,)).neutral is None


@pytest.mark.parametrize("weight,expected_calls", [(1.0, 1), (1.5, 2)])
@pytest.mark.parametrize("grounded", [False, True])
def test_unit_weight_skips_neutral_forward(monkeypatch, weight, expected_calls, grounded):
    forwards = []

    def layer_outputs(conversation, layers, *, neutral=False, **_kwargs):
        forwards.extend([True] * (2 if neutral else 1))
        outputs = tuple(torch.ones(1, 3, 4) for _ in layers)
        return LayerOutputs(outputs, [1, 2, 3], conversation, outputs if neutral else None)

    encoder = SimpleNamespace(layer_outputs=layer_outputs, tokenizer=None)
    monkeypatch.setattr(krea2_conditioning, "template_end", lambda tokens: 0)
    monkeypatch.setattr(krea2_conditioning, "map_token_weights", lambda *args: (TokenWeight(1, weight),))
    result = krea2_conditioning.encode(
        encoder, f"(artifact:{weight})", "{}",
        images=[torch.zeros(1, 32, 32, 3)] if grounded else (), weighted=True,
    )
    assert result.shape == (1, 3, len(TEXT_DECODER_LAYERS) * 4)
    assert len(forwards) == expected_calls


def test_decoded_input_cache_invalidates_replacement_and_mutation(tmp_path, monkeypatch):
    monkeypatch.setattr(workflow, "_INPUT_CACHE", LruCache(8, size_of=lambda entry: entry[1].tensor.nbytes))
    path = tmp_path / "input.png"
    Image.new("RGB", (16, 16), "red").save(path)
    original_read = type(path).read_bytes
    calls = []
    monkeypatch.setattr(
        type(path), "read_bytes", lambda source: calls.append(source) or original_read(source),
    )
    first = workflow._load_input_image(str(path))
    assert workflow._load_input_image(str(path)) is first
    assert len(calls) == 1
    first.tensor.zero_()
    assert workflow._load_input_image(str(path)) is not first
    stamp = path.stat()
    Image.new("RGB", (16, 16), "blue").save(path)
    os.utime(path, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    changed = workflow._load_input_image(str(path))
    assert changed.identifier != first.identifier
    assert changed.tensor[0, 0, 0, 2] == 1
    assert len(calls) == 3
    path.unlink()
    with pytest.raises(FileNotFoundError):
        workflow._load_input_image(str(path))


def test_decoded_input_cache_obeys_byte_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(
        workflow, "_INPUT_CACHE", LruCache(8, max_bytes=100, size_of=lambda entry: entry[1].tensor.nbytes),
    )
    path = tmp_path / "large.png"
    Image.new("RGB", (16, 16), "red").save(path)
    workflow._load_input_image(str(path))
    assert not len(workflow._INPUT_CACHE)


def test_workflow_saves_outside_inference_and_deduplicates_aliased_stages(monkeypatch):
    coordinator = workflow._InferenceCoordinator()
    monkeypatch.setattr(workflow, "_INFERENCE_COORDINATOR", coordinator)
    cfg = cpu_config(save=True, save_intermediates=True)
    final, base = torch.ones(1, 32, 32, 3), torch.zeros(1, 32, 32, 3)
    result = workflow.WorkflowResult(
        image=final, prompt="prompt", width=32, height=32,
        stages={"base": base, "tiled_redraw": base.view_as(base), "color_match": base, "seedvr2": final},
    )

    def preflight(config):
        assert not coordinator._active

    def infer(config, progress, *, inputs):
        assert coordinator._active
        return workflow._WorkflowOutput(
            result,
            cfg,
            workflow.resolve_execution_plan(cfg),
            {},
            "prompt",
        )

    saved = []

    def save(*args, image_stage="final", **kwargs):
        assert not coordinator._active
        assert workflow._OUTPUT_LOCK.locked()
        with coordinator.acquire(interactive=True):
            saved.append(image_stage)
        return ["saved.jpg"]

    monkeypatch.setattr(workflow, "preflight", preflight)
    monkeypatch.setattr(workflow, "_run_workflow", infer)
    monkeypatch.setattr(workflow.image_output, "save_image_batch", save)
    assert workflow.run_workflow(cfg) is result
    assert saved == ["final", "base"]
    assert result.paths == ["saved.jpg"]
    assert "save" in result.timings


def test_workflow_decodes_references_before_acquiring_inference(monkeypatch):
    coordinator = workflow._InferenceCoordinator()
    monkeypatch.setattr(workflow, "_INFERENCE_COORDINATOR", coordinator)
    monkeypatch.setattr(workflow, "preflight", lambda cfg: None)
    cfg = cpu_config(save=False).with_references(
        "identity",
        (("subject", "subject.png", ""), ("scene", "scene.png", ""), ("subject_mask", "mask.png", "")),
    )
    image = torch.zeros(1, 32, 32, 3)
    result = workflow.WorkflowResult(image, "prompt", 32, 32)
    calls = []

    def load(path, **_options):
        assert not coordinator._active
        calls.append(path)
        return workflow.LoadedInput(image, {"name": path, "sha256": path})

    def infer(config, progress, *, inputs):
        assert coordinator._active
        assert [(role, type(item)) for role, _id, item in inputs] == [
            ("subject", workflow.LoadedInput),
            ("scene", workflow.LoadedInput),
            ("subject_mask", workflow.LoadedInput),
        ]
        return workflow._WorkflowOutput(
            result,
            cfg,
            workflow.resolve_execution_plan(cfg),
            {},
            "prompt",
        )

    monkeypatch.setattr(workflow, "_load_input_image", load)
    monkeypatch.setattr(workflow, "_load_input_mask", load)
    monkeypatch.setattr(workflow, "_run_workflow", infer)
    assert workflow.run_workflow(cfg) is result
    assert calls == ["subject.png", "scene.png", "mask.png"]


def test_only_cuda_capture_frees_cached_memory_or_synchronizes_the_device():
    """Freeing cached memory or synchronizing the device on one thread breaks
    a CUDA graph capture on another, so every such call waits on the capture
    lock in ``cuda_capture``."""
    import re
    from pathlib import Path

    import imago

    root = Path(imago.__file__).parent
    raw = re.compile(r"torch\.cuda\.(empty_cache|synchronize)\(")
    offenders = [
        str(path.relative_to(root)) for path in root.rglob("*.py")
        if path.name != "cuda_capture.py" and raw.search(path.read_text())
    ]
    assert offenders == []
