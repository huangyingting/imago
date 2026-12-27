"""SeedVR2's DiT on the shared quantized loader.

``_frozen_configure_dit`` is a frozen copy of the loader SeedVR2 carried
before it moved onto ``loaders.load_quantized_into`` and
``loaders.finalize_dit_quantization``. Every capability, compute dtype,
requested backend, free-memory case and checkpoint storage must leave the
same tensors (dtype and bytes), the same module types and the same backend,
so a render is bit-identical.
"""

from __future__ import annotations

import functools
import itertools
from types import SimpleNamespace

import pytest
import torch
from omegaconf import OmegaConf

from imago import loaders, quantization
from imago.quantization import marlin, native_fp8
from imago.quantization import AUTO_CONVERT_HEADROOM_BYTES, FLOAT8_DTYPES

pytestmark = pytest.mark.skipif(
    not hasattr(torch, "float8_e4m3fn"), reason="PyTorch build has no float8 dtype",
)

#: A NaDiT small enough for the CPU whose linears include ones native FP8 and
#: Marlin both run (128 -> 384), ones only native FP8 runs (128 -> 8 is not
#: Marlin aligned) and ones neither runs (20 -> 128).
DIT_ARGS = dict(
    vid_in_channels=5, vid_out_channels=2, vid_dim=128, txt_in_dim=48,
    txt_dim=128, emb_dim=768, heads=1, head_dim=128, expand_ratio=2,
    norm="fusedrms", norm_eps=1e-5, ada="single", qk_bias=False, qk_rope=True,
    qk_norm="fusedrms", patch_size=(1, 2, 2), num_layers=2, block_type="mmdit_sr",
    window=(4, 20, 20), window_method=("720pwin_by_size_bysize", "720pswin_by_size_bysize"),
)

#: (native FP8 compute dtypes, Marlin compute dtypes) per GPU.
CAPABILITIES = {
    "hopper": ({torch.float16, torch.bfloat16}, {torch.float16, torch.bfloat16}),
    "ada": ({torch.bfloat16}, {torch.float16, torch.bfloat16}),
    "ampere": (set(), {torch.float16, torch.bfloat16}),
    "volta": (set(), set()),
}
FREE_BYTES = {"roomy": 1 << 40, "tight": AUTO_CONVERT_HEADROOM_BYTES}


def _dit():
    from imago.seedvr2.dit.nadit import NaDiT

    return NaDiT(**DIT_ARGS)


@functools.lru_cache(maxsize=None)
def _checkpoint(storage: str) -> dict[str, torch.Tensor]:
    """A checkpoint for the tiny DiT. ``fp8`` stores the linear weights, the
    norms, the modulation and one RoPE buffer in E4M3FN and the rest in mixed
    compute dtypes, as the published SeedVR2 FP8 files do; ``fp8_e5m2`` also
    has one E5M2 weight. Callers copy the cached mapping."""
    torch.manual_seed(3)
    with torch.device("cpu"):
        state = {key: value.clone() for key, value in _dit().state_dict().items()}
    if storage == "compute":
        return {key: value.to(torch.float16) for key, value in state.items()}
    e4m3 = torch.float8_e4m3fn
    stored = {}
    for key, value in state.items():
        if key == "vid_in.proj.weight":
            stored[key] = value
        elif value.ndim == 2 or ".norm_" in key or ".ada." in key or key == "blocks.0.attn.rope.rope.freqs":
            stored[key] = value.to(e4m3)
        elif key.endswith(".bias"):
            stored[key] = value.to(torch.float16)
        else:
            stored[key] = value
    if storage == "fp8_e5m2":
        stored["blocks.1.mlp.txt.proj_in.weight"] = state["blocks.1.mlp.txt.proj_in.weight"].to(torch.float8_e5m2)
    return stored


# --- the loader SeedVR2 carried, frozen ---------------------------------------


def _frozen_resolve(requested, device, dtype, converted_bytes, *, available_bytes=None):
    if requested != "auto":
        return loaders.resolve_fp8_backend(requested, device, dtype)
    if native_fp8.device_supports_native_fp8(device, dtype):
        return "native"
    if quantization.conversion_fits_device(device, converted_bytes, available_bytes=available_bytes):
        return "convert"
    if dtype in {torch.float16, torch.bfloat16} and marlin.device_supports_marlin(device, dtype):
        return "marlin"
    return "convert"


def _frozen_configure_dit(state_source, device, dtype, fp8_backend):
    from imago.seedvr2.parallel import meta_non_persistent_buffer_init_fn

    if fp8_backend not in marlin.WEIGHT_ONLY_FP8_BACKENDS:
        raise ValueError(f"unsupported SeedVR2 FP8 backend {fp8_backend!r}")
    if fp8_backend == "native":
        _frozen_resolve("native", device, dtype, 0)
    with torch.device("meta"):
        dit = _dit()
    available_bytes = quantization.cuda_free_memory(device)
    preserve_float8 = (
        fp8_backend in {"native", "marlin"}
        or native_fp8.device_supports_native_fp8(device, dtype)
        or (
            fp8_backend == "auto"
            and dtype in {torch.float16, torch.bfloat16}
            and marlin.device_supports_marlin(device, dtype)
        )
    )
    state = state_source()
    if not (preserve_float8 and quantization.state_uses_float8(state)):
        state = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in state.items()}
    has_float8 = quantization.state_uses_float8(state)
    converted_bytes = quantization.converted_state_nbytes(state, dtype)
    native_auto = has_float8 and fp8_backend == "auto" and native_fp8.device_supports_native_fp8(device, dtype)
    reservation = (
        quantization.try_reserve_conversion(device, converted_bytes, available_bytes=available_bytes)
        if has_float8 and fp8_backend == "auto" and not native_auto
        else None
    )
    selected = (
        "convert"
        if reservation is not None
        else _frozen_resolve(
            fp8_backend, device, dtype, converted_bytes,
            available_bytes=0 if fp8_backend == "auto" else None,
        )
        if has_float8
        else None
    )
    if selected == "marlin" and any(
        t.dtype in FLOAT8_DTYPES and t.dtype != torch.float8_e4m3fn for t in state.values()
    ):
        if fp8_backend == "marlin":
            raise RuntimeError("Marlin FP8 only supports float8_e4m3fn checkpoints")
        selected = "convert"
    if selected == "convert" and has_float8:
        state = {k: (v.to(dtype) if v.is_floating_point() else v) for k, v in state.items()}
    dit.load_state_dict(state, strict=True, assign=True)
    dit = meta_non_persistent_buffer_init_fn(dit)
    del state
    if selected == "native":
        for module in dit.modules():
            for name, buffer in module._buffers.items():
                if buffer is not None and buffer.dtype in FLOAT8_DTYPES:
                    module._buffers[name] = buffer.to(dtype)
        native_fp8.convert_native_fp8_linears(dit, dtype)
    elif selected == "marlin":
        if not marlin.convert_fp8_linears(dit, dtype).converted:
            raise RuntimeError("Marlin FP8 selected but no compatible FP8 linear layers were found")
    if selected == "native":
        dit.to(device=device)
    else:
        dit.to(device=device, dtype=dtype)
    return dit.eval().requires_grad_(False), selected


# --- the simulated GPU ---------------------------------------------------------


@pytest.fixture
def simulated_gpu(monkeypatch):
    """Capability and memory answers of a GPU, with the FP8 kernels built
    from their CPU-side parts (their packing and GEMMs need CUDA)."""

    def configure(capability: str, free_bytes: int):
        native_dtypes, marlin_dtypes = CAPABILITIES[capability]

        def reserve(device, converted_bytes, *, available_bytes=None):
            available = free_bytes if available_bytes is None else available_bytes
            if available < converted_bytes + AUTO_CONVERT_HEADROOM_BYTES:
                return None
            return SimpleNamespace(release=lambda: None)

        monkeypatch.setattr(native_fp8, "device_supports_native_fp8", lambda device, dtype=None: dtype in native_dtypes)
        monkeypatch.setattr(marlin, "device_supports_marlin", lambda device, dtype=None: dtype in marlin_dtypes)
        monkeypatch.setattr(quantization, "cuda_free_memory", lambda device: free_bytes)
        monkeypatch.setattr(quantization, "try_reserve_conversion", reserve)
        monkeypatch.setattr(
            quantization, "conversion_fits_device",
            lambda device, converted_bytes, *, available_bytes=None: (
                (free_bytes if available_bytes is None else available_bytes)
                >= converted_bytes + AUTO_CONVERT_HEADROOM_BYTES
            ),
        )

    def native_from_weight(cls, weight, input_dtype, *, weight_scale=None, bias=None, adapters=None):
        scale = native_fp8._linear_weight_scale(weight_scale, weight.shape[0], torch.float32, weight.device)
        return cls(weight, scale, input_dtype, bias, adapters)

    def marlin_from_weight(cls, weight, input_dtype, *, weight_scale=None, bias=None, adapters=None):
        size_n, size_k = weight.shape
        return cls(
            marlin._pack_fp8_weight(weight), torch.ones(1, size_n, dtype=input_dtype),
            torch.zeros(1, dtype=torch.int), size_k, size_n,
            bias.detach().to(input_dtype) if bias is not None else None, adapters,
        )

    monkeypatch.setattr(native_fp8.NativeFP8Linear, "from_weight", classmethod(native_from_weight))
    monkeypatch.setattr(marlin.MarlinFP8Linear, "from_weight", classmethod(marlin_from_weight))
    return configure


def _snapshot(model: torch.nn.Module):
    tensors = dict(model.named_parameters())
    tensors.update(model.named_buffers())
    return (
        {name: type(module).__name__ for name, module in model.named_modules()},
        {name: tensor.dtype for name, tensor in tensors.items()},
        {name: tensor.reshape(-1).view(torch.uint8) for name, tensor in tensors.items()},
    )


def _outcome(load):
    try:
        return load(), None
    except (RuntimeError, ValueError) as error:
        return None, str(error)


STORAGES = ("compute", "fp8", "fp8_e5m2")
#: No GPU runs FP8 kernels with float32 activations, so one stands for all.
CASES = [
    *itertools.product(
        CAPABILITIES, (torch.bfloat16, torch.float16),
        marlin.WEIGHT_ONLY_FP8_BACKENDS, FREE_BYTES, STORAGES,
    ),
    *itertools.product(("hopper",), (torch.float32,), marlin.WEIGHT_ONLY_FP8_BACKENDS, FREE_BYTES, STORAGES),
]


@pytest.mark.parametrize(
    "capability,dtype,fp8_backend,memory,storage", CASES, ids=lambda value: str(value).removeprefix("torch."),
)
def test_shared_loader_reproduces_the_frozen_seedvr2_loader(
    monkeypatch, simulated_gpu, capability, dtype, fp8_backend, memory, storage,
):
    import imago.seedvr2.infer as infer

    simulated_gpu(capability, FREE_BYTES[memory])
    checkpoint = _checkpoint(storage)
    expected, expected_error = _outcome(
        lambda: _frozen_configure_dit(lambda: dict(checkpoint), "cpu", dtype, fp8_backend),
    )

    monkeypatch.setattr(infer, "create_object", lambda _config: _dit())
    monkeypatch.setattr(loaders, "load_state_dict", lambda path, prefix=None, *, device="cpu": dict(checkpoint))
    config = OmegaConf.create({
        "dit": {"dtype": str(dtype).removeprefix("torch."), "gradient_checkpoint": False, "model": {}},
    })
    runner = infer.VideoDiffusionInfer(config, device="cpu")

    def load():
        runner.configure_dit_model(checkpoint="dit.safetensors", fp8_backend=fp8_backend)
        plan = getattr(runner.dit, "_fp8_load_plan", None)
        return runner.dit, plan.backend if plan is not None else None

    actual, actual_error = _outcome(load)
    assert (actual_error is None) == (expected_error is None), (actual_error, expected_error)
    if expected_error is not None:
        assert actual_error == expected_error
        return
    expected_model, expected_backend = expected
    actual_model, actual_backend = actual
    # The frozen loader names a compute-dtype checkpoint's backend None.
    assert actual_backend == (expected_backend if expected_backend != "convert" else None)
    expected_types, expected_dtypes, expected_bytes = _snapshot(expected_model)
    actual_types, actual_dtypes, actual_bytes = _snapshot(actual_model)
    assert actual_types == expected_types
    assert actual_dtypes == expected_dtypes
    assert actual_bytes.keys() == expected_bytes.keys()
    for name, data in expected_bytes.items():
        assert torch.equal(actual_bytes[name], data), name
    assert not any(parameter.requires_grad for parameter in actual_model.parameters())
    assert not actual_model.training


def test_the_cases_cover_every_backend_the_frozen_loader_selects(simulated_gpu):
    selected = set()
    for capability, dtype in itertools.product(CAPABILITIES, (torch.bfloat16, torch.float16)):
        for memory in FREE_BYTES:
            simulated_gpu(capability, FREE_BYTES[memory])
            checkpoint = _checkpoint("fp8")
            _model, backend = _frozen_configure_dit(lambda: dict(checkpoint), "cpu", dtype, "auto")
            selected.add(backend)
    # None: a GPU with neither kernel converted the checkpoint as it read it.
    assert selected == {"native", "marlin", "convert", None}
