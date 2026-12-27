"""Backend tuning and ``torch.compile`` helpers.

The pipeline always takes the fastest path that is numerically safe and falls
back silently when a backend is missing or a graph refuses to compile, so none
of this is exposed as user-facing configuration.

``torch.compile`` results are cached by Inductor in ``/tmp/torchinductor_$USER``
(or ``$TORCHINDUCTOR_CACHE_DIR``), so the ~20 s first compile becomes ~3 s in
every later process on the same machine.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import types
from typing import Any, TypeVar

import torch
from .quantization.native_fp8 import device_supports_native_fp8
from .quantization.marlin import device_supports_marlin
from .quantization.int8 import device_supports_int8, device_supports_int8_attention

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=torch.nn.Module)

__all__ = [
    "tune_backends",
    "compile_module",
    "compile_repeated_blocks",
    "channels_last",
    "detect_gpu_acceleration_profile",
    "format_gpu_acceleration_summary",
]

_TUNED = False


def tune_backends() -> None:
    """Enable the backend flags that cost nothing and change no results."""
    global _TUNED
    if _TUNED or not torch.cuda.is_available():
        return
    _TUNED = True
    # cuDNN's benchmark search times algorithms per process and can pick a
    # different one each start, so the same seed rendered differently across
    # restarts; its heuristic choice is reproducible and measured no slower.
    torch.backends.cudnn.benchmark = False
    # Ampere+ (A100/H100) accelerates FP32 matmuls (e.g. projections/embeddings)
    # via TF32 tensor cores with zero effect on BF16/FP16 inference paths.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        logger.info(
            "GPU acceleration: %s",
            format_gpu_acceleration_summary(detect_gpu_acceleration_profile()),
        )
    except Exception:  # pragma: no cover - defensive logging only
        pass


def _compile_disabled() -> bool:
    return os.environ.get("TORCHDYNAMO_DISABLE") == "1"


def _is_compile_error(exc: BaseException) -> bool:
    """Return True when ``exc`` originates from TorchDynamo/Inductor/Triton compilation."""
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return False
    mod = getattr(type(exc), "__module__", "") or ""
    if mod.startswith(("torch._dynamo", "torch._inductor", "triton")):
        return True
    try:
        from torch._dynamo.exc import TorchDynamoException

        if isinstance(exc, TorchDynamoException):
            return True
    except Exception:
        pass
    try:
        from torch._inductor.exc import InductorError

        if isinstance(exc, InductorError):
            return True
    except Exception:
        pass
    return False


def _forget_float_specializations() -> None:
    """Start the next trace without floats an earlier compile specialized.

    Dynamo records the symbolic floats it could not lift into graph inputs
    (``zf5``, ``zf88``, ...) in one process-wide set and keeps it after a
    successful compile, so a later, unrelated trace that numbers its floats
    the same way bakes them in as constants. A transformer block compiled
    after another model's VAE decoder thus built a different graph, and the
    same seed rendered differently than in a fresh process. Clearing the set
    before each compiled call keeps every trace independent of what
    compiled before it.
    """
    from torch._dynamo.convert_frame import compile_lock
    from torch._dynamo.symbolic_convert import TensorifyState

    with compile_lock:
        TensorifyState.clear()


def _run_compiled(owner: Any, attribute: str, eager, args, kwargs):
    """Run ``owner``'s compiled callable, falling back to ``eager`` for good
    once compiling fails."""
    compiled = owner.__dict__.get(attribute)
    if compiled is not None:
        _forget_float_specializations()
        try:
            return compiled(*args, **kwargs)
        except Exception as exc:
            if not _is_compile_error(exc):
                raise
            logger.warning(
                "torch.compile failed during execution (%s); falling back to eager",
                exc,
            )
            object.__setattr__(owner, attribute, None)
    return eager(*args, **kwargs)


class _FallbackCompiledModule(torch.nn.Module):
    """Module wrapper that falls back to eager execution if lazy torch.compile fails."""

    def __init__(self, orig_mod: torch.nn.Module, compiled: torch.nn.Module):
        super().__init__()
        self._orig_mod = orig_mod
        # Store outside nn.Module._modules so parameters()/state_dict() mirror orig_mod.
        object.__setattr__(self, "_compiled", compiled)

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self._orig_mod, name)

    def forward(self, *args, **kwargs):
        return _run_compiled(self, "_compiled", self._orig_mod, args, kwargs)


class _FallbackCompiledCallable:
    """Callable wrapper that falls back to eager execution if lazy torch.compile fails."""

    def __init__(self, orig_fn, compiled_fn):
        self._orig_fn = orig_fn
        self._compiled_fn = compiled_fn

    def __call__(self, *args, **kwargs):
        return _run_compiled(self, "_compiled_fn", self._orig_fn, args, kwargs)


def compiled_graphs() -> int:
    """How many graphs TorchDynamo has compiled in this process."""
    from torch._dynamo.utils import counters

    return counters["stats"]["unique_graphs"]


def compile_module(module: M, **kwargs) -> M:
    """``torch.compile`` ``module``, falling back to eager on compile-time or lazy execution errors."""
    if _compile_disabled() or not torch.cuda.is_available():
        return module
    import torch._inductor.config as inductor_config
    import torch.fx.experimental._config as fx_config

    # With Inductor's parallel compile workers, one seed rendered slightly
    # differently from process to process; one thread makes it bit-identical.
    inductor_config.compile_threads = 1
    # One dynamic-shape graph from the first call, without duck sizing, so a
    # module runs the same kernels for an input whatever shapes it saw
    # before. Otherwise a first square input compiles a square-only graph
    # that later inputs bypass, and the same latent decodes differently in a
    # long mixed session than in a fresh one (observed on a shared VAE decoder).
    fx_config.use_duck_shape = False
    kwargs.setdefault("dynamic", True)
    try:
        compiled = torch.compile(module, **kwargs)
    except Exception as exc:  # pragma: no cover - depends on the local toolchain
        logger.debug("torch.compile unavailable (%s), running eager", exc)
        return module
    if isinstance(module, torch.nn.Module):
        return _FallbackCompiledModule(module, compiled)  # type: ignore[return-value]
    return _FallbackCompiledCallable(module, compiled)  # type: ignore[return-value]


def compile_repeated_blocks(blocks: torch.nn.ModuleList) -> None:
    """Compile each repeated transformer block in place.

    Compiling the blocks rather than the whole model keeps the compile to a
    single graph that is reused by every layer, which is what makes the cold
    cost bearable, and the dynamic graph (see :func:`compile_module`) is
    reused across the sequence lengths the workflow uses (base resolution,
    upscale tiles).
    """
    if not _compiles_blocks(blocks):
        return
    for i, (block, forward) in enumerate(zip(blocks, _layout_copies(blocks, "forward"))):
        block.forward = types.MethodType(forward, block)
        blocks[i] = compile_module(block)


def compile_repeated_method(blocks: torch.nn.ModuleList, name: str, attribute: str) -> None:
    """Compile each block's method ``name`` (a second entry point beside
    ``forward``, such as a cached-prefix step) into ``block.<attribute>``,
    with the same per-call, per-layout graph caches as
    :func:`compile_repeated_blocks`."""
    if not _compiles_blocks(blocks):
        return
    for block, method in zip(blocks, _layout_copies(blocks, name)):
        setattr(block, attribute, compile_module(types.MethodType(method, block)))


def _compiles_blocks(blocks: torch.nn.ModuleList) -> bool:
    # A layer declaring ``compiles = False`` would split every block's graph.
    return not _compile_disabled() and torch.cuda.is_available() and all(
        getattr(module, "compiles", True) for block in blocks for module in block.modules()
    )


def _layout_copies(blocks: torch.nn.ModuleList, name: str) -> list[Any]:
    """Each block's method ``name``, as a function shared by the blocks of
    one layout and by no other call.

    Dynamo keeps one cache per code object and tries its newest graph
    first. Blocks sharing a method across models (another checkpoint,
    another LoRA stack) or layouts (LoRA-adapted or merged layers) would
    compile into one cache, and the graph a block ran would depend on what
    the process compiled before.
    """
    copies: dict[tuple, Any] = {}
    functions = []
    for block in blocks:
        layout = _layout(block)
        if layout not in copies:
            copies[layout] = _function_copy(getattr(type(block), name))
        functions.append(copies[layout])
    return functions


def _function_copy(function: Any) -> Any:
    """``function`` with a code object of its own (Dynamo's cache key) and
    everything else, defaults and keyword-only defaults included, the same."""
    copy = types.FunctionType(
        function.__code__.replace(), function.__globals__, function.__name__,
        function.__defaults__, function.__closure__,
    )
    copy.__kwdefaults__ = function.__kwdefaults__
    copy.__qualname__, copy.__doc__ = function.__qualname__, function.__doc__
    copy.__annotations__ = dict(function.__annotations__)
    return copy


def _layout(block: torch.nn.Module) -> tuple:
    """What tells a block's compiled graphs apart: its submodules' types,
    the shapes and dtypes of the tensors they hold (compiled with static
    shapes), whether each attribute is set, and their flags (bools and
    strings; numbers are not specialized)."""
    return tuple(
        (name, type(module).__qualname__, tuple(sorted(
            (key, _attribute_layout(value))
            for key, value in (*vars(module).items(), *module._parameters.items(), *module._buffers.items())
            if key not in {"_parameters", "_buffers", "_modules"}
        )))
        for name, module in block.named_modules()
    )


def _attribute_layout(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return ("tensor", tuple(value.shape), value.dtype)
    if value is None or isinstance(value, (bool, str)):
        return value
    return type(value).__qualname__


def channels_last(module: M) -> M:
    """Move a convolutional model to NHWC, which cuDNN prefers."""
    try:
        return module.to(memory_format=torch.channels_last)
    except (TypeError, RuntimeError):  # pragma: no cover - some wrappers reject kwargs
        return module


def detect_gpu_acceleration_profile(
    device: str | torch.device = "cuda",
    dtype: torch.dtype = torch.bfloat16,
) -> dict[str, Any]:
    """Detect the active hardware-supported acceleration features for ``device``."""
    target = torch.device(device)
    if target.type != "cuda" or not torch.cuda.is_available():
        return {
            "cuda": False,
            "device": str(target),
            "name": "cpu",
            "compute_capability": None,
            "arch": "cpu",
            "vram_gib": 0.0,
            "tf32": False,
            "native_fp8": False,
            "int8_convrot": False,
            "int8_attention": False,
            "marlin_fp8": False,
            "recommended_quantization": "none",
            "expandable_segments": False,
            "fx_graph_cache": False,
        }


    index = target.index if target.index is not None else torch.cuda.current_device()
    props = torch.cuda.get_device_properties(index)
    cap = tuple(int(v) for v in torch.cuda.get_device_capability(index))
    vram_gib = round(props.total_memory / (1024**3), 2)
    native_fp8 = device_supports_native_fp8(target, dtype)
    int8_convrot = device_supports_int8(target, dtype)
    int8_attn = device_supports_int8_attention(target, dtype)
    marlin_fp8 = device_supports_marlin(target, dtype)
    if native_fp8:
        recommended = "native_fp8"
    elif int8_convrot:
        recommended = "int8_convrot"
    elif marlin_fp8:
        recommended = "marlin_fp8"
    else:
        recommended = "bf16"
    alloc_conf = (
        os.environ.get("PYTORCH_ALLOC_CONF")
        or os.environ.get("PYTORCH_CUDA_ALLOC_CONF")
        or ""
    )
    return {
        "cuda": True,
        "device": f"cuda:{index}",
        "name": props.name,
        "compute_capability": [cap[0], cap[1]],
        "arch": f"sm_{cap[0]}{cap[1]}",
        "vram_gib": vram_gib,
        "tf32": cap >= (8, 0),
        "native_fp8": native_fp8,
        "int8_convrot": int8_convrot,
        "int8_attention": int8_attn,
        "marlin_fp8": marlin_fp8,
        "recommended_quantization": recommended,
        "expandable_segments": "expandable_segments:true" in alloc_conf.lower(),
        "fx_graph_cache": os.environ.get("TORCHINDUCTOR_FX_GRAPH_CACHE") == "1",
    }


def format_gpu_acceleration_summary(profile: dict[str, Any]) -> str:
    """Format a compact one-line summary for deployment and startup logs."""
    if not profile.get("cuda"):
        return "GPU acceleration unavailable (CPU mode)"
    features: list[str] = []
    if profile.get("tf32"):
        features.append("tf32")
    if profile.get("native_fp8"):
        features.append("native-fp8")
    if profile.get("int8_convrot"):
        features.append("int8-convrot")
    if profile.get("int8_attention"):
        features.append("int8-attn")
    if profile.get("marlin_fp8"):
        features.append("marlin-fp8")
    if profile.get("expandable_segments"):
        features.append("expandable-segments")
    if profile.get("fx_graph_cache"):
        features.append("fx-cache")
    feature_text = ",".join(features) if features else "bf16-only"
    return (
        f"{profile['name']} ({profile['arch']}, {profile['vram_gib']:.1f} GiB): "
        f"features=[{feature_text}] "
        f"recommended={profile['recommended_quantization']}"
    )


def _main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    profile = detect_gpu_acceleration_profile()
    if "--json" in args:
        print(json.dumps(profile, sort_keys=True))
    else:
        print(format_gpu_acceleration_summary(profile))
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    raise SystemExit(_main())
