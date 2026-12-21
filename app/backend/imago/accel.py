"""Backend tuning and ``torch.compile`` helpers.

The pipeline always takes the fastest path that is numerically safe and falls
back silently when a backend is missing or a graph refuses to compile, so none
of this is exposed as user-facing configuration.

``torch.compile`` results are cached by Inductor in ``/tmp/torchinductor_$USER``
(or ``$TORCHINDUCTOR_CACHE_DIR``), so the ~20 s first compile becomes ~3 s in
every later process on the same machine.
"""

from __future__ import annotations

import logging
import os
from typing import TypeVar

import torch

logger = logging.getLogger(__name__)

M = TypeVar("M", bound=torch.nn.Module)

__all__ = ["tune_backends", "compile_module", "compile_repeated_blocks", "channels_last"]

_TUNED = False


def tune_backends() -> None:
    """Enable the backend flags that cost nothing and change no results."""
    global _TUNED
    if _TUNED or not torch.cuda.is_available():
        return
    _TUNED = True
    # Picks the best convolution algorithm per input shape.  Every stage here
    # runs many convolutions at a handful of repeated shapes, so the one-off
    # search pays for itself immediately.
    torch.backends.cudnn.benchmark = True
    # Ampere+ (A100/H100) accelerates FP32 matmuls (e.g. projections/embeddings)
    # via TF32 tensor cores with zero effect on BF16/FP16 inference paths.
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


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
        compiled = self.__dict__.get("_compiled")
        if compiled is not None:
            try:
                return compiled(*args, **kwargs)
            except Exception as exc:
                if not _is_compile_error(exc):
                    raise
                logger.warning(
                    "torch.compile failed during execution (%s); falling back to eager",
                    exc,
                )
                object.__setattr__(self, "_compiled", None)
        return self._orig_mod(*args, **kwargs)


class _FallbackCompiledCallable:
    """Callable wrapper that falls back to eager execution if lazy torch.compile fails."""

    def __init__(self, orig_fn, compiled_fn):
        self._orig_fn = orig_fn
        self._compiled_fn = compiled_fn

    def __call__(self, *args, **kwargs):
        if self._compiled_fn is not None:
            try:
                return self._compiled_fn(*args, **kwargs)
            except Exception as exc:
                if not _is_compile_error(exc):
                    raise
                logger.warning(
                    "torch.compile failed during execution (%s); falling back to eager",
                    exc,
                )
                self._compiled_fn = None
        return self._orig_fn(*args, **kwargs)


def compile_module(module: M, **kwargs) -> M:
    """``torch.compile`` ``module``, falling back to eager on compile-time or lazy execution errors."""
    if _compile_disabled() or not torch.cuda.is_available():
        return module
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
    cost bearable, and ``dynamic=True`` keeps one graph across the several
    sequence lengths the workflow uses (base resolution, upscale tiles).
    """
    if _compile_disabled() or not torch.cuda.is_available():
        return
    for i, block in enumerate(blocks):
        blocks[i] = compile_module(block, dynamic=True)


def channels_last(module: M) -> M:
    """Move a convolutional model to NHWC, which cuDNN prefers."""
    try:
        return module.to(memory_format=torch.channels_last)
    except (TypeError, RuntimeError):  # pragma: no cover - some wrappers reject kwargs
        return module
