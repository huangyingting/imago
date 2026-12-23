"""LoRA and LoKR adapters: one parser for every model, plus weight merging.

A model family supplies only a *key mapper* (the module an adapter tensor's
stem names in its model, or ``None`` when the stem is not one of its tensors)
and how the adapter attaches. Every adapter file is parsed here:

* LoRA: ``<stem>.lora_A.weight`` / ``<stem>.lora_B.weight`` (PEFT and
  diffusers) or ``<stem>.lora_down.weight`` / ``<stem>.lora_up.weight``
  (Kohya), each a matrix, with an optional scalar ``<stem>.alpha``.
* Full-matrix LoKR: ``<stem>.lokr_w1`` / ``<stem>.lokr_w2``, whose update is
  ``kron(w1, w2)``.

A LoRA's update is ``W += scale * (B @ A)``; :func:`lora_scale` gives the
scale. A full-matrix LoKR has no rank, so it ignores ``alpha`` (LyCORIS writes
one anyway) and its scale is the strength.

:func:`apply_lora` merges adapters into a model's compute-dtype weights.
Packed FP8 and INT8 weights instead retain compute-dtype side adapters, so a
small update is not requantized away.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TypeVar

import torch
from safetensors import safe_open
from torch import Tensor

logger = logging.getLogger(__name__)
_MATMUL_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}
#: Adapter tensor suffixes and the slot each fills: ``A`` is a LoRA's down
#: projection, ``B`` its up projection, ``W1``/``W2`` a LoKR's factors.
ADAPTER_SUFFIXES = (
    (".lora_A.weight", "A"), (".lora_B.weight", "B"),
    (".lora_down.weight", "A"), (".lora_up.weight", "B"),
    (".lokr_w1", "W1"), (".lokr_w2", "W2"),
    (".alpha", "alpha"),
)
#: Maps an adapter tensor stem (its key without the suffix) to the module it
#: targets, or ``None`` when the stem is not one of the model's tensors.
KeyMapper = Callable[[str], "str | None"]
Shape = tuple[int, ...]
_Value = TypeVar("_Value")


@dataclass(frozen=True)
class LoraFile:
    """An adapter's tensors and its file's ``ss_network_alpha``, if any."""

    tensors: Mapping[str, Tensor]
    network_alpha: float | None = None


@dataclass(frozen=True)
class AdapterPair:
    """One target's adapter: a LoRA (``a`` down, ``b`` up) or a full-matrix
    LoKR (``a`` = w1, ``b`` = w2), with its ``.alpha`` tensor's value."""

    kind: str
    a: Tensor
    b: Tensor
    alpha: float | None = None

    @property
    def rank(self) -> int | None:
        return self.a.shape[0] if self.kind == "lora" else None


def network_alpha(metadata: Mapping[str, str] | None) -> float | None:
    """The ``ss_network_alpha`` a Kohya-style trainer records in the file
    header, when it is a positive finite number."""
    raw = (metadata or {}).get("ss_network_alpha")
    try:
        value = float(raw) if raw is not None else math.nan
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) and value > 0 else None


def load_lora_file(path: str | Path) -> LoraFile:
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        tensors = {key: handle.get_tensor(key) for key in handle.keys()}
        metadata = handle.metadata()
    return LoraFile(tensors, network_alpha(metadata))


def lora_scale(
    pair: AdapterPair,
    strength: float,
    metadata_alpha: float | None = None,
) -> float:
    """The factor on a pair's update.

    A LoRA follows Kohya: its own ``.alpha`` tensor, else the file's
    ``ss_network_alpha`` (``metadata_alpha``), divided by the rank; with
    neither, alpha is the rank and the scale is ``strength``. A full-matrix
    LoKR has no rank, so its scale is ``strength``.
    """
    if pair.kind != "lora":
        return strength
    alpha = pair.alpha if pair.alpha is not None else metadata_alpha
    return strength if alpha is None else strength * alpha / pair.rank


def with_kohya_names(targets: Iterable[str], normalize_key: KeyMapper) -> KeyMapper:
    """``normalize_key`` that also accepts Kohya's ``lora_unet_<module>``
    stems, whose module path has its dots replaced by underscores."""
    kohya = {f"lora_unet_{target.replace('.', '_')}": target for target in targets}
    return lambda stem: kohya.get(stem) or normalize_key(stem)


def _grouped(
    entries: Mapping[str, _Value],
    normalize_key: KeyMapper,
    label: str,
) -> dict[str, dict[str, _Value]]:
    """Entries by target and slot. Rejects unknown and duplicate tensors,
    empty adapters, and targets without exactly one LoRA or LoKR pair."""
    grouped: dict[str, dict[str, _Value]] = {}
    for key, value in entries.items():
        match = next(
            ((key[: -len(suffix)], slot) for suffix, slot in ADAPTER_SUFFIXES if key.endswith(suffix)),
            None,
        )
        target = normalize_key(match[0]) if match is not None else None
        if target is None:
            raise ValueError(f"unsupported {label} tensor: {key}")
        slots = grouped.setdefault(target, {})
        if match[1] in slots:
            raise ValueError(f"duplicate {label} tensor: {key}")
        slots[match[1]] = value
    if not grouped:
        raise ValueError(f"no {label} tensor pairs")
    for target, slots in grouped.items():
        if set(slots) - {"alpha"} not in ({"A", "B"}, {"W1", "W2"}):
            raise ValueError(f"incomplete {label} tensor pair: {target}")
    return grouped


def _valid_rank(a: Shape, b: Shape) -> bool:
    return len(a) == 2 and len(b) == 2 and a[0] > 0 and b[1] == a[0]


def lora_pairs(
    state: Mapping[str, Tensor],
    normalize_key: KeyMapper,
    *,
    label: str = "LoRA",
) -> dict[str, AdapterPair]:
    """Every target's adapter pair in ``state``, keyed by the module name
    ``normalize_key`` gives it. ``label`` names the adapter in errors."""
    pairs: dict[str, AdapterPair] = {}
    for target, slots in _grouped(state, normalize_key, label).items():
        alpha = slots.get("alpha")
        if alpha is not None:
            if alpha.numel() != 1 or not math.isfinite(value := float(alpha.item())):
                raise ValueError(f"{label} alpha must be a finite scalar: {target}")
            alpha = value
        if "A" in slots:
            a, b = slots["A"], slots["B"]
            if not _valid_rank(tuple(a.shape), tuple(b.shape)):
                raise ValueError(f"invalid {label} rank: {target}")
            pairs[target] = AdapterPair("lora", a, b, alpha)
        else:
            pairs[target] = AdapterPair("lokr", slots["W1"], slots["W2"], alpha)
    return pairs


def validate_lora_file(
    path: str | Path,
    normalize_key: KeyMapper,
    targets: Mapping[str, Shape],
    *,
    label: str,
    lokr: bool = True,
) -> None:
    """Check an adapter file's header against ``targets`` (each module's
    weight shape) without loading it; ``lokr`` allows LoKR pairs."""
    from .asset_checks import weight_shapes

    for target, slots in _grouped(weight_shapes(path), normalize_key, f"{label} LoRA").items():
        expected = targets.get(target)
        if expected is None:
            raise ValueError(f"LoRA target is not compatible with {label}: {target}")
        if "alpha" in slots and math.prod(slots["alpha"]) != 1:
            raise ValueError(f"{label} LoRA alpha must be scalar: {target}")
        if "A" in slots:
            a, b = slots["A"], slots["B"]
            if not _valid_rank(a, b):
                raise ValueError(f"invalid {label} LoRA rank: {target}")
            actual = (b[0], a[1])
        else:
            w1, w2 = slots["W1"], slots["W2"]
            if not lokr:
                raise ValueError(f"{label} does not support LoKR: {target}")
            if len(w1) != 2 or len(w2) != 2:
                raise ValueError(f"unsupported {label} LoKR dimensions: {target}")
            actual = (w1[0] * w2[0], w1[1] * w2[1])
        if actual != tuple(expected):
            raise ValueError(
                f"LoRA target {target} has shape {actual}, "
                f"but {label} requires {tuple(expected)}"
            )


def meta_weight_shapes(build: Callable[[], torch.nn.Module]) -> dict[str, Shape]:
    """Each weight's shape, by module name, of the model ``build`` constructs
    on the meta device: the targets an adapter may patch, without memory."""
    with torch.device("meta"):
        model = build()
    return {
        name.removesuffix(".weight"): tuple(parameter.shape)
        for name, parameter in model.named_parameters()
        if name.endswith(".weight")
    }


def _merge_dtype(
    left: torch.Tensor,
    right: torch.Tensor,
    device: torch.device,
) -> torch.dtype:
    dtype = torch.promote_types(left.dtype, right.dtype)
    if dtype not in _MATMUL_DTYPES:
        return torch.float32
    if (
        device.type == "cuda"
        and dtype == torch.bfloat16
        and not torch.cuda.is_bf16_supported()
    ):
        return torch.float32
    if device.type == "cpu" and dtype == torch.float16:
        return torch.float32
    return dtype


def apply_lora(
    model: torch.nn.Module,
    adapter: LoraFile,
    strength: float,
    normalize_key: KeyMapper,
    *,
    lora_name: str | None = None,
    runtime_gate: torch.Tensor | None = None,
    adapter_id: str | None = None,
) -> int:
    """Apply an adapter and return the number of patched weights.

    ``normalize_key`` is the model family's key mapper; Kohya
    ``lora_unet_<module>`` stems resolve against the model's own modules.
    An enabled adapter must patch at least one model weight.
    """
    if strength == 0:
        return 0

    params = dict(model.named_parameters())
    quantized_modules = {
        mod_name: mod
        for mod_name, mod in model.named_modules()
        if mod_name and hasattr(mod, "add_adapter") and hasattr(mod, "input_dtype")
    }
    modules = [name.removesuffix(".weight") for name in params if name.endswith(".weight")]
    pairs = lora_pairs(
        adapter.tensors,
        with_kohya_names([*modules, *quantized_modules], normalize_key),
        label=f"LoRA {lora_name!r}" if lora_name is not None else "LoRA",
    )
    patched = 0
    unmatched: list[str] = []

    for base, pair in pairs.items():
        name = base + ".weight"
        is_lokr = pair.kind == "lokr"
        quant_module = quantized_modules.get(base)
        if name not in params and quant_module is None:
            unmatched.append(name)
            continue
        scale = lora_scale(pair, strength, adapter.network_alpha)
        from .quantization import (
            FLOAT8_DTYPES,
            KroneckerAdapter,
            LowRankAdapter,
            add_kronecker_adapter,
            add_low_rank_adapter,
        )

        if runtime_gate is not None and is_lokr:
            raise RuntimeError("runtime-gated LoKR adapters are not supported")
        if quant_module is not None:
            expected = (quant_module.out_features, quant_module.in_features)
            ref = next(iter(quant_module.buffers()), None)
            if ref is None:
                ref = next(iter(quant_module.parameters()))
            device = ref.device
            dtype = quant_module.input_dtype
            if is_lokr:
                w1, w2 = pair.a, pair.b
                actual = (
                    (w1.shape[0] * w2.shape[0], w1.shape[1] * w2.shape[1])
                    if w1.ndim == w2.ndim == 2
                    else None
                )
                if actual != expected:
                    raise ValueError(
                        f"LoKR produced shape {actual} for weight {expected}"
                    )
                quant_module.add_adapter(
                    KroneckerAdapter(w1, w2, scale, dtype, device)
                )
            else:
                actual = (pair.b.shape[0], pair.a.shape[1])
                if actual != expected:
                    raise ValueError(
                        f"LoRA target {base!r} produced shape {actual} for weight {expected}"
                    )
                quant_module.add_adapter(
                    LowRankAdapter(
                        pair.a,
                        pair.b,
                        scale,
                        dtype,
                        device,
                        adapter_id=adapter_id,
                        gate=runtime_gate,
                    )
                )
            patched += 1
            continue
        weight = params[name]
        if runtime_gate is not None:
            module = model.get_submodule(base)
            if not isinstance(module, torch.nn.Linear):
                raise RuntimeError(
                    f"Runtime LoRA target {base!r} is not a linear layer"
                )
            expected = (weight.shape[0], weight.shape[1])
            actual = (pair.b.shape[0], pair.a.shape[1])
            if actual != expected:
                raise ValueError(
                    f"Runtime adapter target {base!r} produced shape "
                    f"{actual} for weight {tuple(weight.shape)}"
                )
            dtype = (
                weight.dtype
                if weight.dtype in _MATMUL_DTYPES
                else getattr(
                    getattr(model, "_fp8_load_plan", None)
                    or getattr(model, "_int8_load_plan", None),
                    "dtype",
                    torch.bfloat16,
                )
            )
            add_low_rank_adapter(
                module,
                pair.a,
                pair.b,
                scale,
                dtype,
                adapter_id=adapter_id,
                gate=runtime_gate,
            )
        elif weight.dtype in FLOAT8_DTYPES or weight.dtype == torch.int8:
            float8 = weight.dtype in FLOAT8_DTYPES
            plan = getattr(model, "_fp8_load_plan" if float8 else "_int8_load_plan", None)
            module = model.get_submodule(base)
            if float8 and (plan is None or plan.backend not in {"native", "marlin"}):
                raise RuntimeError(
                    "LoRA on an FP8 base requires the native or Marlin backend"
                )
            if not float8 and (plan is None or plan.backend != "kernel"):
                raise RuntimeError(
                    "LoRA on an INT8 base requires the ConvRot kernel backend"
                )
            if not isinstance(module, torch.nn.Linear):
                raise RuntimeError(
                    f"{'FP8' if float8 else 'INT8'} adapter target {base!r} is not a linear layer"
                )
            attach = add_kronecker_adapter if is_lokr else add_low_rank_adapter
            attach(module, pair.a, pair.b, scale, plan.dtype)
        else:
            merge_dtype = _merge_dtype(pair.a, pair.b, weight.device)
            left = pair.a.to(device=weight.device, dtype=merge_dtype)
            right = pair.b.to(device=weight.device, dtype=merge_dtype)
            delta = torch.kron(left, right) if is_lokr else torch.mm(right, left)
            if delta.numel() != weight.numel():
                raise ValueError(
                    f"Adapter target {base!r} produced shape "
                    f"{tuple(delta.shape)} for weight {tuple(weight.shape)}"
                )
            delta = delta.reshape(weight.shape)
            with torch.no_grad():
                weight.add_((scale * delta).to(weight.dtype))
        patched += 1

    if unmatched:
        logger.warning("LoRA: %d keys did not match the model (e.g. %s)", len(unmatched), unmatched[:3])
    if patched == 0:
        name = f" {lora_name!r}" if lora_name is not None else ""
        raise ValueError(
            f"Enabled LoRA{name} patched zero model weights; "
            "verify that it is compatible with the configured DiT"
        )
    action = "attached" if runtime_gate is not None else "merged"
    logger.info("LoRA: %s %d weights at strength %.3f", action, patched, strength)
    return patched
