"""LoRA and LoKR loading for compute-dtype, FP8, and INT8 inference weights.

Krea 2 LoRAs use native keys
(``diffusion_model.<module>.lora_A/lora_B.weight``), official diffusers module
names (``transformer.<module>.lora_A/lora_B.weight``), or legacy
``lora_unet_<module_with_underscores>`` keys. All layouts are normalized to the
local DiT before application. Their on-disk floating dtype is retained when
the target device supports it. Without an ``alpha`` tensor, the update is::

    W += strength * (B @ A)

Compute-dtype weights merge the update in place. Packed FP8 and INT8 weights
retain BF16/FP16 low-rank side adapters so a small LoRA delta is not
requantized away.

Full-matrix LoKR adapters use ``kron(lokr_w1, lokr_w2)``. They are merged into
compute-dtype weights; packed bases retain the two Kronecker factors as a
compute-dtype side adapter.
"""

from __future__ import annotations

import logging

import torch
from safetensors.torch import load_file

logger = logging.getLogger(__name__)
_MATMUL_DTYPES = {
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.float64,
}
_DIFFUSERS_EXACT_TARGETS = {
    "transformer.img_in": "first",
    "transformer.final_layer.linear": "last.linear",
    "transformer.time_embed.linear_1": "tmlp.0",
    "transformer.time_embed.linear_2": "tmlp.2",
    "transformer.time_mod_proj": "tproj.1",
    "transformer.txt_in.linear_1": "txtmlp.1",
    "transformer.txt_in.linear_2": "txtmlp.3",
}
ADAPTER_SUFFIXES = (
    (".lora_A.weight", "A"), (".lora_B.weight", "B"),
    (".lora_down.weight", "A"), (".lora_up.weight", "B"),
    (".lokr_w1", "W1"), (".lokr_w2", "W2"),
    (".alpha", "alpha"),
)


def load_lora_file(path: str) -> dict[str, torch.Tensor]:
    return load_file(path, device="cpu")


def _normalize_target(base: str, key_prefix: str) -> str:
    if base.startswith(key_prefix):
        normalized = base[len(key_prefix):]
        return normalized.replace(
            "txtfusion.layerwise.blocks.",
            "txtfusion.layerwise_blocks.",
        ).replace(
            "txtfusion.refiner.blocks.",
            "txtfusion.refiner_blocks.",
        )
    exact = _DIFFUSERS_EXACT_TARGETS.get(base)
    if exact is not None:
        return exact
    if not base.startswith("transformer."):
        return base
    normalized = base.removeprefix("transformer.")
    normalized = normalized.replace("transformer_blocks.", "blocks.")
    normalized = normalized.replace("text_fusion.", "txtfusion.")
    normalized = normalized.replace(".attn.to_gate", ".attn.gate")
    normalized = normalized.replace(".attn.to_k", ".attn.wk")
    normalized = normalized.replace(".attn.to_out.0", ".attn.wo")
    normalized = normalized.replace(".attn.to_q", ".attn.wq")
    normalized = normalized.replace(".attn.to_v", ".attn.wv")
    return normalized.replace(".ff.", ".mlp.")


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
    lora: dict[str, torch.Tensor],
    strength: float,
    key_prefix: str = "diffusion_model.",
    *,
    lora_name: str | None = None,
    runtime_gate: torch.Tensor | None = None,
    adapter_id: str | None = None,
) -> int:
    """Apply a LoRA and return the number of patched weights.

    An enabled LoRA must patch at least one model weight.
    """
    if strength == 0:
        return 0

    params = dict(model.named_parameters())
    quantized_modules = {
        mod_name: mod
        for mod_name, mod in model.named_modules()
        if mod_name and hasattr(mod, "add_adapter") and hasattr(mod, "input_dtype")
    }
    legacy_targets: dict[str, str] = {}
    for name in params:
        if name.endswith(".weight"):
            base = name.removesuffix(".weight")
            legacy_targets[f"lora_unet_{base.replace('.', '_')}"] = base
    for base in quantized_modules:
        legacy_targets[f"lora_unet_{base.replace('.', '_')}"] = base
    patched = 0
    unmatched: list[str] = []

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, value in lora.items():
        for suffix, slot in ADAPTER_SUFFIXES:
            if key.endswith(suffix):
                source = key[: -len(suffix)]
                base = legacy_targets.get(
                    source,
                    _normalize_target(source, key_prefix),
                )
                pairs.setdefault(base, {})[slot] = value
                break

    for base, tensors in pairs.items():
        name = base + ".weight"
        is_lora = "A" in tensors and "B" in tensors
        is_lokr = "W1" in tensors and "W2" in tensors
        if not is_lora and not is_lokr:
            continue
        quant_module = quantized_modules.get(base)
        if name not in params and quant_module is None:
            unmatched.append(name)
            continue
        alpha = 1.0
        if is_lora and "alpha" in tensors:
            alpha = (
                float(tensors["alpha"].item())
                / tensors["A"].shape[0]
            )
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
                w1, w2 = tensors["W1"], tensors["W2"]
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
                    KroneckerAdapter(w1, w2, strength * alpha, dtype, device)
                )
            else:
                down, up = tensors["A"], tensors["B"]
                actual = (up.shape[0], down.shape[1])
                if actual != expected or down.shape[0] != up.shape[1]:
                    raise ValueError(
                        f"LoRA target {base!r} produced shape {actual} for weight {expected}"
                    )
                quant_module.add_adapter(
                    LowRankAdapter(
                        down,
                        up,
                        strength * alpha,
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
            actual = (tensors["B"].shape[0], tensors["A"].shape[1])
            if actual != expected or tensors["A"].shape[0] != tensors["B"].shape[1]:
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
                tensors["A"],
                tensors["B"],
                strength * alpha,
                dtype,
                adapter_id=adapter_id,
                gate=runtime_gate,
            )
        elif weight.dtype in FLOAT8_DTYPES:
            plan = getattr(model, "_fp8_load_plan", None)
            module = model.get_submodule(base)
            if plan is None or plan.backend not in {"native", "marlin"}:
                raise RuntimeError(
                    "LoRA on an FP8 base requires the native or Marlin backend"
                )
            if not isinstance(module, torch.nn.Linear):
                raise RuntimeError(
                    f"FP8 adapter target {base!r} is not a linear layer"
                )
            attach = add_kronecker_adapter if is_lokr else add_low_rank_adapter
            attach(
                module,
                tensors["W1" if is_lokr else "A"],
                tensors["W2" if is_lokr else "B"],
                strength * alpha,
                plan.dtype,
            )
        elif weight.dtype == torch.int8:
            plan = getattr(model, "_int8_load_plan", None)
            module = model.get_submodule(base)
            if plan is None or plan.backend != "kernel":
                raise RuntimeError(
                    "LoRA on an INT8 base requires the ConvRot kernel backend"
                )
            if not isinstance(module, torch.nn.Linear):
                raise RuntimeError(
                    f"INT8 adapter target {base!r} is not a linear layer"
                )
            attach = add_kronecker_adapter if is_lokr else add_low_rank_adapter
            attach(
                module,
                tensors["W1" if is_lokr else "A"],
                tensors["W2" if is_lokr else "B"],
                strength * alpha,
                plan.dtype,
            )
        else:
            if is_lokr:
                merge_dtype = _merge_dtype(
                    tensors["W1"],
                    tensors["W2"],
                    weight.device,
                )
                mat_w1 = tensors["W1"].to(
                    device=weight.device,
                    dtype=merge_dtype,
                )
                mat_w2 = tensors["W2"].to(
                    device=weight.device,
                    dtype=merge_dtype,
                )
                delta = torch.kron(mat_w1, mat_w2)
            else:
                merge_dtype = _merge_dtype(
                    tensors["A"],
                    tensors["B"],
                    weight.device,
                )
                mat_a = tensors["A"].to(
                    device=weight.device,
                    dtype=merge_dtype,
                )
                mat_b = tensors["B"].to(
                    device=weight.device,
                    dtype=merge_dtype,
                )
                delta = torch.mm(
                    mat_b.flatten(1),
                    mat_a.flatten(1),
                )
            if delta.numel() != weight.numel():
                raise ValueError(
                    f"Adapter target {base!r} produced shape "
                    f"{tuple(delta.shape)} for weight {tuple(weight.shape)}"
                )
            delta = delta.reshape(weight.shape)
            with torch.no_grad():
                weight.add_((strength * alpha * delta).to(weight.dtype))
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
