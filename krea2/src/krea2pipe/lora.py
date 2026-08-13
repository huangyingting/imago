"""LoRA loading for compute-dtype, FP8, and INT8 inference weights.

Krea 2 LoRAs use diffusers-style keys
(``diffusion_model.<module>.lora_A/lora_B.weight``). Without an ``alpha``
tensor, the update is::

    W += strength * (B @ A)

Compute-dtype weights merge the update in place. Packed FP8 and INT8 weights
retain BF16/FP16 low-rank side adapters so a small LoRA delta is not
requantized away.
"""

from __future__ import annotations

import logging

import torch
from safetensors.torch import load_file

logger = logging.getLogger(__name__)


def load_lora_file(path: str) -> dict[str, torch.Tensor]:
    return load_file(path, device="cpu")


def apply_lora(
    model: torch.nn.Module,
    lora: dict[str, torch.Tensor],
    strength: float,
    key_prefix: str = "diffusion_model.",
    *,
    lora_name: str | None = None,
) -> int:
    """Apply a LoRA and return the number of patched weights.

    An enabled LoRA must patch at least one model weight.
    """
    if strength == 0:
        return 0

    params = dict(model.named_parameters())
    patched = 0
    unmatched: list[str] = []

    pairs: dict[str, dict[str, torch.Tensor]] = {}
    for key, value in lora.items():
        for suffix, slot in ((".lora_A.weight", "A"), (".lora_B.weight", "B"),
                             (".lora_down.weight", "A"), (".lora_up.weight", "B"),
                             (".alpha", "alpha")):
            if key.endswith(suffix):
                base = key[: -len(suffix)]
                if base.startswith(key_prefix):
                    base = base[len(key_prefix):]
                pairs.setdefault(base, {})[slot] = value
                break

    for base, tensors in pairs.items():
        name = base + ".weight"
        if "A" not in tensors or "B" not in tensors:
            continue
        if name not in params:
            unmatched.append(name)
            continue
        weight = params[name]
        alpha = 1.0
        if "alpha" in tensors:
            alpha = float(tensors["alpha"].item()) / tensors["A"].shape[0]
        from .marlin import FLOAT8_DTYPES
        from .quantization import add_low_rank_adapter

        if weight.dtype in FLOAT8_DTYPES:
            plan = getattr(model, "_fp8_load_plan", None)
            module = model.get_submodule(base)
            if plan is None or plan.backend != "marlin":
                raise RuntimeError(
                    "LoRA on an FP8 base requires the Marlin backend"
                )
            if not isinstance(module, torch.nn.Linear):
                raise RuntimeError(
                    f"FP8 LoRA target {base!r} is not a linear layer"
                )
            add_low_rank_adapter(
                module,
                tensors["A"],
                tensors["B"],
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
                    f"INT8 LoRA target {base!r} is not a linear layer"
                )
            add_low_rank_adapter(
                module,
                tensors["A"],
                tensors["B"],
                strength * alpha,
                plan.dtype,
            )
        else:
            mat_a = tensors["A"].to(
                device=weight.device,
                dtype=torch.float32,
            )
            mat_b = tensors["B"].to(
                device=weight.device,
                dtype=torch.float32,
            )
            delta = torch.mm(
                mat_b.flatten(1),
                mat_a.flatten(1),
            ).reshape(weight.shape)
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
    logger.info("LoRA: merged %d weights at strength %.3f", patched, strength)
    return patched
