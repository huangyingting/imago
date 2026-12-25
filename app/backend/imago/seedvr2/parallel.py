# // Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# //
# // Licensed under the Apache License, Version 2.0 (the "License");
# // you may not use this file except in compliance with the License.
# // You may obtain a copy of the License at
# //
# //     http://www.apache.org/licenses/LICENSE-2.0
"""Single-device helpers for SeedVR2 model loading and execution."""

from itertools import chain

import torch
from torch import nn

__all__ = [
    "ensure_model_device",
    "get_device",
    "meta_non_persistent_buffer_init_fn",
]


def get_device(device: str | torch.device | None = None) -> torch.device:
    if device is not None:
        return torch.device(device)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def ensure_model_device(module: nn.Module, device: str | torch.device) -> nn.Module:
    target = torch.device(device)
    if target.type == "cuda" and target.index is None:
        target = torch.device("cuda", torch.cuda.current_device())
    tensors = chain(module.parameters(), module.buffers())
    first = next(tensors, None)
    if first is not None and first.device == target and all(
        tensor.device == target for tensor in tensors
    ):
        return module
    return module.to(target)


def meta_non_persistent_buffer_init_fn(module: nn.Module) -> nn.Module:
    """Materialise non-persistent buffers left on the meta device.

    ``RotaryEmbedding`` keeps ``dummy`` (device probe) and, since
    rotary-embedding-torch 0.6, ``cached_freqs`` / ``cached_scales`` out of the
    state dict.  All of them are zero-initialised upstream, so materialising
    them as zeros reproduces a freshly constructed module.
    """
    from rotary_embedding_torch import RotaryEmbedding

    with torch.no_grad():
        for submodule in module.modules():
            if not isinstance(submodule, RotaryEmbedding):
                continue
            for buffer_name, buffer in submodule.named_buffers(recurse=False):
                if buffer.is_meta:
                    setattr(submodule, buffer_name, torch.zeros_like(buffer, device="cpu"))
    assert not any(b.is_meta for _, b in module.named_buffers())
    return module
