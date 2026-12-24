# // Copyright (c) 2025 Bytedance Ltd. and/or its affiliates
# //
# // Licensed under the Apache License, Version 2.0 (the "License");
# // you may not use this file except in compliance with the License.
# // You may obtain a copy of the License at
# //
# //     http://www.apache.org/licenses/LICENSE-2.0
# //
# // Unless required by applicable law or agreed to in writing, software
# // distributed under the License is distributed on an "AS IS" BASIS,
# // WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# // See the License for the specific language governing permissions and
# // limitations under the License.
"""Attention layers.

Upstream calls ``flash_attn_varlen_func``; this implementation uses PyTorch's
``scaled_dot_product_attention`` instead so no compiled extension is required.
Sequences that share a length are batched together (identical lengths are the
norm here, since SeedVR attends over fixed-size windows), which keeps a single
fused kernel launch per group instead of one call per window.
"""

from dataclasses import dataclass
from math import prod

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from imago.seedvr2.cache import Cache

SDPA_VARLEN_MAX_GROUP_BYTES = 256 * 1024**2
SDPA_VARLEN_MAX_GROUP_SEQUENCES = 64
_FLASH_ATTN_VARLEN_CHECKED = False
_FLASH_ATTN_VARLEN_FUNC = None


def _get_flash_attn_varlen():
    global _FLASH_ATTN_VARLEN_CHECKED, _FLASH_ATTN_VARLEN_FUNC
    if not _FLASH_ATTN_VARLEN_CHECKED:
        _FLASH_ATTN_VARLEN_CHECKED = True
        try:
            from flash_attn import flash_attn_varlen_func

            _FLASH_ATTN_VARLEN_FUNC = flash_attn_varlen_func
        except ImportError:
            _FLASH_ATTN_VARLEN_FUNC = None
    return _FLASH_ATTN_VARLEN_FUNC


def _sdpa(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    softmax_scale=None,
    causal=False,
    *,
    use_int8_attention: bool = False,
) -> Tensor:
    """(b, s, h, d) -> (b, s, h, d)."""
    if (
        use_int8_attention
        and not causal
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and q.shape[-1] in (64, 128)
    ):
        from imago.int8 import int8_attention

        out = int8_attention(
            q.transpose(1, 2).contiguous(),
            k.transpose(1, 2).contiguous(),
            v.transpose(1, 2).contiguous(),
            scale=softmax_scale,
        )
        return out.transpose(1, 2)
    out = F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2),
        is_causal=causal, scale=softmax_scale,
    )
    return out.transpose(1, 2)


@dataclass(frozen=True)
class _AttentionChunk:
    sequences: int
    length_q: int
    length_k: int
    indices_q: Tensor
    indices_k: Tensor


@dataclass(frozen=True)
class _AttentionPlan:
    sequences: int
    equal_length: int | None
    chunks: tuple[_AttentionChunk, ...]


def _build_attention_plan(q, k, v, cu_seqlens_q, cu_seqlens_k) -> _AttentionPlan:
    offsets_q = cu_seqlens_q.detach().cpu().tolist()
    offsets_k = (
        offsets_q if cu_seqlens_k is cu_seqlens_q
        else cu_seqlens_k.detach().cpu().tolist()
    )
    if (
        len(offsets_q) != len(offsets_k) or len(offsets_q) < 2
        or offsets_q[0] != 0 or offsets_k[0] != 0
        or offsets_q[-1] != q.shape[0] or offsets_k[-1] != k.shape[0]
        or k.shape[0] != v.shape[0]
    ):
        raise ValueError("attention prefix sums must cover matching query/key sequences")
    lengths_q = tuple(b - a for a, b in zip(offsets_q, offsets_q[1:]))
    lengths_k = tuple(b - a for a, b in zip(offsets_k, offsets_k[1:]))
    if min(*lengths_q, *lengths_k) < 0:
        raise ValueError("attention prefix sums must be nondecreasing")
    sequences = len(lengths_q)
    if len(set(lengths_q)) == len(set(lengths_k)) == 1 and lengths_q[0] == lengths_k[0]:
        return _AttentionPlan(sequences, lengths_q[0], ())

    groups: dict[tuple[int, int], list[int]] = {}
    for i, lengths in enumerate(zip(lengths_q, lengths_k)):
        groups.setdefault(lengths, []).append(i)

    chunks = []
    for (length_q, length_k), indices in groups.items():
        per_sequence_bytes = (
            2 * length_q * prod(q.shape[1:]) * q.element_size()
            + length_k * prod(k.shape[1:]) * k.element_size()
            + length_k * prod(v.shape[1:]) * v.element_size()
        )
        chunk_size = max(1, SDPA_VARLEN_MAX_GROUP_BYTES // max(1, per_sequence_bytes))
        chunk_size = min(chunk_size, SDPA_VARLEN_MAX_GROUP_SEQUENCES)
        for start in range(0, len(indices), chunk_size):
            chunk = indices[start:start + chunk_size]
            indices_q = torch.tensor(
                [offsets_q[i] for i in chunk], device=q.device, dtype=torch.long
            )[:, None] + torch.arange(length_q, device=q.device)
            if offsets_q == offsets_k and q.device == k.device:
                indices_k = indices_q
            else:
                indices_k = torch.tensor(
                    [offsets_k[i] for i in chunk], device=k.device, dtype=torch.long
                )[:, None] + torch.arange(length_k, device=k.device)
            chunks.append(_AttentionChunk(
                len(chunk), length_q, length_k, indices_q.flatten(), indices_k.flatten()
            ))
    return _AttentionPlan(sequences, None, tuple(chunks))


def _attention_plan(q, k, v, cu_seqlens_q, cu_seqlens_k, cache) -> _AttentionPlan:
    if cache is None or cu_seqlens_q.is_inference() or cu_seqlens_k.is_inference():
        return _build_attention_plan(q, k, v, cu_seqlens_q, cu_seqlens_k)
    signature = (
        id(cu_seqlens_q), cu_seqlens_q._version,
        id(cu_seqlens_k), cu_seqlens_k._version,
        *((tuple(x.shape), x.dtype, x.device) for x in (q, k, v)),
        SDPA_VARLEN_MAX_GROUP_BYTES, SDPA_VARLEN_MAX_GROUP_SEQUENCES,
    )
    entry = cache("sdpa_plan", dict)
    if entry.get("signature") != signature:
        plan = _build_attention_plan(q, k, v, cu_seqlens_q, cu_seqlens_k)
        entry.update(
            signature=signature,
            plan=plan,
            # Keep identities alive until replacement, preventing Python id reuse.
            prefix_sums=(cu_seqlens_q, cu_seqlens_k),
        )
    return entry["plan"]


def sdpa_varlen_func(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_q=None,
                     max_seqlen_k=None, dropout_p=0.0, softmax_scale=None,
                     causal=False, cache: Cache | None = None,
                     use_int8_attention: bool = False, **kwargs) -> Tensor:
    """Drop-in replacement for ``flash_attn_varlen_func``.

    ``q``/``k``/``v`` are ``(total_tokens, heads, head_dim)`` and ``cu_seqlens_*``
    are the exclusive prefix sums of the per-sequence lengths.
    """
    if (
        not use_int8_attention
        and q.is_cuda
        and q.dtype in (torch.bfloat16, torch.float16)
        and max_seqlen_q is not None
        and max_seqlen_k is not None
        and dropout_p == 0.0
    ):
        flash_varlen = _get_flash_attn_varlen()
        if flash_varlen is not None:
            return flash_varlen(
                q, k, v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_q,
                max_seqlen_k=max_seqlen_k,
                dropout_p=0.0,
                softmax_scale=softmax_scale,
                causal=causal,
            )

    if cu_seqlens_q.numel() == cu_seqlens_k.numel() == 2:
        return _sdpa(
            q[None], k[None], v[None], softmax_scale, causal,
            use_int8_attention=use_int8_attention,
        )[0]

    plan = _attention_plan(q, k, v, cu_seqlens_q, cu_seqlens_k, cache)
    # Fast path: every sequence has the same length -> a plain reshape (no copy).
    if plan.equal_length is not None:
        n, length = plan.sequences, plan.equal_length
        h, d = q.shape[1], q.shape[2]
        out = _sdpa(
            q.view(n, length, h, d), k.view(n, length, h, d),
            v.view(n, length, h, d), softmax_scale, causal,
            use_int8_attention=use_int8_attention,
        )
        return out.reshape(-1, h, d)

    output = torch.empty_like(q)
    for chunk in plan.chunks:
        qb = q.index_select(0, chunk.indices_q).view(
            chunk.sequences, chunk.length_q, *q.shape[1:]
        )
        kb = k.index_select(0, chunk.indices_k).view(
            chunk.sequences, chunk.length_k, *k.shape[1:]
        )
        vb = v.index_select(0, chunk.indices_k).view(
            chunk.sequences, chunk.length_k, *v.shape[1:]
        )
        ob = _sdpa(
            qb, kb, vb, softmax_scale, causal,
            use_int8_attention=use_int8_attention,
        )
        output.index_copy_(0, chunk.indices_q, ob.reshape(-1, *q.shape[1:]))
    return output


class TorchAttention(nn.Module):
    def tflops(self, args, kwargs, output) -> float:
        assert len(args) == 0 or len(args) > 2, "query, key should both provided by args / kwargs"
        q = kwargs.get("query") or args[0]
        k = kwargs.get("key") or args[1]
        b, h, sq, d = q.shape
        b, h, sk, d = k.shape
        return b * h * (4 * d * (sq / 1e6) * (sk / 1e6))

    def forward(self, *args, **kwargs):
        return F.scaled_dot_product_attention(*args, **kwargs)


class FlashAttentionVarlen(nn.Module):
    """Variable-length attention (SDPA backed, flash-attn compatible signature)."""

    def __init__(self) -> None:
        super().__init__()
        self._use_int8_attention: bool = False

    def tflops(self, args, kwargs, output) -> float:
        cu_seqlens_q = kwargs["cu_seqlens_q"]
        cu_seqlens_k = kwargs["cu_seqlens_k"]
        _, h, d = output.shape
        seqlens_q = (cu_seqlens_q[1:] - cu_seqlens_q[:-1]) / 1e6
        seqlens_k = (cu_seqlens_k[1:] - cu_seqlens_k[:-1]) / 1e6
        return h * (4 * d * (seqlens_q * seqlens_k).sum())

    def forward(self, *args, **kwargs):
        kwargs.pop("deterministic", None)
        if self._use_int8_attention:
            kwargs.setdefault("use_int8_attention", True)
        return sdpa_varlen_func(*args, **kwargs)
