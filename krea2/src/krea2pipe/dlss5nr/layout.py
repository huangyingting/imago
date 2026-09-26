from __future__ import annotations

from dataclasses import dataclass

from .geometry import align_up


@dataclass
class Layout:
    hidden: int = 128
    heads: int = 1
    expert: bool = False
    experts: int = 0
    expand: int = 0
    contract: int = 0
    ffn_scale: int = 0
    qkv: int = 0
    relative: int = 0
    head_scale: int = 0
    projection: int = 0
    attn_scale: int = 0
    end: int = 0
    input_adapter: int = 0
    upsample: int = 0
    transition_scale: int = 0
    input_scale: int = 0
    adapter_scale: int = 0
    head: int = 0


def fused_layout(c: int, base: int = 0) -> Layout:
    if c not in (32, 64, 128, 256):
        raise ValueError(c)
    expert, experts = c >= 64, c // 32 if c >= 64 else 0
    expand = experts * c * 128 if expert else c * 128
    weights = expand + (experts * 128 * 32 + c * c if expert else 128 * c)
    l = Layout(128, c // 32, expert, experts, base, base + expand)
    l.ffn_scale = base + weights + 16
    l.qkv = l.ffn_scale + 2 * c + 16
    l.relative = l.qkv + 3 * c * c
    l.head_scale = l.relative + (c // 32) * 8192
    l.projection = l.head_scale + align_up((c // 32) * 4, 16)
    l.attn_scale = l.projection + c * c
    l.end = l.attn_scale + 2 * c
    return l


def pre_layout() -> Layout:
    return Layout(128, 1, False, 0, 0, 4096, 9232, 9312, 12384, 20576, 20592, 21616,
                  21680, input_adapter=8208)


def upsample_layout(input_c: int, c: int) -> Layout:
    if input_c != 2 * c:
        raise ValueError("input channels must be twice output channels")
    expert, experts = c >= 64, c // 32 if c >= 64 else 0
    expand = experts * c * 128 if expert else c * 128
    weights = expand + (experts * 128 * 32 + c * c if expert else 128 * c)
    narrow_pad = 16 if c == 32 else 0
    l = Layout(128, c // 32, expert, experts, 0, expand)
    l.upsample = weights
    l.ffn_scale = l.upsample + input_c * c + narrow_pad
    l.transition_scale = l.ffn_scale + 2 * c + narrow_pad
    l.qkv = l.transition_scale + 2 * c
    l.relative = l.qkv + 3 * c * c
    l.head_scale = l.relative + (c // 32) * 8192
    l.projection = l.head_scale + align_up((c // 32) * 4, 16)
    l.attn_scale = l.projection + c * c
    l.end = l.attn_scale + 2 * c
    return l


def post_layout() -> Layout:
    return Layout(128, 1, False, 0, 0, 4096, 8208, 8400, 11472, 19664, 19680, 20704,
                  21808, input_scale=8272, adapter_scale=8336, head=20784)


def packed_input_index(k: int) -> int:
    base, within = k & ~31, k & 31
    return base + (within & 16) + ((within & 15) >> 2) * 2 + (within & 1) + (8 if within & 2 else 0)


def inverse_packed_input_index(k: int) -> int:
    base, within = k & ~31, k & 31
    return base + (within & 17) + ((within & 2) << 1) + ((within & 4) << 1) + ((within & 8) >> 2)


def packed_weight_index(k: int, n: int, outputs: int) -> int:
    kt, ki, nt, ni = k >> 5, k & 31, n >> 7, n & 127
    half, group, ing = ni >> 6, (ni & 63) >> 4, ni & 15
    lane = ((ing & 7) << 2) | ((ki & 15) >> 2)
    byte = ((ing >> 3) << 3) | ((ki >> 4) << 2) | (ki & 3)
    return kt * outputs * 32 + nt * 4096 + half * 2048 + group * 512 + lane * 16 + byte


def packed_f16_index(k: int, n: int, outputs: int) -> int:
    tile = (k >> 4) * ((outputs + 15) // 16) + (n >> 4)
    ki, ni = k & 15, n & 15
    lane = ((ni & 7) << 2) | ((ki & 7) >> 1)
    fragment = (2 if ki >= 8 else 0) + (ki & 1)
    return tile * 256 + lane * 8 + ((ni >> 3) & 1) * 4 + fragment


def tiled_token(token: int) -> int:
    x, y = token & 7, token >> 3
    return (y >> 2) * 32 + (x >> 2) * 16 + (y & 3) * 4 + (x & 3)


def inverse_tiled_token(token: int) -> int:
    tile, within = token >> 4, token & 15
    return ((tile >> 1) * 4 + (within >> 2)) * 8 + (tile & 1) * 4 + (within & 3)
