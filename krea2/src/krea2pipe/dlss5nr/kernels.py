from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _publish_e4m3_kernel(source, output, count, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    mask = offsets < count
    values = tl.load(source + offsets, mask=mask)
    values = tl.where(values == values, values, 0.0)
    values = tl.maximum(tl.minimum(values, 448.0), -448.0)
    tl.store(output + offsets, values.to(tl.float8e4nv), mask=mask)


def publish_e4m3_cuda(values: torch.Tensor) -> torch.Tensor:
    source = values.contiguous()
    output = torch.empty_like(source, dtype=torch.float8_e4m3fn)
    count = source.numel()
    _publish_e4m3_kernel[(triton.cdiv(count, 256),)](source, output, count, BLOCK=256)
    return output


def round_e4m3_f16_cuda(values: torch.Tensor) -> torch.Tensor:
    source = values.contiguous()
    output = torch.empty_like(source, dtype=torch.float16)
    count = source.numel()
    _publish_e4m3_kernel[(triton.cdiv(count, 256),)](source, output, count, BLOCK=256)
    return output


@triton.jit
def _fp8_matmul_f16_kernel(
    source,
    weight,
    initial,
    scale,
    output,
    rows,
    K: tl.constexpr,
    N: tl.constexpr,
    PARTITION: tl.constexpr,
    HAS_SEED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row_offsets = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    column_offsets = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    if HAS_SEED:
        seed = tl.load(
            initial + row_offsets[:, None] * N + column_offsets[None, :],
            mask=(row_offsets[:, None] < rows) & (column_offsets[None, :] < N),
            other=0.0,
        ).to(tl.float16)
        scales = tl.load(
            scale + column_offsets[None, :],
            mask=column_offsets[None, :] < N,
            other=0.0,
        ).to(tl.float16)
        accumulator = (seed * scales).to(tl.float16)
    else:
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
    partition_sum = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
    for start in range(0, K, 32):
        inner = start + tl.arange(0, 32)
        source_values = tl.load(
            source + row_offsets[:, None] * K + inner[None, :],
            mask=row_offsets[:, None] < rows,
            other=0.0,
        )
        weight_values = tl.load(
            weight + inner[:, None] * N + column_offsets[None, :],
            mask=column_offsets[None, :] < N,
            other=0.0,
        )
        accumulator = tl.dot(
            source_values,
            weight_values,
            accumulator,
            out_dtype=tl.float16,
        )
        if PARTITION < K:
            if (start + 32) % PARTITION == 0:
                if start < PARTITION:
                    partition_sum = accumulator
                else:
                    partition_sum = (partition_sum + accumulator).to(tl.float16)
                accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
    if PARTITION < K:
        accumulator = partition_sum
    tl.store(
        output + row_offsets[:, None] * N + column_offsets[None, :],
        accumulator,
        mask=(row_offsets[:, None] < rows) & (column_offsets[None, :] < N),
    )


def fp8_matmul_f16_cuda(
    source: torch.Tensor,
    weight: torch.Tensor,
    initial: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    partition: int | None = None,
) -> torch.Tensor:
    if source.dtype != torch.float8_e4m3fn or weight.dtype != torch.float8_e4m3fn:
        raise TypeError("source and weight must use float8_e4m3fn")
    if source.shape[-1] != weight.shape[0] or source.shape[-1] % 32:
        raise ValueError("FP8 matrix dimensions must agree and K must be divisible by 32")
    shape = (*source.shape[:-1], weight.shape[1])
    source_2d = source.reshape(-1, source.shape[-1]).contiguous()
    weight_2d = weight.contiguous()
    output = torch.empty(
        (source_2d.shape[0], weight_2d.shape[1]),
        dtype=torch.float16,
        device=source.device,
    )
    has_seed = initial is not None
    if has_seed != (scale is not None):
        raise ValueError("initial and scale must be provided together")
    if has_seed:
        initial_2d = initial.reshape(-1, weight_2d.shape[1]).contiguous()
        scale_1d = scale.reshape(-1).contiguous()
        if initial_2d.shape != output.shape or scale_1d.numel() != weight_2d.shape[1]:
            raise ValueError("seed and scale shapes must match the matrix output")
    else:
        initial_2d = output
        scale_1d = output
    partition_size = source_2d.shape[1] if partition is None else partition
    if partition_size % 32 or source_2d.shape[1] % partition_size:
        raise ValueError("partition must divide K and be divisible by 32")
    _fp8_matmul_f16_kernel[
        (triton.cdiv(source_2d.shape[0], 16), triton.cdiv(weight_2d.shape[1], 16))
    ](
        source_2d,
        weight_2d,
        initial_2d,
        scale_1d,
        output,
        source_2d.shape[0],
        K=source_2d.shape[1],
        N=weight_2d.shape[1],
        PARTITION=partition_size,
        HAS_SEED=has_seed,
        BLOCK_M=16,
        BLOCK_N=16,
    )
    return output.reshape(shape)


@triton.jit
def _decode_e4m3(codes):
    magnitude = codes & 0x7F
    exponent = (magnitude >> 3) & 0xF
    mantissa = magnitude & 0x7
    normal = (1.0 + mantissa.to(tl.float32) * 0.125) * tl.exp2(
        exponent.to(tl.float32) - 7.0
    )
    subnormal = mantissa.to(tl.float32) * 0.001953125
    value = tl.where(exponent == 0, subnormal, normal)
    value = tl.where((codes & 0x80) != 0, -value, value)
    return tl.where(magnitude == 0x7F, 0.0, value)


@triton.jit
def _e4m3_exponent(codes):
    magnitude = codes & 0x7F
    exponent = (magnitude >> 3) & 0xF
    value = tl.where(exponent == 0, -6, exponent.to(tl.int32) - 7)
    return tl.where(magnitude == 0, -21, value)


@triton.jit
def _f16_exponent(values):
    bits = values.to(tl.float16).to(tl.uint16, bitcast=True)
    magnitude = bits & 0x7FFF
    exponent = (magnitude >> 10) & 0x1F
    value = tl.maximum(exponent.to(tl.int32) - 15, -14)
    return tl.where(magnitude == 0, -21, value)


@triton.jit
def _truncate(values):
    return tl.where(values >= 0.0, tl.floor(values), tl.ceil(values))


@triton.jit
def _software_f13_matmul_kernel(
    source,
    weight,
    initial,
    scale,
    output,
    rows,
    K: tl.constexpr,
    N: tl.constexpr,
    PARTITION: tl.constexpr,
    HAS_SEED: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    row_offsets = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    column_offsets = tl.program_id(1) * BLOCK_N + tl.arange(0, BLOCK_N)
    if HAS_SEED:
        seed = tl.load(
            initial + row_offsets[:, None] * N + column_offsets[None, :],
            mask=(row_offsets[:, None] < rows) & (column_offsets[None, :] < N),
            other=0.0,
        ).to(tl.float16)
        scales = tl.load(
            scale + column_offsets[None, :],
            mask=column_offsets[None, :] < N,
            other=0.0,
        ).to(tl.float16)
        accumulator = (seed * scales).to(tl.float16)
    else:
        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
    partition_sum = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
    for start in range(0, K, 16):
        inner = start + tl.arange(0, 16)
        source_codes = tl.load(
            source + row_offsets[:, None] * K + inner[None, :],
            mask=row_offsets[:, None] < rows,
            other=0,
        )
        weight_codes = tl.load(
            weight + inner[:, None] * N + column_offsets[None, :],
            mask=column_offsets[None, :] < N,
            other=0,
        )
        source_values = _decode_e4m3(source_codes)
        weight_values = _decode_e4m3(weight_codes)
        product_exponents = _e4m3_exponent(source_codes)[:, :, None] + _e4m3_exponent(
            weight_codes
        )[None, :, :]
        valid_products = (source_codes[:, :, None] & 0x7F) != 0
        valid_products &= (weight_codes[None, :, :] & 0x7F) != 0
        product_exponents = tl.where(valid_products, product_exponents, -21)
        maximum = tl.maximum(
            _f16_exponent(accumulator), tl.max(product_exponents, axis=1)
        )
        fixed_scale = tl.exp2(13.0 - maximum.to(tl.float32))
        fixed = _truncate(accumulator.to(tl.float32) * fixed_scale)
        products = source_values[:, :, None] * weight_values[None, :, :]
        fixed += tl.sum(
            _truncate(products * fixed_scale[:, None, :]), axis=1
        )
        accumulator = (
            fixed * tl.exp2(maximum.to(tl.float32) - 13.0)
        ).to(tl.float16)
        if PARTITION < K:
            if (start + 16) % PARTITION == 0:
                if start < PARTITION:
                    partition_sum = accumulator
                else:
                    partition_sum = (partition_sum + accumulator).to(tl.float16)
                accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float16)
    if PARTITION < K:
        accumulator = partition_sum
    tl.store(
        output + row_offsets[:, None] * N + column_offsets[None, :],
        accumulator,
        mask=(row_offsets[:, None] < rows) & (column_offsets[None, :] < N),
    )


def software_f13_matmul_cuda(
    source: torch.Tensor,
    weight: torch.Tensor,
    initial: torch.Tensor | None = None,
    scale: torch.Tensor | None = None,
    partition: int | None = None,
) -> torch.Tensor:
    if source.dtype != torch.float8_e4m3fn or weight.dtype != torch.float8_e4m3fn:
        raise TypeError("source and weight must use float8_e4m3fn")
    if source.shape[-1] != weight.shape[0] or source.shape[-1] % 16:
        raise ValueError("FP8 matrix dimensions must agree and K must be divisible by 16")
    shape = (*source.shape[:-1], weight.shape[1])
    source_2d = source.reshape(-1, source.shape[-1]).contiguous().view(torch.uint8)
    weight_2d = weight.contiguous().view(torch.uint8)
    output = torch.empty(
        (source_2d.shape[0], weight_2d.shape[1]),
        dtype=torch.float16,
        device=source.device,
    )
    has_seed = initial is not None
    if has_seed != (scale is not None):
        raise ValueError("initial and scale must be provided together")
    if has_seed:
        initial_2d = initial.reshape(-1, weight_2d.shape[1]).contiguous()
        scale_1d = scale.reshape(-1).contiguous()
        if initial_2d.shape != output.shape or scale_1d.numel() != weight_2d.shape[1]:
            raise ValueError("seed and scale shapes must match the matrix output")
    else:
        initial_2d = output
        scale_1d = output
    partition_size = source_2d.shape[1] if partition is None else partition
    if partition_size % 16 or source_2d.shape[1] % partition_size:
        raise ValueError("partition must divide K and be divisible by 16")
    _software_f13_matmul_kernel[
        (triton.cdiv(source_2d.shape[0], 4), triton.cdiv(weight_2d.shape[1], 8))
    ](
        source_2d,
        weight_2d,
        initial_2d,
        scale_1d,
        output,
        source_2d.shape[0],
        K=source_2d.shape[1],
        N=weight_2d.shape[1],
        PARTITION=partition_size,
        HAS_SEED=has_seed,
        BLOCK_M=4,
        BLOCK_N=8,
        num_warps=4,
    )
    return output.reshape(shape)
