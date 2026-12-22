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


def round_e4m3_f16_cuda(values: torch.Tensor) -> torch.Tensor:
    source = values.contiguous()
    output = torch.empty_like(source, dtype=torch.float16)
    count = source.numel()
    _publish_e4m3_kernel[(triton.cdiv(count, 256),)](source, output, count, BLOCK=256)
    return output
