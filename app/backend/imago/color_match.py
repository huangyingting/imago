"""Standalone statistical color-transfer stage."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import torch
from torch import Tensor

METHODS = ("default", "hm", "reinhard", "mvgd", "mkl", "hm-mvgd-hm", "hm-mkl-hm")


def color_match(image_ref: Tensor, image_target: Tensor, method: str = "mkl",
                strength: float = 1.0) -> Tensor:
    """Transfer reference colors to a BHWC image batch.

    ``image_ref`` holds one reference for the whole batch or one per image.
    The result is float32 on ``image_target``'s device."""
    if method not in METHODS:
        choices = ", ".join(METHODS)
        raise ValueError(f"unsupported color-match method {method!r}; choose one of: {choices}")
    batch_size = image_target.size(0)
    if image_ref.size(0) not in (1, batch_size):
        raise ValueError(
            f"color match needs one reference or one per image, got {image_ref.size(0)} "
            f"for {batch_size} images"
        )
    if strength == 0:
        return image_target
    from color_matcher import ColorMatcher

    device = image_target.device
    images_ref = image_ref.cpu()
    images_target = image_target.cpu()

    def match_one(i: int) -> Tensor:
        cm = ColorMatcher()
        target_np = images_target[i].numpy()
        ref_np = images_ref[0 if images_ref.size(0) == 1 else i].numpy()
        result = cm.transfer(src=target_np, ref=ref_np, method=method)
        if strength != 1:
            result = target_np + strength * (result - target_np)
        return torch.from_numpy(result)

    if batch_size == 1:
        out = [match_one(0)]
    else:
        # ColorMatcher releases the GIL; cap workers to avoid oversubscribing NumPy.
        with ThreadPoolExecutor(max_workers=min(batch_size, 4)) as pool:
            out = list(pool.map(match_one, range(batch_size)))

    result = torch.stack(out, dim=0)
    if result.is_complex():
        result = result.real
    return result.to(device=device, dtype=torch.float32).clamp_(0, 1)
