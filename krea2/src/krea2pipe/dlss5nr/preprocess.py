from __future__ import annotations

import numpy as np
import torch

from .geometry import Geometry


def _u32(value: np.ndarray) -> np.ndarray:
    return value.astype(np.uint32, copy=False)


def _hash_uniform(value: np.ndarray) -> np.ndarray:
    mixed = _u32(value.copy())
    mixed = _u32((mixed >> ((mixed >> np.uint32(28)) + np.uint32(4))) ^ mixed)
    mixed = _u32(mixed * np.uint32(0x108EF2D9))
    integer = _u32(((mixed >> np.uint32(30)) ^ (mixed >> np.uint32(8))) + np.uint32(1))
    return integer.astype(np.float32) * np.float32(2**-24)


def gaussian3(width: int, height: int, seed: int) -> np.ndarray:
    y, x = np.indices((height, width), dtype=np.uint32)
    with np.errstate(over="ignore"):
        base = _u32(
            x * np.uint32(0x8DA6B343)
            ^ np.uint32(seed) * np.uint32(0x9E3779B9)
            ^ y * np.uint32(0xD8163841)
            ^ np.uint32(0x243F6A88)
        )
        base = _u32((base >> ((base >> np.uint32(28)) + np.uint32(4))) ^ base)
        base = _u32(base * np.uint32(0x108EF2D9))
        base = _u32((base >> np.uint32(22)) ^ base)
    constants = (
        (0x2C9277B5, 0xAC564B05),
        (0xFA6DC5F9, 0x4712A88E),
        (0xCAA5B80D, 0x21DD796B),
        (0x83232C31, 0x3463E0AC),
    )
    with np.errstate(over="ignore"):
        u = [_hash_uniform(_u32(base * np.uint32(a) + np.uint32(b))) for a, b in constants]
    log2e = np.array(0x3F317218, dtype=np.uint32).view(np.float32)
    tau = np.array(0x40C90FDB, dtype=np.uint32).view(np.float32)
    r0 = np.sqrt(np.log2(u[0]) * log2e * np.float32(-2.0))
    r1 = np.sqrt(np.log2(u[2]) * log2e * np.float32(-2.0))
    return np.stack((r0 * np.cos(u[1] * tau), r0 * np.sin(u[1] * tau), r1 * np.cos(u[3] * tau)), -1).astype(np.float16).astype(np.float32)


def _reflect_indices(length: int, valid: int) -> np.ndarray:
    if valid == 1:
        return np.zeros(length, dtype=np.int64)
    period = 2 * valid - 2
    x = np.arange(length, dtype=np.int64) % period
    return np.where(x < valid, x, period - x)


def _u32_torch(value: torch.Tensor) -> torch.Tensor:
    return value & 0xFFFFFFFF


def _hash_uniform_torch(value: torch.Tensor) -> torch.Tensor:
    mixed = _u32_torch(value)
    mixed = _u32_torch(torch.bitwise_right_shift(mixed, (mixed >> 28) + 4) ^ mixed)
    mixed = _u32_torch(mixed * 0x108EF2D9)
    integer = _u32_torch(((mixed >> 30) ^ (mixed >> 8)) + 1)
    return integer.to(torch.float32) * (2.0**-24)


def _gaussian3_cuda(width: int, height: int, seed: int, device: torch.device) -> tuple[torch.Tensor, ...]:
    x = torch.arange(width, device=device, dtype=torch.int64).unsqueeze(0)
    y = torch.arange(height, device=device, dtype=torch.int64).unsqueeze(1)
    seed_term = (int(seed) * 0x9E3779B9) & 0xFFFFFFFF
    base = _u32_torch(
        (x * 0x8DA6B343) ^ seed_term ^ (y * 0xD8163841) ^ 0x243F6A88
    )
    base = _u32_torch(torch.bitwise_right_shift(base, (base >> 28) + 4) ^ base)
    base = _u32_torch(base * 0x108EF2D9)
    base = _u32_torch((base >> 22) ^ base)
    constants = (
        (0x2C9277B5, 0xAC564B05),
        (0xFA6DC5F9, 0x4712A88E),
        (0xCAA5B80D, 0x21DD796B),
        (0x83232C31, 0x3463E0AC),
    )
    u0 = _hash_uniform_torch(_u32_torch(base * constants[0][0] + constants[0][1]))
    u1 = _hash_uniform_torch(_u32_torch(base * constants[1][0] + constants[1][1]))
    r0 = torch.sqrt(torch.log2(u0) * (-2.0 * 0.6931471805599453))
    g0 = (r0 * torch.cos(u1 * 6.283185307179586)).to(torch.float16)
    g1 = (r0 * torch.sin(u1 * 6.283185307179586)).to(torch.float16)
    del u0, u1, r0
    u2 = _hash_uniform_torch(_u32_torch(base * constants[2][0] + constants[2][1]))
    u3 = _hash_uniform_torch(_u32_torch(base * constants[3][0] + constants[3][1]))
    r1 = torch.sqrt(torch.log2(u2) * (-2.0 * 0.6931471805599453))
    g2 = (r1 * torch.cos(u3 * 6.283185307179586)).to(torch.float16)
    return g0, g1, g2


def _reflect_indices_torch(length: int, valid: int, device: torch.device) -> torch.Tensor:
    if valid == 1:
        return torch.zeros(length, dtype=torch.int64, device=device)
    period = 2 * valid - 2
    index = torch.arange(length, dtype=torch.int64, device=device) % period
    return torch.where(index < valid, index, period - index)


def _make_features_cuda(
    image: torch.Tensor,
    geometry: Geometry,
    *,
    history: torch.Tensor | None,
    style: int,
    tone: float,
    structure: float,
    skin: float,
    auto_mask: bool,
    seed: int,
    device: torch.device,
) -> torch.Tensor:
    rgb = image[..., :3].detach().to(device=device, dtype=torch.float32)
    if rgb.shape[:2] != (geometry.valid_height, geometry.valid_width):
        raise ValueError("image dimensions do not match geometry")
    yi = _reflect_indices_torch(geometry.full_height, geometry.valid_height, device)
    xi = _reflect_indices_torch(geometry.full_width, geometry.valid_width, device)
    proxy = rgb[yi[:, None], xi[None, :]]
    proxy = (proxy.to(torch.float16) - 0.5) * 0.125
    if history is None:
        history_proxy = proxy
    else:
        history_rgb = history[..., :3].detach().to(device=device, dtype=torch.float32)
        if history_rgb.shape[:2] != (geometry.valid_height, geometry.valid_width):
            raise ValueError("history dimensions do not match geometry")
        history_proxy = history_rgb[yi[:, None], xi[None, :]]
        history_proxy = (history_proxy.to(torch.float16) - 0.5) * 0.125
    features = torch.zeros(
        (geometry.full_height, geometry.full_width, 16), dtype=torch.float16, device=device
    )
    features[..., 0], features[..., 1], features[..., 2] = _gaussian3_cuda(
        geometry.full_width, geometry.full_height, seed, device
    )
    features[..., 3] = 1.0
    features[..., 4:7] = proxy
    features[..., 7:10] = history_proxy
    features[..., 10] = style / 128.0
    features[..., 11] = tone
    features[..., 12] = 1.0 if auto_mask else structure
    features[..., 13] = (structure if skin < 0 else skin) if auto_mask else -1.0
    features[..., 14] = structure if auto_mask else -1.0
    return features


def make_features(
    image: torch.Tensor,
    geometry: Geometry,
    *,
    history: torch.Tensor | None = None,
    style: int = 0,
    tone: float = 1.0,
    structure: float = 1.0,
    skin: float = -1.0,
    auto_mask: bool = True,
    seed: int = 0,
    device: str | torch.device | None = None,
) -> torch.Tensor:
    """Build input features from a code-space image and optional reprojected history."""
    target = torch.device(device) if device is not None else image.device
    if target.type == "cuda":
        return _make_features_cuda(
            image,
            geometry,
            history=history,
            style=style,
            tone=tone,
            structure=structure,
            skin=skin,
            auto_mask=auto_mask,
            seed=seed,
            device=target,
        )
    if target.type != "cpu":
        raise ValueError(f"unsupported preprocessing device: {target}")
    rgb = image[..., :3].detach().cpu().numpy().astype(np.float32)
    if rgb.shape[:2] != (geometry.valid_height, geometry.valid_width):
        raise ValueError("image dimensions do not match geometry")
    yi = _reflect_indices(geometry.full_height, geometry.valid_height)
    xi = _reflect_indices(geometry.full_width, geometry.valid_width)
    proxy = rgb[yi[:, None], xi[None, :]]
    proxy = ((proxy.astype(np.float16) - np.float16(0.5)).astype(np.float16) * np.float16(0.125)).astype(np.float16)
    if history is None:
        history_proxy = proxy
    else:
        history_rgb = history[..., :3].detach().cpu().numpy().astype(np.float32)
        if history_rgb.shape[:2] != (geometry.valid_height, geometry.valid_width):
            raise ValueError("history dimensions do not match geometry")
        history_proxy = history_rgb[yi[:, None], xi[None, :]]
        history_proxy = (
            (history_proxy.astype(np.float16) - np.float16(0.5)).astype(np.float16)
            * np.float16(0.125)
        ).astype(np.float16)
    features = np.zeros((geometry.full_height, geometry.full_width, 16), dtype=np.float32)
    features[..., :3] = gaussian3(geometry.full_width, geometry.full_height, seed)
    features[..., 3] = 1.0
    features[..., 4:7] = proxy
    features[..., 7:10] = history_proxy
    features[..., 10] = np.float32(style / 128.0)
    features[..., 11] = np.float16(tone)
    features[..., 12] = np.float16(1.0 if auto_mask else structure)
    features[..., 13] = np.float16((structure if skin < 0 else skin) if auto_mask else -1.0)
    features[..., 14] = np.float16(structure if auto_mask else -1.0)
    return torch.from_numpy(features)
