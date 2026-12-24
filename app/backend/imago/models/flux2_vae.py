"""The FLUX.2 32-channel VAE, loaded and prepared alike by every backend
that decodes FLUX.2 latents, so they share one resident copy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .. import accel
from ..components import Component
from ..vae_decode import decode_items, diffusers_tiling_suspended

#: Loader name of the shared FLUX.2 VAE (see ``imago.components``).
FLUX2_VAE_LOADER = "flux2-vae"

# What a backend that decodes FLUX.2 latents declares about them. The VAE's
# 32 channels at 1/8 scale reach the DiTs 2x2-patched: 128 channels at 1/16.
FLUX2_LATENT_CHANNELS = 128
FLUX2_LATENT_DOWNSAMPLE = 16
FLUX2_LATENT_ARCH = "flux2_32ch"
#: File-name prefixes of the VAE assets that decode these latents.
FLUX2_VAE_PREFIXES = ("flux2-vae",)
#: Working memory per output pixel of the decode: an untiled FP32 decode took
#: 4,102 B/px on an H100 (16 GiB at 2048x2048; issue #220).
FLUX2_DECODE_PER_PIXEL = 4352


def flux2_vae_component(owner: str, path: Path, device: str, role: str = "vae") -> Component:
    """The FLUX.2 VAE component: every backend that declares it through here
    shares one resident copy per role loaded by :func:`load_flux2_vae`."""
    return Component(owner, role, (path,), (), device, immutable=True, loader=FLUX2_VAE_LOADER)


def load_flux2_vae(path: Path, device: str) -> Any:
    """Load the VAE in FP32 with diffusers tiling on for encoding (decoders
    suspend it and tile themselves); on CUDA it runs channels-last with a
    compiled decoder."""
    vae = _read_flux2_vae(path, device)
    vae.enable_tiling()
    if torch.device(device).type == "cuda":
        accel.tune_backends()
        vae = accel.channels_last(vae)
        vae.decoder = accel.compile_module(vae.decoder)
    return vae


def _read_flux2_vae(path: Path, device: str) -> Any:
    """Load a single-file FLUX.2 32-channel VAE ``.safetensors`` checkpoint.

    Supports both LDM full checkpoints (512-ch decoder) and OpenMOSS
    diffusers single-file slim checkpoints (384-ch ``decoder_block_out_channels``).
    """
    from diffusers import AutoencoderKLFlux2
    from diffusers.loaders.single_file_utils import convert_ldm_vae_checkpoint
    from safetensors.torch import load_file

    raw = load_file(str(path))
    is_diffusers = any(key.startswith("decoder.up_blocks.") for key in raw)
    conv_in = raw.get("decoder.conv_in.weight")
    decoder_ch = int(conv_in.shape[0]) if conv_in is not None else 512
    decoder_block_out_channels = (
        (96, 192, 384, 384) if decoder_ch == 384 else None
    )
    vae_kwargs: dict[str, Any] = dict(
        in_channels=3,
        out_channels=3,
        down_block_types=("DownEncoderBlock2D",) * 4,
        up_block_types=("UpDecoderBlock2D",) * 4,
        block_out_channels=(128, 256, 512, 512),
        layers_per_block=2,
        act_fn="silu",
        latent_channels=32,
        norm_num_groups=32,
        sample_size=1024,
        use_quant_conv=True,
        use_post_quant_conv=True,
        mid_block_add_attention=True,
        batch_norm_eps=1e-4,
        batch_norm_momentum=0.1,
        patch_size=(2, 2),
    )
    if decoder_block_out_channels is not None:
        vae_kwargs["decoder_block_out_channels"] = decoder_block_out_channels
    vae = AutoencoderKLFlux2(**vae_kwargs)
    if is_diffusers:
        converted = dict(raw)
    else:
        converted = convert_ldm_vae_checkpoint(raw, vae.config)
        for key, tensor in raw.items():
            if key.startswith("bn."):
                converted[key] = tensor
            elif key.startswith("encoder.quant_conv."):
                converted[key.removeprefix("encoder.")] = tensor
            elif key.startswith("decoder.post_quant_conv."):
                converted[key.removeprefix("decoder.")] = tensor
        target_sd = vae.state_dict()
        for key in list(converted):
            if key in target_sd and converted[key].ndim == 4 and target_sd[key].ndim == 2:
                converted[key] = converted[key].squeeze(-1).squeeze(-1)
    vae.load_state_dict(converted, strict=True)
    return vae.to(device=device, dtype=torch.float32).eval().requires_grad_(False)


def encode_flux2(vae: Any, image: torch.Tensor, *, device: str) -> torch.Tensor:
    """Encode BHWC ``[0, 1]`` RGB pixels to ``(B, 32, h, w)`` FLUX.2 VAE
    latents, the mode of their distribution, in float32."""
    pixels = image[..., :3].detach().float().clamp(0.0, 1.0).movedim(-1, 1).to(device=device) * 2.0 - 1.0
    if pixels.is_cuda:
        pixels = pixels.contiguous(memory_format=torch.channels_last)
    return vae.encode(pixels).latent_dist.mode().float()


def decode_flux2(
    vae: Any, latents: torch.Tensor, *, device: str, label: str, bytes_per_pixel: int,
) -> torch.Tensor:
    """Decode ``(B, 32, h, w)`` FLUX.2 VAE latents to BHWC ``[0, 1]`` CPU
    pixels, one item at a time, in one pass when it fits and otherwise tiled.
    The FLUX.2 VAE leaves no measurable 2px lattice, so nothing degrids it."""

    def decode(latent: torch.Tensor) -> torch.Tensor:
        if latent.is_cuda:
            latent = latent.contiguous(memory_format=torch.channels_last)
        return vae.decode(latent, return_dict=False)[0]

    with diffusers_tiling_suspended(vae):
        return decode_items(
            latents, decode, scale=8, bytes_per_pixel=bytes_per_pixel, device=device, label=label,
            finish=lambda pixels: pixels.movedim(1, -1),
        )
