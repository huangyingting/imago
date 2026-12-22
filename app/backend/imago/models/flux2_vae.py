"""The FLUX.2 32-channel VAE, loaded and prepared alike by every backend
that decodes FLUX.2 latents, so they share one resident copy."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from .. import accel, performance

#: Loader name of the shared FLUX.2 VAE (see ``imago.components``).
FLUX2_VAE_LOADER = "flux2-vae"


def load_flux2_vae(path: Path, device: str) -> Any:
    """Load the VAE in FP32 with diffusers tiling on for encoding (decoders
    suspend it and tile themselves); on CUDA it runs channels-last with a
    compiled decoder."""
    with performance.PERFORMANCE.measure("model_load", "flux2_vae", model=Path(path).name):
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


#: Peak decode activation bytes per output pixel, for the one-pass check.
DECODE_BYTES_PER_PIXEL = 4352


def decode_flux2(vae: Any, latents: torch.Tensor, *, device: str, label: str, degrid: bool = True) -> torch.Tensor:
    """Decode ``(B, 32, h, w)`` FLUX.2 VAE latents to BHWC ``[0, 1]`` CPU
    pixels, one item at a time, in one pass when it fits and otherwise tiled;
    ``degrid`` removes the VAE's 2px lattice where it is measurable."""
    from .vae import decode_tiled, decode_within_memory, diffusers_tiling_suspended, suppress_vae_nyquist_grid

    def decode(latent: torch.Tensor) -> torch.Tensor:
        if latent.is_cuda:
            latent = latent.contiguous(memory_format=torch.channels_last)
        return vae.decode(latent, return_dict=False)[0]

    images = []
    with diffusers_tiling_suspended(vae):
        for item in latents.split(1):
            pixels = decode_within_memory(
                item,
                untiled=decode,
                tiled=lambda latent: decode_tiled(decode, latent, scale=8),
                bytes_needed=item.shape[-2] * item.shape[-1] * 8 * 8 * DECODE_BYTES_PER_PIXEL,
                device=device,
                label=label,
            )
            pixels = (pixels.float().clamp(-1.0, 1.0) + 1.0) / 2.0
            if degrid:
                pixels = suppress_vae_nyquist_grid(pixels)
            images.append(pixels.movedim(1, -1).cpu())
    return torch.cat(images)
