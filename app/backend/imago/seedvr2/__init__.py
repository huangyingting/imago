"""SeedVR2 diffusion upscaler.

Derived from the official ByteDance-Seed/SeedVR repository (Apache-2.0; see
``LICENSE``). Runtime adaptations:

* ``common.distributed`` is replaced by :mod:`imago.seedvr2.parallel`
  (single process - every sequence-parallel collective is an identity);
* ``flash_attn_varlen_func`` is replaced by a ``scaled_dot_product_attention``
  based implementation (:mod:`imago.seedvr2.dit.attention`);
* apex ``FusedLayerNorm`` / ``FusedRMSNorm`` are replaced by the equivalent
  torch layers;
* checkpoints may be ``.safetensors`` (including native and Marlin fp8);
* :mod:`imago.seedvr2.color_fix` provides selectable color correction;
* ``max_resolution`` caps the long edge for predictable memory use.
"""

from .runner import (FP8_BACKENDS, OWNER, SeedVR2Config, SeedVR2Upscaler, release_upscaler,
                     seedvr2_upscale, upscaler_component, upscaler_loaded, weight_paths)

__all__ = [
    "FP8_BACKENDS",
    "OWNER",
    "SeedVR2Config",
    "SeedVR2Upscaler",
    "release_upscaler",
    "seedvr2_upscale",
    "upscaler_component",
    "upscaler_loaded",
    "weight_paths",
]
