"""Compatibility imports for the shared Marlin implementation."""

from krea2pipe.marlin import (
    MARLIN_INPUT_DTYPES,
    MARLIN_MAX_PARALLEL,
    MARLIN_MIN_CAPABILITY,
    MARLIN_MIN_THREAD_K,
    MARLIN_MIN_THREAD_N,
    MarlinConversion,
    MarlinFP8Linear,
    _fuse_fp8_exponent_bias,
    _pack_fp8_weight,
    convert_fp8_linears,
    device_supports_marlin,
)

__all__ = [
    "MARLIN_INPUT_DTYPES",
    "MARLIN_MAX_PARALLEL",
    "MARLIN_MIN_CAPABILITY",
    "MARLIN_MIN_THREAD_K",
    "MARLIN_MIN_THREAD_N",
    "MarlinConversion",
    "MarlinFP8Linear",
    "convert_fp8_linears",
    "device_supports_marlin",
]
