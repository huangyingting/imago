"""Built-in backends, each described by its own model contract module."""

from . import (
    ideogram46_contract, krea2_contract, moss_image_contract, qwen_image_contract, z_image_contract,
)

BUILTIN_DESCRIPTORS = {
    descriptor.backend_id: descriptor
    for descriptor in (
        krea2_contract.DESCRIPTOR,
        moss_image_contract.DESCRIPTOR,
        moss_image_contract.DMD_DESCRIPTOR,
        z_image_contract.DESCRIPTOR,
        qwen_image_contract.DESCRIPTOR,
        ideogram46_contract.DESCRIPTOR,
    )
}
