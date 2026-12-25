"""Sparse, header-valid weights for CPU-only asset validation tests."""

import json
from math import prod
from pathlib import Path
import struct
import sys

from imago import bundles
from imago.backends.render_planning import single_pass
from imago.workflow_config import WorkflowConfig


def compile_text_render(cfg):
    """Render compiler for test descriptors: one ``denoise.standard`` pass."""
    return single_pass(cfg, "standard")


#: ``render_compiler`` of the test descriptors.
TEST_RENDER_COMPILER = "model_fixtures:compile_text_render"

KREA2_SHAPES = {
    "first.weight": (6144, 64),
    "last.linear.weight": (64, 6144),
    "blocks.0.attn.wq.weight": (6144, 6144),
    "blocks.0.attn.wk.weight": (1536, 6144),
    "blocks.0.attn.qknorm.qnorm.scale": (128,),
    "blocks.0.attn.qknorm.knorm.scale": (128,),
    "txtfusion.projector.weight": (1, 12),
    "txtfusion.layerwise_blocks.0.prenorm.scale": (2560,),
}


def write_weight_shapes(path, shapes):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    header = {}
    offset = 0
    for name, shape in shapes.items():
        end = offset + prod(shape) * 2
        header[name] = {"dtype": "BF16", "shape": shape, "data_offsets": [offset, end]}
        offset = end
    encoded = json.dumps(header, separators=(",", ":")).encode()
    encoded += b" " * (-len(encoded) % 8)
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        handle.truncate(8 + len(encoded) + offset)
    return path


def write_krea2_checkpoint(path):
    return write_weight_shapes(path, {
        f"model.diffusion_model.{key}": shape
        for key, shape in KREA2_SHAPES.items()
    })


def write_krea2_lora(path):
    return write_weight_shapes(path, {
        "diffusion_model.first.lora_A.weight": (1, 64),
        "diffusion_model.first.lora_B.weight": (6144, 1),
    })


def write_model_root(root, loras=()):
    write_krea2_checkpoint(
        Path(root) / "diffusion_models" / WorkflowConfig().dit_model_name,
    )
    for name in loras:
        write_krea2_lora(Path(root) / "loras" / name)
    vae = Path(root) / "vae" / WorkflowConfig().vae_name
    vae.parent.mkdir(parents=True, exist_ok=True)
    vae.touch()
    return str(root)


def krea2_models(root="/models", *, loras=(), runtime_loras=(), **settings):
    """Krea 2's model configuration for tests: the bundle's files under
    ``root``, on the CPU in float32 unless ``settings`` say otherwise.
    ``loras`` are ``(file, strength)`` and ``runtime_loras`` ``(adapter ID,
    file, strength)``, files named under ``root/loras``."""
    import torch

    from imago.backends.krea2_contract import bundled_asset
    from imago.backends.krea2_pipeline import Krea2Models

    root = Path(root)
    vae = root / "vae" / bundled_asset("vae")
    return Krea2Models(**{
        "dit": root / "diffusion_models" / bundled_asset("dit"),
        "text_encoder": root / "text_encoders" / bundled_asset("text_encoder"),
        "vae": vae,
        "decode_vae": vae,
        "loras": tuple((root / "loras" / name, strength) for name, strength in loras),
        "runtime_loras": tuple(
            (adapter_id, root / "loras" / name, strength) for adapter_id, name, strength in runtime_loras
        ),
        "device": "cpu",
        "dtype": torch.float32,
        **settings,
    })


class FakeDit:
    """A MOSS DiT stand-in around ``forward(latent, timestep, conditioning,
    *, skip_layers)``; it prepares no conditioning."""

    def __init__(self, forward):
        self.forward = forward

    def prepare_conditioning(self, conditioning, height, width):
        return None

    def __call__(self, latent, timestep, conditioning, *, skip_layers=(), prepared=None):
        return self.forward(latent, timestep, conditioning, skip_layers=skip_layers)


def resolve_every_model_to(monkeypatch, backend_id):
    """Make every model name resolve to ``backend_id``, in ``bundles`` and in
    each loaded imago module that imported ``backend_for_model``."""
    real = bundles.backend_for_model
    for name, module in list(sys.modules.items()):
        if name.startswith("imago") and getattr(module, "backend_for_model", None) is real:
            monkeypatch.setattr(module, "backend_for_model", lambda *_args: backend_id)
