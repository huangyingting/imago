"""Model-specific MOSS sampling profiles."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MossSamplingProfile:
    profile_id: str
    program_id: str
    label: str
    steps: int
    fixed_steps: bool
    cfg: float
    sampler: str
    scheduler: str
    megapixels: float
    multiple: int
    uncond_skip_layers: tuple[int, ...]
    uncond_skip_start_percent: float
    uncond_skip_end_percent: float


MOSS_WORKFLOWS = ("standard", "fast")

DEFAULT_MOSS_NEGATIVE_PROMPT = (
    "Amputee, severed hands, severed feet, twisted arms, twisted legs, "
    "multiple arms, multiple thighs, extra fingers, fused fingers, melted limbs, "
    "worst quality, bad anatomy, watermark, jpeg artifacts"
)

UNIVERSAL_MOSS_PROFILE = MossSamplingProfile(
    profile_id="universal",
    program_id="moss-image",
    label="MOSS Universal",
    steps=25,
    fixed_steps=False,
    cfg=3.0,
    sampler="er_sde",
    scheduler="beta",
    megapixels=2.0,
    multiple=32,
    uncond_skip_layers=(),
    uncond_skip_start_percent=0.0,
    uncond_skip_end_percent=0.0,
)
FAST_DMD_MOSS_PROFILE = MossSamplingProfile(
    profile_id="fast-dmd",
    program_id="moss-image-fast-dmd",
    label="MOSS Fast (12-step DMD)",
    steps=12,
    fixed_steps=False,
    cfg=3.0,
    sampler="er_sde",
    scheduler="simple",
    megapixels=1.5,
    multiple=32,
    uncond_skip_layers=(22,),
    uncond_skip_start_percent=0.0,
    uncond_skip_end_percent=0.5,
)


def moss_profile(model: str | None, workflow: str) -> MossSamplingProfile:
    """Sampling preset for a MOSS workflow; every MOSS checkpoint shares them."""
    del model
    return FAST_DMD_MOSS_PROFILE if workflow == "fast" else UNIVERSAL_MOSS_PROFILE
