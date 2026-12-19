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


OFFICIAL_MOSS_PROFILE = MossSamplingProfile(
    profile_id="official-v2",
    program_id="moss-image",
    label="MOSS-Image-SFT",
    steps=50,
    fixed_steps=False,
    cfg=3.0,
    sampler="euler",
    scheduler="moss",
    megapixels=1.0,
    multiple=16,
    uncond_skip_layers=(22,),
    uncond_skip_start_percent=0.0,
    uncond_skip_end_percent=1.0,
)
MOODY_V2_PROFILE = MossSamplingProfile(
    profile_id="moody-v2",
    program_id="moss-image-moody-v2",
    label="Moody MOSS V2",
    steps=25,
    fixed_steps=True,
    cfg=3.0,
    sampler="euler",
    scheduler="beta",
    megapixels=3.0,
    multiple=32,
    uncond_skip_layers=(),
    uncond_skip_start_percent=0.0,
    uncond_skip_end_percent=0.0,
)
PORNMASTER_V2_PROFILE = MossSamplingProfile(
    profile_id="pornmaster-v2",
    program_id="moss-image-pornmaster-v2",
    label="PornMaster MOSS V2",
    steps=25,
    fixed_steps=True,
    cfg=2.5,
    sampler="er_sde",
    scheduler="simple",
    megapixels=1.0,
    multiple=16,
    uncond_skip_layers=(22,),
    uncond_skip_start_percent=0.0,
    uncond_skip_end_percent=0.5,
)
TWO_PASS_MOSS_PROFILE = MossSamplingProfile(
    profile_id="two-pass",
    program_id="moss-image-two-pass",
    label="MOSS two-pass",
    steps=25,
    fixed_steps=True,
    cfg=3.0,
    sampler="er_sde",
    scheduler="simple",
    megapixels=4.0,
    multiple=32,
    uncond_skip_layers=(),
    uncond_skip_start_percent=0.0,
    uncond_skip_end_percent=0.0,
)

_MOODY_V2_PREFIXES = ("moss-moody-mix__", "moss-moody-")
_PORNMASTER_V2_PREFIXES = ("moss-pornmaster__", "moss-pornmaster-")


def _filename(model: str | None) -> str:
    return model.replace("\\", "/").rsplit("/", 1)[-1].casefold() if model else ""


def is_moody_v2_model(model: str | None) -> bool:
    filename = _filename(model)
    return filename.startswith(_MOODY_V2_PREFIXES) and filename.endswith(
        (".safetensors", ".sft")
    )


def is_pornmaster_v2_model(model: str | None) -> bool:
    filename = _filename(model)
    return filename.startswith(_PORNMASTER_V2_PREFIXES) and filename.endswith(
        (".safetensors", ".sft")
    )


def standard_moss_profile(model: str | None) -> MossSamplingProfile:
    if is_moody_v2_model(model):
        return MOODY_V2_PROFILE
    if is_pornmaster_v2_model(model):
        return PORNMASTER_V2_PROFILE
    return OFFICIAL_MOSS_PROFILE


def moss_profile(model: str | None, workflow: str) -> MossSamplingProfile:
    return TWO_PASS_MOSS_PROFILE if workflow == "two-pass" else standard_moss_profile(model)
