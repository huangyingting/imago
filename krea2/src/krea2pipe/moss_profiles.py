"""Model-specific MOSS sampling profiles."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MossSamplingProfile:
    profile_id: str
    steps: int
    cfg: float
    sampler: str
    scheduler: str
    megapixels: float
    multiple: int
    uncond_skip_layers: tuple[int, ...]


OFFICIAL_MOSS_PROFILE = MossSamplingProfile(
    "official-v2", 50, 3.0, "euler", "moss", 1.0, 16, (22,),
)
MOODY_V2_PROFILE = MossSamplingProfile(
    "moody-v2", 25, 3.0, "euler", "beta", 3.0, 32, (),
)
TWO_PASS_MOSS_PROFILE = MossSamplingProfile(
    "two-pass", 25, 3.0, "er_sde", "beta", 4.0, 32, (),
)

_MOODY_V2_PREFIX = "moody-moss-mix-v4.1_00001__clean-"


def is_moody_v2_model(model: str | None) -> bool:
    if not model:
        return False
    filename = model.replace("\\", "/").rsplit("/", 1)[-1].casefold()
    return filename.startswith(_MOODY_V2_PREFIX) and filename.endswith(
        (".safetensors", ".sft")
    )


def standard_moss_profile(model: str | None) -> MossSamplingProfile:
    return MOODY_V2_PROFILE if is_moody_v2_model(model) else OFFICIAL_MOSS_PROFILE


def moss_profile(model: str | None, workflow: str) -> MossSamplingProfile:
    return TWO_PASS_MOSS_PROFILE if workflow == "two-pass" else standard_moss_profile(model)
