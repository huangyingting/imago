"""Anatomy review gate that screens a base render before expensive upscaling.

The review reuses the resident Qwen3-VL text encoder, so it costs a short
generation rather than another model load. Only the cheap base image is
inspected: rejecting there avoids the tiled redraw, SeedVR2, and blend stages,
which dominate the cost of a render.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from hashlib import blake2b
from typing import TYPE_CHECKING, Any, Callable, Protocol, Sequence

if TYPE_CHECKING:  # pragma: no cover - typing only
    from torch import Tensor

logger = logging.getLogger(__name__)

MAX_SEED = (1 << 64) - 1

#: Instruction sent with every reviewed image. It deliberately names the only
#: defects worth discarding a render for; anything softer produces false flags
#: that would throw away usable work.
DEFAULT_INSTRUCTION = (
    "Check only whether one visible body has more than two attached arms, more "
    "than two attached legs, more than one attached head, or an unmistakably "
    "terminated missing arm or leg; or whether a fully visible head is clearly "
    "detached, or a major external organ such as a penis has an unobstructed root "
    "connected to a grossly impossible non-groin body region. Apply the strict "
    "ownership and visibility rules and exact PASS/FLAG response format."
)

#: A confirmed flag means the render is discarded, so a single opinion is not
#: enough. The second pass re-reads the image against the candidate finding and
#: must confirm it, which is the same protocol the offline report uses.
VERIFICATION_PROMPT = (
    "CANDIDATE FINDING TO VERIFY:\n"
    "{finding}\n\n"
    "Reject this finding unless its exact severe anatomical claim is "
    "unambiguously proven by visible connections."
)

#: Actions taken once every attempt has been rejected.
ON_REJECT_ACTIONS = ("abort", "keep")


class SupportsImageAnalysis(Protocol):
    def analyze_images(
        self,
        images: list["Tensor"],
        prompt: str,
        **kwargs: Any,
    ) -> str: ...


def parse_anatomy_flag(analysis: str) -> bool:
    """Parse the required anatomy result without treating malformed output as a pass."""
    first_line = analysis.lstrip().splitlines()[0] if analysis.strip() else ""
    if first_line == "RESULT: PASS":
        return False
    if first_line == "RESULT: FLAG":
        return True
    raise RuntimeError(
        "Qwen anatomy analysis did not start with RESULT: PASS or RESULT: FLAG"
    )


def parse_anatomy_verification(verification: str) -> bool:
    """Parse the mandatory second-pass verdict for a candidate flag."""
    first_line = (
        verification.lstrip().splitlines()[0]
        if verification.strip()
        else ""
    )
    if first_line == "VERIFICATION: CONFIRMED":
        return True
    if first_line == "VERIFICATION: REJECTED":
        return False
    raise RuntimeError(
        "Qwen anatomy verification did not return CONFIRMED or REJECTED"
    )


class AnatomyReviewRejected(RuntimeError):
    """Every attempt was rejected and the configured action is to abort."""

    def __init__(self, verdicts: Sequence["AnatomyVerdict"]):
        self.verdicts = tuple(verdicts)
        attempts = len(self.verdicts)
        detail = ""
        if self.verdicts:
            finding = self.verdicts[-1].analysis.strip().splitlines()
            if len(finding) > 1:
                detail = f": {finding[-1].strip()}"
        super().__init__(
            f"anatomy review rejected all {attempts} "
            f"attempt{'s' if attempts != 1 else ''}{detail}"
        )


@dataclass(frozen=True)
class AnatomyVerdict:
    """Outcome of reviewing one rendered candidate."""

    attempt: int
    seed: int
    flagged: bool
    analysis: str
    verification: str | None = None
    elapsed_seconds: float = 0.0

    def as_json(self) -> dict[str, object]:
        record: dict[str, object] = {
            "attempt": self.attempt,
            "seed": self.seed,
            "flagged": self.flagged,
            "analysis": self.analysis,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
        }
        if self.verification is not None:
            record["verification"] = self.verification
        return record


@dataclass(frozen=True)
class AnatomyReviewSettings:
    """Resolved review configuration for one render."""

    attempts: int = 1
    on_reject: str = "abort"
    grounding_px: int = 768
    max_new_tokens: int = 128
    instruction: str = DEFAULT_INSTRUCTION

    def __post_init__(self) -> None:
        if self.attempts < 1:
            raise ValueError("anatomy review attempts must be at least 1")
        if self.on_reject not in ON_REJECT_ACTIONS:
            choices = ", ".join(ON_REJECT_ACTIONS)
            raise ValueError(
                f"anatomy review on-reject must be one of: {choices}"
            )
        if self.grounding_px < 1:
            raise ValueError("anatomy review grounding px must be positive")
        if self.max_new_tokens < 1:
            raise ValueError("anatomy review max new tokens must be positive")
        if not self.instruction.strip():
            raise ValueError("anatomy review instruction must not be empty")


def retry_seed(seed: int, attempt: int) -> int:
    """Return a stable, well-separated seed for a review retry.

    Retries hash rather than increment, because neighbouring seeds are already
    claimed by batch images and seed variance, and an adjacent seed also tends
    to reproduce the composition the review just rejected.
    """
    if attempt < 0:
        raise ValueError("attempt must be non-negative")
    if attempt == 0:
        return seed & MAX_SEED
    digest = blake2b(
        f"anatomy-retry:{seed & MAX_SEED}:{attempt}".encode(),
        digest_size=8,
    ).digest()
    return int.from_bytes(digest, "big") & MAX_SEED


def review_image(
    encoder: SupportsImageAnalysis,
    image: "Tensor",
    settings: AnatomyReviewSettings,
    *,
    attempt: int = 1,
    seed: int = 0,
    clock: Callable[[], float] | None = None,
) -> AnatomyVerdict:
    """Review one rendered image and return its verdict.

    A flag from the first pass is only a candidate: it is escalated to the
    verification pass and dropped unless that pass confirms it.
    """
    # Imported lazily: the review core is pulled in by the CLI and the HTTP
    # API, which must not pay for transformers at startup.
    from .models.text_encoder import ANATOMY_VERIFICATION_SYSTEM_PROMPT

    if clock is None:
        from time import monotonic as clock

    started = clock()
    analysis = encoder.analyze_images(
        [image],
        settings.instruction,
        grounding_px=settings.grounding_px,
        max_new_tokens=settings.max_new_tokens,
        seed=seed,
        temperature=0.0,
    )
    flagged = parse_anatomy_flag(analysis)
    verification: str | None = None
    if flagged:
        verification = encoder.analyze_images(
            [image],
            VERIFICATION_PROMPT.format(finding=analysis),
            grounding_px=settings.grounding_px,
            max_new_tokens=min(settings.max_new_tokens, 64),
            seed=seed,
            temperature=0.0,
            system_prompt=ANATOMY_VERIFICATION_SYSTEM_PROMPT,
        )
        flagged = parse_anatomy_verification(verification)
        if not flagged:
            analysis = "RESULT: PASS"
    return AnatomyVerdict(
        attempt=attempt,
        seed=seed,
        flagged=flagged,
        analysis=analysis,
        verification=verification,
        elapsed_seconds=clock() - started,
    )
