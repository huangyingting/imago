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

#: Question asked of each head-match view. The forced binary answer is what makes
#: the defect visible at all; an open question about the same image returns
#: "proportions are normal".
HEAD_MATCH_PROMPT = (
    "Consider the person whose head is visible in this crop. Is that head "
    "correctly proportioned for the torso and body it is attached to, and does "
    "the neck join them naturally? Answer 'MATCH' or 'MISMATCH' first, then one "
    "short reason."
)

#: Fractional ``(left, top, right, bottom)`` crops voted on for a head mismatch.
#:
#: Ordered so the view that most reliably answers MATCH on a sound render runs
#: first: a single MATCH makes unanimity impossible and ends the check, so a
#: clean image usually costs one call instead of three.
HEAD_MATCH_VIEWS: tuple[tuple[str, tuple[float, float, float, float]], ...] = (
    ("upper", (0.0, 0.0, 1.0, 0.55)),
    ("centre", (0.35, 0.25, 0.85, 0.70)),
    ("full", (0.0, 0.0, 1.0, 1.0)),
)

#: Question asked for the thigh census.
#:
#: Every attempt to make the model *judge* this defect class failed against a
#: human-labelled set: asked whether a limb is misplaced the model answers from
#: the polarity of the question, clearing 14/14 known-bad images when asked
#: whether the limbs look right and flagging almost nothing when asked whether
#: one looks wrong. Asked to enumerate limbs with an owner, it never assigns a
#: third leg to anyone -- it opens a new owner instead. Asked to point at a
#: loose part with a bounding box, it returns none on every image.
#:
#: What survives measurement is a bare count, with the decision taken in code.
#: A surplus thigh is the single most common form of the defect, and unlike a
#: judgement the count cannot be talked out of the number it sees.
LIMB_CENSUS_PROMPT = (
    "Count the separate human thighs you can see, whole or partly. "
    "Answer with one digit only."
)

#: Crop the census runs on: the band where hips and legs live.
#:
#: The defect concentrates at the hip-to-leg junction, and cropping there both
#: enlarges it and removes the faces and upper bodies that otherwise dominate
#: the model's attention.
LIMB_CENSUS_VIEW: tuple[float, float, float, float] = (0.0, 0.40, 1.0, 1.0)

#: Grounding resolution for the census.
#:
#: Higher is not better here: measured against the same labels, 1024 px and
#: 1280 px each cost extra false flags for no extra detections, and 2048 px was
#: worse still. Counting a handful of large shapes does not need the detail,
#: and the smaller image also makes this the cheapest check in the gate.
LIMB_CENSUS_PX = 768

#: A body has two thighs, so a third one belongs to nobody.
#:
#: The threshold is not tunable up: the model almost never reports more than
#: four, so every count above two is already at the top of its range.
LIMB_CENSUS_MAX = 2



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


def parse_head_match(answer: str) -> bool:
    """Return ``True`` when a head-match view reports a mismatch.

    The reply is prose after the verdict word, so only the leading token is
    authoritative. An unreadable answer counts as MATCH: a view that cannot be
    parsed must not help build a unanimous rejection.
    """
    head = answer.strip().upper()
    if head.startswith("MISMATCH"):
        return True
    if head.startswith("MATCH"):
        return False
    logger.warning("head match view returned an unparsable verdict: %.60r", answer)
    return False


def parse_limb_census(answer: str) -> int | None:
    """Return the thigh count from a census reply, or ``None`` if unreadable.

    The reply is asked for as a bare digit. An unreadable answer must not be
    coerced to a number: a missing count is not the same as a count of zero,
    and treating it as either would let a parse failure decide a render's fate.
    """
    for character in answer.strip():
        if character.isdigit():
            return int(character)
    logger.warning("limb census returned an unparsable count: %.60r", answer)
    return None


def crop_view(
    image: "Tensor",
    box: tuple[float, float, float, float],
) -> "Tensor":
    """Crop a BHWC image tensor to a fractional ``(left, top, right, bottom)`` box."""
    left, top, right, bottom = box
    if not (0.0 <= left < right <= 1.0 and 0.0 <= top < bottom <= 1.0):
        raise ValueError(f"view box out of range: {box}")
    height, width = int(image.shape[1]), int(image.shape[2])
    x0, x1 = int(left * width), max(int(right * width), int(left * width) + 1)
    y0, y1 = int(top * height), max(int(bottom * height), int(top * height) + 1)
    return image[:, y0:y1, x0:x1, :]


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
    head_match_views: tuple[tuple[str, bool], ...] = ()
    thigh_count: int | None = None

    @property
    def head_mismatch(self) -> bool:
        """True when every head-match view voted mismatch."""
        return bool(self.head_match_views) and all(
            mismatch for _, mismatch in self.head_match_views
        )

    @property
    def limb_surplus(self) -> bool:
        """True when the census counted more thighs than a body can own."""
        return self.thigh_count is not None and self.thigh_count > LIMB_CENSUS_MAX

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
        if self.head_match_views:
            record["head_match_views"] = {
                name: ("mismatch" if mismatch else "match")
                for name, mismatch in self.head_match_views
            }
            record["head_mismatch"] = self.head_mismatch
        if self.thigh_count is not None:
            record["thigh_count"] = self.thigh_count
            record["limb_surplus"] = self.limb_surplus
        return record


@dataclass(frozen=True)
class AnatomyReviewSettings:
    """Resolved review configuration for one render."""

    attempts: int = 1
    on_reject: str = "abort"
    grounding_px: int = 768
    max_new_tokens: int = 128
    instruction: str = DEFAULT_INSTRUCTION
    head_match: bool = True
    limb_census: bool = False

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


def review_head_match(
    encoder: SupportsImageAnalysis,
    image: "Tensor",
    settings: AnatomyReviewSettings,
    *,
    seed: int = 0,
) -> tuple[tuple[str, bool], ...]:
    """Vote on whether a head is grossly mismatched to the body it sits on.

    Each view is judged independently and only a unanimous mismatch counts. On a
    30-render control set no sound image ever reached unanimity, while a
    single dissenting view was common, so anything less than unanimity would
    discard usable work. Voting stops at the first MATCH.
    """
    from .models.text_encoder import HEAD_MATCH_SYSTEM_PROMPT

    votes: list[tuple[str, bool]] = []
    for name, box in HEAD_MATCH_VIEWS:
        answer = encoder.analyze_images(
            [crop_view(image, box)],
            HEAD_MATCH_PROMPT,
            grounding_px=settings.grounding_px,
            max_new_tokens=min(settings.max_new_tokens, 80),
            seed=seed,
            temperature=0.0,
            system_prompt=HEAD_MATCH_SYSTEM_PROMPT,
        )
        mismatch = parse_head_match(answer)
        votes.append((name, mismatch))
        if not mismatch:
            break
    return tuple(votes)


def review_limb_census(
    encoder: SupportsImageAnalysis,
    image: "Tensor",
    settings: AnatomyReviewSettings,
    *,
    seed: int = 0,
) -> int | None:
    """Count the thighs in the hip band, or return ``None`` if unreadable.

    One short call returning a single digit, which makes this the cheapest
    check in the gate. The count is returned rather than a verdict because the
    decision belongs to the caller: what the model is good for here is the
    number, not the judgement.
    """
    from .models.text_encoder import LIMB_CENSUS_SYSTEM_PROMPT

    answer = encoder.analyze_images(
        [crop_view(image, LIMB_CENSUS_VIEW)],
        LIMB_CENSUS_PROMPT,
        grounding_px=LIMB_CENSUS_PX,
        max_new_tokens=3,
        seed=seed,
        temperature=0.0,
        system_prompt=LIMB_CENSUS_SYSTEM_PROMPT,
    )
    return parse_limb_census(answer)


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
    verification pass and dropped unless that pass confirms it. An image that
    survives that gate is then checked for a head-to-body mismatch, which the
    single-pass detector is blind to.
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
    head_match_views: tuple[tuple[str, bool], ...] = ()
    if settings.head_match and not flagged:
        # Only worth the extra views when nothing else rejected the render.
        head_match_views = review_head_match(encoder, image, settings, seed=seed)
        if head_match_views and all(m for _, m in head_match_views):
            flagged = True
            views = ", ".join(name for name, _ in head_match_views)
            analysis = (
                "RESULT: FLAG\n"
                "SEVERE ANATOMY: head is grossly mismatched to the body it is "
                f"attached to (unanimous across views: {views})"
            )
    thigh_count: int | None = None
    if settings.limb_census and not flagged:
        thigh_count = review_limb_census(encoder, image, settings, seed=seed)
        if thigh_count is not None and thigh_count > LIMB_CENSUS_MAX:
            flagged = True
            analysis = (
                "RESULT: FLAG\n"
                f"SEVERE ANATOMY: {thigh_count} thighs counted in the hip band, "
                "so at least one leg belongs to no body"
            )
    return AnatomyVerdict(
        attempt=attempt,
        seed=seed,
        flagged=flagged,
        analysis=analysis,
        verification=verification,
        elapsed_seconds=clock() - started,
        head_match_views=head_match_views,
        thigh_count=thigh_count,
    )
