import pytest
import torch

from imago import anatomy_review, workflow
from imago.anatomy_review import (
    AnatomyReviewRejected,
    AnatomyReviewSettings,
    AnatomyVerdict,
    retry_seed,
    review_image,
)

PASS = "RESULT: PASS"
FLAG = "RESULT: FLAG\nThe left figure has three attached arms."


class FakeEncoder:
    """Returns queued analysis replies and records how each pass was called."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.calls: list[dict] = []

    def analyze_images(self, images, prompt, **kwargs):
        self.calls.append({"images": images, "prompt": prompt, **kwargs})
        return self.replies.pop(0)


def settings(**overrides) -> AnatomyReviewSettings:
    """Settings for the primary gate.

    ``head_match`` defaults off here so these tests exercise one pass at a time;
    the multi-view vote has its own dedicated tests below.
    """
    return AnatomyReviewSettings(**{"head_match": False, **overrides})


def test_review_passes_without_a_verification_pass():
    encoder = FakeEncoder(PASS)

    verdict = review_image(encoder, torch.zeros(1, 4, 4, 3), settings())

    assert verdict.flagged is False
    assert verdict.verification is None
    assert len(encoder.calls) == 1


def test_review_confirms_a_flag_with_a_second_pass():
    encoder = FakeEncoder(FLAG, "VERIFICATION: CONFIRMED")

    verdict = review_image(
        encoder, torch.zeros(1, 4, 4, 3), settings(), attempt=2, seed=7
    )

    assert verdict.flagged is True
    assert verdict.attempt == 2 and verdict.seed == 7
    assert verdict.verification == "VERIFICATION: CONFIRMED"
    assert len(encoder.calls) == 2
    assert "three attached arms" in encoder.calls[1]["prompt"]
    assert encoder.calls[1]["system_prompt"]


def test_review_downgrades_an_unconfirmed_flag_to_a_pass():
    encoder = FakeEncoder(FLAG, "VERIFICATION: REJECTED")

    verdict = review_image(encoder, torch.zeros(1, 4, 4, 3), settings())

    assert verdict.flagged is False
    assert verdict.analysis == PASS
    assert verdict.verification == "VERIFICATION: REJECTED"


def test_review_uses_the_configured_grounding_and_token_budget():
    encoder = FakeEncoder(PASS)

    review_image(
        encoder,
        torch.zeros(1, 4, 4, 3),
        settings(grounding_px=512, max_new_tokens=96),
        seed=3,
    )

    call = encoder.calls[0]
    assert call["grounding_px"] == 512
    assert call["max_new_tokens"] == 96
    assert call["seed"] == 3
    assert call["temperature"] == 0.0


def test_review_refuses_to_treat_malformed_output_as_a_pass():
    encoder = FakeEncoder("looks fine to me")

    with pytest.raises(RuntimeError, match="RESULT: PASS or RESULT: FLAG"):
        review_image(encoder, torch.zeros(1, 4, 4, 3), settings())


def test_review_refuses_malformed_verification_output():
    encoder = FakeEncoder(FLAG, "maybe")

    with pytest.raises(RuntimeError, match="CONFIRMED or REJECTED"):
        review_image(encoder, torch.zeros(1, 4, 4, 3), settings())


def test_review_records_elapsed_time():
    encoder = FakeEncoder(PASS)
    ticks = iter((10.0, 12.5))

    verdict = review_image(
        encoder, torch.zeros(1, 4, 4, 3), settings(), clock=lambda: next(ticks)
    )

    assert verdict.elapsed_seconds == pytest.approx(2.5)


def test_retry_seed_keeps_the_first_attempt_on_the_requested_seed():
    assert retry_seed(1234, 0) == 1234


def test_retry_seed_is_deterministic_distinct_and_in_range():
    seeds = [retry_seed(1234, attempt) for attempt in range(6)]

    assert seeds == [retry_seed(1234, attempt) for attempt in range(6)]
    assert len(set(seeds)) == len(seeds)
    assert all(0 <= seed <= anatomy_review.MAX_SEED for seed in seeds)
    assert retry_seed(1235, 1) != retry_seed(1234, 1)


def test_retry_seed_rejects_a_negative_attempt():
    with pytest.raises(ValueError, match="non-negative"):
        retry_seed(1, -1)


@pytest.mark.parametrize(
    "overrides, message",
    (
        ({"attempts": 0}, "at least 1"),
        ({"on_reject": "explode"}, "abort, keep"),
        ({"grounding_px": 0}, "grounding px"),
        ({"max_new_tokens": 0}, "max new tokens"),
        ({"instruction": "  "}, "must not be empty"),
    ),
)
def test_settings_reject_unusable_values(overrides, message):
    with pytest.raises(ValueError, match=message):
        settings(**overrides)


def test_rejection_error_carries_the_verdicts_and_last_finding():
    verdicts = (
        AnatomyVerdict(attempt=1, seed=1, flagged=True, analysis=FLAG),
        AnatomyVerdict(attempt=2, seed=2, flagged=True, analysis=FLAG),
    )

    error = AnatomyReviewRejected(verdicts)

    assert error.verdicts == verdicts
    assert "all 2 attempts" in str(error)
    assert "three attached arms" in str(error)


def test_verdict_json_omits_a_missing_verification():
    verdict = AnatomyVerdict(
        attempt=1, seed=9, flagged=False, analysis=PASS, elapsed_seconds=1.2345
    )

    assert verdict.as_json() == {
        "attempt": 1,
        "seed": 9,
        "flagged": False,
        "analysis": PASS,
        "elapsed_seconds": 1.234,
    }


def test_config_resolves_review_settings_from_its_own_fields():
    cfg = workflow.WorkflowConfig(
        anatomy_review=True,
        anatomy_review_attempts=4,
        anatomy_review_on_reject="keep",
        anatomy_review_grounding_px=640,
        anatomy_review_max_new_tokens=100,
        anatomy_review_instruction="Look for extra limbs.",
    )

    resolved = cfg.resolve_anatomy_review()

    assert resolved == AnatomyReviewSettings(
        attempts=4,
        on_reject="keep",
        grounding_px=640,
        max_new_tokens=100,
        instruction="Look for extra limbs.",
    )


class ReviewPipeline:
    """Minimal pipeline stub that records the seed used for every sample."""

    def __init__(self, *replies: str):
        self.replies = list(replies)
        self.seeds: list[int] = []
        self.reviews = 0

    dit = object()

    def encode_prompt(self, *_args, **_kwargs):
        return torch.zeros(1, 2, 8)

    @staticmethod
    def empty_latent(width, height, batch_size):
        return torch.zeros(batch_size, 16, height // 8, width // 8)

    def sample(self, _cond, _latent, seed, *_args, **_kwargs):
        self.seeds.append(seed)
        return torch.zeros(1, 16, 4, 4)

    @staticmethod
    def vae_decode(_samples):
        return torch.zeros(1, 32, 32, 3)

    def analyze_images(self, _images, _prompt, **_kwargs):
        self.reviews += 1
        return self.replies.pop(0)


@pytest.fixture()
def gated_workflow(monkeypatch):
    """Run ``run_workflow`` against a stub pipeline with every stage disabled."""

    def run(pipeline: ReviewPipeline, **overrides):
        monkeypatch.setattr(workflow, "preflight", lambda _cfg: None)
        monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
        monkeypatch.setattr(
            workflow,
            "_cached_pipeline",
            lambda _cfg, _plan=None: pipeline,
        )
        # The review runs on the registered vision-language runtime.
        monkeypatch.setattr(workflow, "_conditioning_pipeline", lambda _cfg: pipeline)
        cfg = workflow.WorkflowConfig(
            prompt="A portrait.",
            seed=1234,
            width=32,
            height=32,
            loras=[],
            save=False,
            run_tiled_redraw=False,
            run_color_match=False,
            run_seedvr2=False,
            run_blend=False,
            device="cpu",
            dtype=torch.float32,
            **{"anatomy_review_head_match": False, **overrides},
        )
        return workflow.run_workflow(cfg)

    return run


def test_workflow_skips_the_review_when_the_switch_is_off(gated_workflow):
    pipeline = ReviewPipeline()

    result = gated_workflow(pipeline)

    assert pipeline.reviews == 0
    assert pipeline.seeds == [1234]
    assert result.seed == 1234
    assert result.anatomy_verdicts == []


def test_workflow_accepts_a_passing_first_render(gated_workflow):
    pipeline = ReviewPipeline(PASS)

    result = gated_workflow(pipeline, anatomy_review=True)

    assert pipeline.seeds == [1234]
    assert [verdict.flagged for verdict in result.anatomy_verdicts] == [False]
    assert result.seed == 1234


def test_workflow_retries_a_flagged_render_with_a_fresh_seed(gated_workflow, monkeypatch):
    pipeline = ReviewPipeline(FLAG, "VERIFICATION: CONFIRMED", PASS)
    enhanced_seeds = []

    def enhance(image, **kwargs):
        assert pipeline.reviews == 3
        enhanced_seeds.append(kwargs["seed"])
        return image

    monkeypatch.setattr(workflow.dlss5, "enhance", enhance)
    result = gated_workflow(
        pipeline, anatomy_review=True, run_dlss5=True,
        dlss5_position="before-upscale", dlss5_seed="generation",
    )

    assert pipeline.seeds == [1234, retry_seed(1234, 1)]
    assert [verdict.flagged for verdict in result.anatomy_verdicts] == [
        True,
        False,
    ]
    assert result.seed == retry_seed(1234, 1)
    assert enhanced_seeds == [result.seed]


def test_workflow_does_not_retry_an_unconfirmed_flag(gated_workflow):
    pipeline = ReviewPipeline(FLAG, "VERIFICATION: REJECTED")

    result = gated_workflow(pipeline, anatomy_review=True)

    assert pipeline.seeds == [1234]
    assert result.anatomy_verdicts[0].flagged is False


def test_workflow_aborts_once_every_attempt_is_confirmed_flagged(gated_workflow, monkeypatch):
    pipeline = ReviewPipeline(
        FLAG, "VERIFICATION: CONFIRMED", FLAG, "VERIFICATION: CONFIRMED"
    )
    monkeypatch.setattr(
        workflow.dlss5, "enhance",
        lambda *_args, **_kwargs: pytest.fail("DLSS ran on a rejected image"),
    )

    with pytest.raises(AnatomyReviewRejected) as raised:
        gated_workflow(
            pipeline, anatomy_review=True, anatomy_review_attempts=2,
            run_dlss5=True, dlss5_position="before-upscale",
        )

    assert len(raised.value.verdicts) == 2
    assert pipeline.seeds == [1234, retry_seed(1234, 1)]


def test_workflow_keeps_the_last_candidate_when_configured_to(gated_workflow):
    pipeline = ReviewPipeline(
        FLAG, "VERIFICATION: CONFIRMED", FLAG, "VERIFICATION: CONFIRMED"
    )

    result = gated_workflow(
        pipeline,
        anatomy_review=True,
        anatomy_review_attempts=2,
        anatomy_review_on_reject="keep",
    )

    assert result.image.shape == (1, 32, 32, 3)
    assert [verdict.flagged for verdict in result.anatomy_verdicts] == [
        True,
        True,
    ]


def test_workflow_gates_without_retrying_on_a_single_attempt(gated_workflow):
    pipeline = ReviewPipeline(FLAG, "VERIFICATION: CONFIRMED")

    with pytest.raises(AnatomyReviewRejected):
        gated_workflow(
            pipeline, anatomy_review=True, anatomy_review_attempts=1
        )

    assert pipeline.seeds == [1234]


def test_stage_timings_accumulate_across_retried_attempts():
    """A retried stage must report the time it really spent, not just the last run."""
    cfg = workflow.WorkflowConfig()
    timings: dict[str, float] = {}

    for _ in range(3):
        with workflow._stage(timings, "base_sample", cfg, 32, 32):
            pass
    once: dict[str, float] = {}
    with workflow._stage(once, "base_sample", cfg, 32, 32):
        pass

    assert timings["base_sample"] > once["base_sample"]


def test_workflow_records_a_timing_for_every_review(gated_workflow):
    pipeline = ReviewPipeline(FLAG, "VERIFICATION: CONFIRMED", PASS)

    result = gated_workflow(pipeline, anatomy_review=True)

    assert result.timings["anatomy_review"] > 0
    assert "base_sample" in result.timings


def test_workflow_reports_the_retry_in_its_progress_messages(monkeypatch):
    pipeline = ReviewPipeline(FLAG, "VERIFICATION: CONFIRMED", PASS)
    messages: list[str] = []
    monkeypatch.setattr(workflow, "preflight", lambda _cfg: None)
    monkeypatch.setattr(workflow.accel, "tune_backends", lambda: None)
    monkeypatch.setattr(
        workflow,
        "_cached_pipeline",
        lambda _cfg, _plan=None: pipeline,
    )
    monkeypatch.setattr(workflow, "_conditioning_pipeline", lambda _cfg: pipeline)

    workflow.run_workflow(
        workflow.WorkflowConfig(
            prompt="A portrait.",
            seed=1234,
            width=32,
            height=32,
            loras=[],
            save=False,
            run_tiled_redraw=False,
            run_color_match=False,
            run_seedvr2=False,
            run_blend=False,
            device="cpu",
            dtype=torch.float32,
            anatomy_review=True,
            anatomy_review_head_match=False,
        ),
        progress=messages.append,
    )

    joined = "\n".join(messages)
    assert "anatomy review flagged attempt 1/3" in joined
    assert "retry 2/3" in joined
    assert "anatomy review passed on attempt 2/3" in joined


# --- head-to-body mismatch vote ------------------------------------------------

MATCH = "MATCH. Head proportionate to torso, neck joins naturally."
MISMATCH = "MISMATCH. Head is grossly oversized for the torso it sits on."
ALL_VIEWS = len(anatomy_review.HEAD_MATCH_VIEWS)


def test_parse_head_match_reads_only_the_leading_verdict():
    assert anatomy_review.parse_head_match(MISMATCH) is True
    assert anatomy_review.parse_head_match(MATCH) is False
    assert anatomy_review.parse_head_match("  mismatch, oversized head") is True


def test_parse_head_match_treats_unreadable_answers_as_a_match():
    """An unparsable view must never help build a unanimous rejection."""
    assert anatomy_review.parse_head_match("The proportions look fine.") is False
    assert anatomy_review.parse_head_match("") is False


def test_crop_view_slices_a_fractional_box():
    image = torch.zeros(1, 100, 200, 3)

    cropped = anatomy_review.crop_view(image, (0.5, 0.25, 1.0, 0.75))

    assert cropped.shape == (1, 50, 100, 3)


def test_crop_view_keeps_at_least_one_pixel():
    cropped = anatomy_review.crop_view(torch.zeros(1, 4, 4, 3), (0.0, 0.0, 0.1, 0.1))

    assert cropped.shape[1] >= 1 and cropped.shape[2] >= 1


@pytest.mark.parametrize("box", [(0.5, 0.0, 0.5, 1.0), (0.0, 0.0, 1.5, 1.0)])
def test_crop_view_rejects_an_invalid_box(box):
    with pytest.raises(ValueError, match="out of range"):
        anatomy_review.crop_view(torch.zeros(1, 4, 4, 3), box)


def test_head_mismatch_requires_every_view_to_agree():
    encoder = FakeEncoder(PASS, *([MISMATCH] * ALL_VIEWS))

    verdict = review_image(
        encoder, torch.zeros(1, 8, 8, 3), settings(head_match=True)
    )

    assert verdict.flagged is True
    assert verdict.head_mismatch is True
    assert verdict.analysis.startswith("RESULT: FLAG")
    assert "head is grossly mismatched" in verdict.analysis
    assert len(encoder.calls) == 1 + ALL_VIEWS


def test_a_single_matching_view_clears_the_render():
    encoder = FakeEncoder(PASS, MISMATCH, MATCH, MISMATCH)

    verdict = review_image(
        encoder, torch.zeros(1, 8, 8, 3), settings(head_match=True)
    )

    assert verdict.flagged is False
    assert verdict.head_mismatch is False


def test_head_match_stops_voting_at_the_first_match():
    """A MATCH makes unanimity impossible, so the remaining views are wasted work."""
    encoder = FakeEncoder(PASS, MATCH)

    verdict = review_image(
        encoder, torch.zeros(1, 8, 8, 3), settings(head_match=True)
    )

    assert verdict.flagged is False
    assert len(encoder.calls) == 2
    assert [name for name, _ in verdict.head_match_views] == [
        anatomy_review.HEAD_MATCH_VIEWS[0][0]
    ]


def test_head_match_votes_on_distinct_crops():
    encoder = FakeEncoder(PASS, *([MISMATCH] * ALL_VIEWS))

    review_image(encoder, torch.zeros(1, 64, 64, 3), settings(head_match=True))

    shapes = [tuple(call["images"][0].shape) for call in encoder.calls[1:]]
    assert len(set(shapes)) == ALL_VIEWS
    assert all(call["system_prompt"] for call in encoder.calls[1:])


def test_head_match_is_skipped_when_the_primary_gate_already_flagged():
    encoder = FakeEncoder(FLAG, "VERIFICATION: CONFIRMED")

    verdict = review_image(
        encoder, torch.zeros(1, 8, 8, 3), settings(head_match=True)
    )

    assert verdict.flagged is True
    assert verdict.head_match_views == ()
    assert len(encoder.calls) == 2


def test_head_match_can_be_disabled():
    encoder = FakeEncoder(PASS)

    verdict = review_image(
        encoder, torch.zeros(1, 8, 8, 3), settings(head_match=False)
    )

    assert verdict.flagged is False
    assert verdict.head_match_views == ()
    assert len(encoder.calls) == 1


def test_head_match_views_are_recorded_in_the_manifest():
    encoder = FakeEncoder(PASS, *([MISMATCH] * ALL_VIEWS))

    verdict = review_image(
        encoder, torch.zeros(1, 8, 8, 3), settings(head_match=True)
    )
    record = verdict.as_json()

    assert record["head_mismatch"] is True
    assert record["head_match_views"] == {
        name: "mismatch" for name, _ in anatomy_review.HEAD_MATCH_VIEWS
    }


def test_a_verdict_without_a_head_vote_omits_it_from_the_manifest():
    verdict = AnatomyVerdict(attempt=1, seed=1, flagged=False, analysis=PASS)

    assert "head_match_views" not in verdict.as_json()
    assert verdict.head_mismatch is False


def test_workflow_retries_a_head_mismatch_with_a_fresh_seed(gated_workflow):
    pipeline = ReviewPipeline(
        PASS, *([MISMATCH] * ALL_VIEWS), PASS, MATCH
    )

    result = gated_workflow(
        pipeline, anatomy_review=True, anatomy_review_head_match=True
    )

    assert pipeline.seeds == [1234, retry_seed(1234, 1)]
    assert [verdict.flagged for verdict in result.anatomy_verdicts] == [True, False]
    assert result.seed == retry_seed(1234, 1)
