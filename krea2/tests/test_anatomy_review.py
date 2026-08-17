import pytest
import torch

from krea2pipe import anatomy_review, workflow
from krea2pipe.anatomy_review import (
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
    return AnatomyReviewSettings(**overrides)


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
        monkeypatch.setattr(workflow, "_cached_pipeline", lambda _cfg: pipeline)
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
            **overrides,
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


def test_workflow_retries_a_flagged_render_with_a_fresh_seed(gated_workflow):
    pipeline = ReviewPipeline(FLAG, "VERIFICATION: CONFIRMED", PASS)

    result = gated_workflow(pipeline, anatomy_review=True)

    assert pipeline.seeds == [1234, retry_seed(1234, 1)]
    assert [verdict.flagged for verdict in result.anatomy_verdicts] == [
        True,
        False,
    ]
    assert result.seed == retry_seed(1234, 1)


def test_workflow_does_not_retry_an_unconfirmed_flag(gated_workflow):
    pipeline = ReviewPipeline(FLAG, "VERIFICATION: REJECTED")

    result = gated_workflow(pipeline, anatomy_review=True)

    assert pipeline.seeds == [1234]
    assert result.anatomy_verdicts[0].flagged is False


def test_workflow_aborts_once_every_attempt_is_confirmed_flagged(gated_workflow):
    pipeline = ReviewPipeline(
        FLAG, "VERIFICATION: CONFIRMED", FLAG, "VERIFICATION: CONFIRMED"
    )

    with pytest.raises(AnatomyReviewRejected) as raised:
        gated_workflow(
            pipeline, anatomy_review=True, anatomy_review_attempts=2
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
    monkeypatch.setattr(workflow, "_cached_pipeline", lambda _cfg: pipeline)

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
        ),
        progress=messages.append,
    )

    joined = "\n".join(messages)
    assert "anatomy review flagged attempt 1/3" in joined
    assert "retry 2/3" in joined
    assert "anatomy review passed on attempt 2/3" in joined
