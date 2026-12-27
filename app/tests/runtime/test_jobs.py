from concurrent.futures import ThreadPoolExecutor
from dataclasses import fields, replace
from io import BytesIO
import json
import threading
from types import SimpleNamespace

import pytest
import torch
from PIL import Image
from safetensors.torch import save_file
from model_fixtures import write_krea2_checkpoint, write_krea2_lora, write_model_root

from imago import batch, cli, job_requests, jobs as jobs_module, render_loops
from imago.backends.krea2_contract import bundled_asset
from imago.planning import resolve_execution_plan
from imago.comparisons import COMPARISON_STORE_VERSION, ComparisonNotFoundError
from imago.comparison_runs import ComparisonStore
from imago.identity_references import IdentityReferenceStore
from imago.limits import MAX_PROMPT_LENGTH
from imago.jobs import (
    IDLE_JOB_QUEUE_DATABASE_NAME,
    IdleJobQueue,
    JobNotCancellableError,
    JobNotFoundError,
    SUBMITTED_JOB_QUEUE_DATABASE_NAME,
    SubmittedJobQueue,
)
from imago.job_requests import (
    InvalidJobRequest,
    JobEnhancement,
    JobLora,
    JobParameters,
    JobReferences,
)
from imago.bundles import default_bundle
from imago.workflow import PipelineOutOfMemoryError
from imago.workflow_config import LoraTriggerBucket, WorkflowConfig


def test_submitted_job_queue_claims_fifo_and_records_results(tmp_path):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        first = queue.submit(" first prompt ")
        second = queue.submit("second prompt")

        assert first.prompt == "first prompt"
        assert queue.counts() == {
            "queued": 2,
            "running": 0,
            "succeeded": 0,
            "failed": 0,
        }

        claimed_first = queue.claim_next()
        assert claimed_first is not None
        assert claimed_first.job_id == first.job_id
        assert claimed_first.state == "running"
        assert claimed_first.attempts == 1
        completed = queue.complete(first.job_id, ["output/first.png"], {"sampling": 1.25, "decode": 0.5})
        assert completed.timings == {"sampling": 1.25, "decode": 0.5}
        assert queue.get(first.job_id).as_json()["result"]["timings"] == completed.timings
        assert completed.state == "succeeded"
        assert completed.result_paths == ("output/first.png",)

        claimed_second = queue.claim_next()
        assert claimed_second is not None
        assert claimed_second.job_id == second.job_id
        failed = queue.fail(second.job_id, RuntimeError("render failed"))
        assert failed.state == "failed"
        assert failed.error == "render failed"
        assert queue.claim_next() is None


def test_submitted_job_queue_validates_batches_before_enqueuing(tmp_path):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        with pytest.raises(InvalidJobRequest, match="must not be empty"):
            queue.submit_many(
                [
                    {"prompt": "valid prompt"},
                    {"prompt": "  "},
                ]
            )

        assert queue.counts() == {
            "queued": 0,
            "running": 0,
            "succeeded": 0,
            "failed": 0,
        }


def test_submitted_job_queue_only_submits_idle_work_when_no_job_is_active(
    tmp_path,
):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        idle = queue.submit_if_idle("idle prompt")
        assert idle is not None
        assert queue.submit_if_idle("must wait") is None

        running = queue.claim_next()
        assert running is not None
        assert queue.submit_if_idle("still must wait") is None
        queue.complete(running.job_id, ["idle.png"])

        next_idle = queue.submit_if_idle("next idle prompt")
        assert next_idle is not None
        assert next_idle.prompt == "next idle prompt"


def test_submitted_job_queue_rolls_back_when_batch_plan_fails(tmp_path):
    state = tmp_path / "state"
    with SubmittedJobQueue(state) as queue:
        store = ComparisonStore(state, database_path=queue.path)
        plan = {
            "schema": COMPARISON_STORE_VERSION,
            "id": "a" * 32,
            "created_at": "2026-01-01T00:00:00Z",
            "cases": [],
        }

        def reject(_jobs, connection):
            store._insert(plan, connection)
            raise OSError("comparison store is unavailable")

        with pytest.raises(OSError, match="comparison store"):
            queue.submit_many(
                [{"prompt": "first"}, {"prompt": "second"}],
                before_commit=reject,
            )

        assert queue.list_recent()[0] == []
        assert queue.has_queued() is False
        with pytest.raises(ComparisonNotFoundError):
            store.get(plan["id"])


def test_submitted_job_queue_lists_recent_jobs_with_stable_cursor(tmp_path):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        submitted = [queue.submit(f"prompt {index}") for index in range(5)]

        first, cursor = queue.list_recent(limit=2)
        queue.submit("newer prompt")
        second, final_cursor = queue.list_recent(limit=3, cursor=cursor)

        assert [job.job_id for job in first] == [
            submitted[4].job_id,
            submitted[3].job_id,
        ]
        assert cursor == submitted[3].job_id
        assert [job.job_id for job in second] == [
            submitted[2].job_id,
            submitted[1].job_id,
            submitted[0].job_id,
        ]
        assert final_cursor is None


@pytest.mark.parametrize(
    ("limit", "cursor", "message"),
    [
        (0, None, "limit must be between"),
        (201, None, "limit must be between"),
        (1, "invalid", "cursor is invalid"),
        (1, "0" * 32, "cursor no longer exists"),
    ],
)
def test_submitted_job_queue_rejects_invalid_list_pagination(
    tmp_path,
    limit,
    cursor,
    message,
):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        with pytest.raises(InvalidJobRequest, match=message):
            queue.list_recent(limit=limit, cursor=cursor)


def test_submitted_job_queue_recovers_interrupted_running_job(tmp_path):
    state = tmp_path / "state"
    with SubmittedJobQueue(state) as queue:
        submitted = queue.submit("retry me")
        claimed = queue.claim_next()
        assert claimed is not None
        assert claimed.job_id == submitted.job_id

    with SubmittedJobQueue(state) as queue:
        assert queue.recover_running() == 1
        recovered = queue.get(submitted.job_id)
        assert recovered.state == "queued"
        assert recovered.started_at is None
        claimed_again = queue.claim_next()
        assert claimed_again is not None
        assert claimed_again.job_id == submitted.job_id
        assert claimed_again.attempts == 2


def test_current_snapshotless_job_inherits_tonal_balance_default(tmp_path):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        submitted = queue.submit("current request")

    assert (
        submitted.render_config(
            WorkflowConfig(run_tonal_balance=True)
        ).run_tonal_balance
        is True
    )


def test_current_snapshotless_job_inherits_final_cleanup_default(tmp_path):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        submitted = queue.submit("current request")

    rendered = submitted.render_config(
        WorkflowConfig(run_final_cleanup=True, final_cleanup_strength=0.55)
    )
    assert rendered.run_final_cleanup is True
    assert rendered.final_cleanup_strength == 0.55


def test_submitted_job_queue_does_not_auto_migrate_legacy_filename(tmp_path):
    state = tmp_path / "state"
    with SubmittedJobQueue(state) as queue:
        submitted = queue.submit("preserve me")

    current = state / SUBMITTED_JOB_QUEUE_DATABASE_NAME
    legacy = state / "submitted-jobs.sqlite3"
    current.replace(legacy)

    with SubmittedJobQueue(state) as queue:
        assert queue.path == current
        assert queue.counts()["queued"] == 0

    assert current.exists()
    assert legacy.exists()


def test_submitted_job_queue_ignores_legacy_filename_when_current_exists(tmp_path):
    state = tmp_path / "state"
    with SubmittedJobQueue(state):
        pass

    current = state / SUBMITTED_JOB_QUEUE_DATABASE_NAME
    (state / "submitted-jobs.sqlite3").write_bytes(current.read_bytes())

    with SubmittedJobQueue(state) as queue:
        assert queue.path == current


def test_idle_job_queue_is_persisted_separately_from_submitted_jobs(tmp_path):
    state = tmp_path / "state"
    with (
        SubmittedJobQueue(state) as submitted,
        IdleJobQueue(state) as idle,
    ):
        submitted_job = submitted.submit("foreground")
        idle_job = idle.submit("background")

        assert submitted.path.name == SUBMITTED_JOB_QUEUE_DATABASE_NAME
        assert idle.path.name == IDLE_JOB_QUEUE_DATABASE_NAME
        assert submitted.path != idle.path
        assert submitted.get(submitted_job.job_id).prompt == "foreground"
        assert idle.get(idle_job.job_id).prompt == "background"
        with pytest.raises(JobNotFoundError):
            submitted.get(idle_job.job_id)
        with pytest.raises(JobNotFoundError):
            idle.get(submitted_job.job_id)


def test_submitted_job_queue_validates_and_serializes_concurrent_submissions(
    tmp_path,
):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        with pytest.raises(InvalidJobRequest, match="must not be empty"):
            queue.submit("   ")
        with pytest.raises(InvalidJobRequest, match="must be a string"):
            queue.submit(123)
        with pytest.raises(InvalidJobRequest, match="valid Unicode"):
            queue.submit("\ud800")

        with ThreadPoolExecutor(max_workers=8) as executor:
            records = list(
                executor.map(
                    queue.submit,
                    [f"prompt {index}" for index in range(24)],
                )
            )

        assert len({record.job_id for record in records}) == 24
        claimed = []
        while (job := queue.claim_next()) is not None:
            claimed.append(job)
            queue.complete(job.job_id, [f"{job.job_id}.png"])
        assert [job.sequence for job in claimed] == sorted(
            job.sequence for job in claimed
        )


def test_submitted_job_snapshots_normalized_parameters_and_output(
    tmp_path,
    monkeypatch,
):
    model_root = tmp_path / "models"
    model = model_root / "diffusion_models" / "alternate.safetensors"
    model.parent.mkdir(parents=True)
    write_krea2_checkpoint(model)
    base = WorkflowConfig(
        model_root=str(model_root),
        output_dir=str(tmp_path / "source-output"),
        job_output_dir=str(tmp_path / "job-output"),
        subdir="source/%hostname",
        seed=10,
        width=1024,
        height=1024,
    )
    monkeypatch.setattr("imago.fields.secrets.randbits", lambda _bits: 4242)
    state = tmp_path / "state"
    request = {
        "prompt": " portrait ",
        "params": {
            "seed": "random",
            "width": 1536,
            "height": 1024,
            "steps": 12,
            "model": "alternate.safetensors",
            "negative_prompt": " blurry ",
            "negative_guidance_strength": 0.4,
            "negative_guidance_steps": 8,
            "cfg": 1.0,
            "sampler": "euler",
            "scheduler": "simple",
        },
        "output": {"subdir": " campaign-42/portraits "},
    }

    with SubmittedJobQueue(state) as queue:
        submitted = queue.submit(request, base)
        payload = submitted.as_json()
        enhancement = payload["request"].pop("enhancement")
        assert enhancement["preset"] == "seedvr2-blend"
        assert enhancement["seedvr2"]["enabled"] is True
        assert enhancement["blend"]["enabled"] is True
        assert payload["request"] == {
            "prompt": "portrait",
            "params": {
                "seed": 4242,
                "width": 1536,
                "height": 1024,
                "steps": 12,
                "model": "alternate.safetensors",
                "negative_prompt": "blurry",
                "negative_guidance_strength": 0.4,
                "negative_guidance_steps": 8,
                "cfg": 1.0,
                "sampler": "euler",
                "scheduler": "simple",
            },
            "output": {"subdir": "create/campaign-42/portraits"},
        }
        assert payload["effective"]["params"]["seed"] == 4242
        assert payload["effective"]["params"]["width"] == 1536
        assert payload["effective"]["output"]["width"] == 4096
        assert payload["effective"]["output"]["height"] == 2720

    changed = replace(
        base,
        seed=999,
        steps=2,
        model_root=str(tmp_path / "new-models"),
        job_output_dir=str(tmp_path / "different-output"),
        filename="new-name",
        extension="png",
    )
    with SubmittedJobQueue(state) as queue:
        restored = queue.get(submitted.job_id)
        cfg = restored.render_config(changed)

    assert cfg.prompt == "portrait"
    assert cfg.seed == 4242
    assert (cfg.width, cfg.height, cfg.steps) == (1536, 1024, 12)
    assert cfg.dit_model_name == "alternate.safetensors"
    assert cfg.negative_prompt == "blurry"
    assert cfg.model_root == str(tmp_path / "new-models")
    assert cfg.output_dir == str(tmp_path / "different-output")
    assert cfg.subdir == "create/campaign-42/portraits"
    assert cfg.filename == "new-name"
    assert cfg.extension == "png"


def test_submitted_job_preserves_an_explicit_output_format(tmp_path):
    state = tmp_path / "state"
    base = WorkflowConfig(
        job_output_dir=str(tmp_path / "jobs"),
        extension="jpg",
    )

    with SubmittedJobQueue(state) as queue:
        submitted = queue.submit(
            {
                "prompt": "portrait",
                "output": {"subdir": "", "format": "webp"},
            },
            base,
        )
        payload = submitted.as_json()

    assert payload["request"]["output"] == {
        "subdir": "create/%month",
        "format": "webp",
    }
    assert payload["effective"]["output"]["format"] == "webp"
    assert submitted.render_config(
        replace(base, extension="png")
    ).extension == "webp"


def test_submitted_job_snapshots_durable_identity_references(tmp_path):
    state = tmp_path / "state"
    model_root = tmp_path / "models"
    reference_store = IdentityReferenceStore(state)
    subject_data = BytesIO()
    scene_data = BytesIO()
    Image.new("RGB", (800, 1_000), "navy").save(subject_data, format="PNG")
    Image.new("RGB", (1_200, 800), "gold").save(scene_data, format="PNG")
    subject = reference_store.put(subject_data.getvalue(), "image/png")
    scene = reference_store.put(scene_data.getvalue(), "image/png")
    config = WorkflowConfig(
        model_root=str(model_root),
        job_output_dir=str(tmp_path / "jobs"),
        width=1_408,
        height=1_408,
        run_tiled_redraw=False,
        loras=[("style.safetensors", 0.5)],
        edit_prompt_prefix="Keep this person recognizable",
    ).with_settings(edit_subject_boost=4.0, edit_scene_boost=2.0, edit_grounding_px=640)
    identity_lora = model_root / "loras" / bundled_asset("identity")
    identity_lora.parent.mkdir(parents=True)
    identity_lora.touch()
    text_encoder = (
        model_root / "text_encoders" / config.text_encoder_model_name
    )
    text_encoder.parent.mkdir(parents=True)
    save_file(
        {"model.visual.layer.weight": torch.zeros(1, dtype=torch.bfloat16)},
        text_encoder,
    )
    images = {"subject": [subject.reference_id], "scene": [scene.reference_id]}

    with SubmittedJobQueue(state) as queue:
        submitted = queue.submit(
            {
                "prompt": "restage this person at a night market",
                "references": {"mode": "identity", "images": images},
            },
            config,
            reference_store.resolve,
        )
        assert submitted.as_json()["request"]["references"] == {
            "mode": "identity", "images": images,
        }
        assert queue.active_reference_ids() == {
            subject.reference_id,
            scene.reference_id,
        }

    with SubmittedJobQueue(state) as queue:
        restored = queue.get(submitted.job_id)
        render = restored.render_config(config)

    assert render.reference_mode == "identity"
    assert render.reference_paths("subject") == (str(subject.path),)
    assert render.reference_paths("scene") == (str(scene.path),)
    # The identity mode fixes its sampling, drops LoRAs and adds its adapter.
    assert render.sampler_name == "euler"
    assert render.scheduler == "simple"
    assert render.loras == []
    adapters = resolve_execution_plan(render).render.foundation.static_adapters
    assert [adapter.model for adapter in adapters] == [bundled_asset("identity")]
    assert render.setting("edit_subject_boost") == 4.0
    assert render.setting("edit_scene_boost") == 2.0
    assert render.setting("edit_grounding_px") == 640
    assert render.edit_prompt_prefix == "Keep this person recognizable"
    assert render.run_tiled_redraw is False


def test_submitted_job_snapshots_durable_structure_control(
    tmp_path,
    monkeypatch,
):
    state = tmp_path / "state"
    reference_store = IdentityReferenceStore(state)
    data = BytesIO()
    Image.new("RGB", (1_200, 800), "teal").save(data, format="PNG")
    reference = reference_store.put(data.getvalue(), "image/png")
    config = WorkflowConfig(
        job_output_dir=str(tmp_path / "jobs"),
        width=1_024,
        height=1_024,
    )
    monkeypatch.setattr(
        job_requests,
        "validate_reference_models",
        lambda *_args: None,
    )
    request = {
        "mode": "structure",
        "images": {"structure": [reference.reference_id]},
        "strength": 0.85,
        "variant": "fidelity",
    }

    with SubmittedJobQueue(state) as queue:
        submitted = queue.submit(
            {
                "prompt": "turn this composition into a paper diorama",
                "references": request,
            },
            config,
            reference_store.resolve,
        )
        assert submitted.as_json()["request"]["references"] == request
        assert queue.active_reference_ids() == {
            reference.reference_id,
        }

    with SubmittedJobQueue(state) as queue:
        restored = queue.get(submitted.job_id)
        render = restored.render_config(config)
        claimed = queue.claim_next()
        assert claimed is not None
        assert queue.active_reference_ids() == {
            reference.reference_id,
        }
        queue.complete(claimed.job_id, ["output.webp"])
        assert queue.active_reference_ids() == set()

    assert render.reference_mode == "structure"
    assert render.reference_paths("structure") == (str(reference.path),)
    assert render.reference_variant == "fidelity"
    assert render.reference_strength == 0.85


def test_submitted_job_snapshots_style_references(
    tmp_path,
    monkeypatch,
):
    state = tmp_path / "state"
    reference_store = IdentityReferenceStore(state)
    references = []
    for color in ("navy", "gold"):
        data = BytesIO()
        Image.new("RGB", (800, 600), color).save(data, format="PNG")
        references.append(
            reference_store.put(data.getvalue(), "image/png")
        )
    config = WorkflowConfig(
        job_output_dir=str(tmp_path / "jobs"),
        width=1_024,
        height=1_024,
        loras=[("inherited-style.safetensors", 0.5)],
        sampler_name="er_sde",
        scheduler="beta",
    )
    monkeypatch.setattr(
        job_requests,
        "validate_reference_models",
        lambda *_args: None,
    )
    request = {
        "mode": "style",
        "images": {"style": [reference.reference_id for reference in references]},
    }

    with SubmittedJobQueue(state) as queue:
        submitted = queue.submit(
            {
                "prompt": "a quiet editorial portrait",
                "references": request,
            },
            config,
            reference_store.resolve,
        )
        assert submitted.as_json()["request"]["references"] == request
        assert queue.active_reference_ids() == {
            reference.reference_id for reference in references
        }

    with SubmittedJobQueue(state) as queue:
        restored = queue.get(submitted.job_id)
        render = restored.render_config(config)

    assert render.references == tuple(
        ("style", str(reference.path), reference.reference_id)
        for reference in references
    )
    assert render.dit_model_name == "krea2/krea2-moody-mix__v7.0-bf16.safetensors"
    assert render.loras == []
    assert render.sampler_name == "er_sde"
    assert render.scheduler == "beta"
    assert render.steps == 8
    assert render.cfg == 1


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ([], "JSON object"),
        ({"mode": "style"}, "must map roles"),
        ({"mode": "style", "images": {"style": []}}, "non-empty list"),
        ({"mode": "style", "images": {"style": ["a", "a"]}}, "unique"),
        ({"mode": "style", "images": {"style": ["a"]}, "type": "depth"}, "unknown references field"),
        ({"mode": "structure", "images": {"structure": ["a"]}, "strength": True}, "finite number"),
        ({"mode": "instruction", "images": {"source": ["a"]}, "use_source_size": 1}, "boolean"),
    ],
)
def test_references_reject_invalid_json(payload, message):
    with pytest.raises(InvalidJobRequest, match=message):
        JobReferences.from_json(payload)


@pytest.mark.parametrize(
    ("references", "message"),
    [
        ({"mode": "style", "images": {"style": ["a", "b", "c"]}}, "at most 2 'style'"),
        ({"mode": "style", "images": {"subject": ["a"]}}, "does not take 'subject' images"),
        ({"mode": "structure", "images": {"structure": ["a"]}, "strength": 2.1}, "between 0.01 and 2"),
        ({"mode": "structure", "images": {"structure": ["a"]}, "variant": "quality"}, "fast, fidelity"),
        ({"mode": "instruction", "images": {"source": ["a"]}}, "does not offer the 'instruction'"),
    ],
)
def test_references_follow_the_selected_models_declaration(tmp_path, references, message):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        with pytest.raises(InvalidJobRequest, match=message):
            queue.submit(
                {"prompt": "portrait", "references": references},
                WorkflowConfig(width=1024, height=1024),
                lambda reference_id: f"{reference_id}.png",
            )


def test_requests_reject_the_superseded_reference_blocks(tmp_path):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        with pytest.raises(InvalidJobRequest, match="identity"):
            queue.submit(
                {"prompt": "portrait", "identity": {"subject": "a"}},
                WorkflowConfig(),
                lambda reference_id: reference_id,
            )


def test_style_reference_normalizes_inherited_tiled_redraw(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(
        job_requests,
        "validate_reference_models",
        lambda *_args: None,
    )
    config = WorkflowConfig(
        run_tiled_redraw=True,
        run_color_match=True,
    )
    with SubmittedJobQueue(tmp_path / "state") as queue:
        submitted = queue.submit(
            {
                "prompt": "portrait",
                "references": {"mode": "style", "images": {"style": ["a" * 32]}},
            },
            config,
            lambda _reference_id: "style.png",
        )

    assert submitted.enhancement is not None
    assert submitted.enhancement.tiled_redraw.enabled is False
    assert submitted.enhancement.color_match.enabled is False
    render = submitted.render_config(config)
    assert render.run_tiled_redraw is False
    assert render.run_color_match is False


def test_a_reference_mode_fixes_the_finishing_it_declares(
    tmp_path,
    monkeypatch,
):
    monkeypatch.setattr(job_requests, "validate_enhancement_models", lambda _cfg: None)
    monkeypatch.setattr(job_requests, "validate_reference_models", lambda *_args: None)
    with SubmittedJobQueue(tmp_path / "state") as queue:
        submitted = queue.submit(
            {
                "prompt": "portrait",
                "references": {"mode": "style", "images": {"style": ["a" * 32]}},
                "enhancement": {"tiled_redraw": {"enabled": True}},
            },
            WorkflowConfig(),
            lambda _reference_id: "style.png",
        )

    assert submitted.enhancement.tiled_redraw.enabled is False
    assert submitted.render_config(WorkflowConfig()).run_tiled_redraw is False


def test_structure_control_defaults_to_its_first_variant():
    cfg = WorkflowConfig().with_references("structure", (("structure", "a.png", ""),))

    assert cfg.reference_variant == "fast"


def test_identity_jobs_turn_off_the_tiled_redraw_the_mode_does_not_take(tmp_path):
    state = tmp_path / "state"
    model_root = tmp_path / "models"
    reference_store = IdentityReferenceStore(state)
    data = BytesIO()
    Image.new("RGB", (800, 1_000), "navy").save(data, format="PNG")
    subject = reference_store.put(data.getvalue(), "image/png")
    config = WorkflowConfig(
        model_root=str(model_root),
        width=1_024,
        height=1_024,
        run_tiled_redraw=True,
    )
    identity_lora = model_root / "loras" / bundled_asset("identity")
    identity_lora.parent.mkdir(parents=True)
    identity_lora.touch()
    text_encoder = (
        model_root / "text_encoders" / config.text_encoder_model_name
    )
    text_encoder.parent.mkdir(parents=True)
    save_file(
        {"model.visual.layer.weight": torch.zeros(1, dtype=torch.bfloat16)},
        text_encoder,
    )

    with SubmittedJobQueue(state) as queue:
        job = queue.submit(
            {
                "prompt": "identity",
                "references": {"mode": "identity", "images": {"subject": [subject.reference_id]}},
            },
            config,
            reference_store.resolve,
        )
    # Selecting the mode applies what it fixes, as Style Reference does.
    assert job.config_snapshot["run_tiled_redraw"] is False


def test_enhancement_preset_is_normalized_and_snapshotted(tmp_path):
    base = WorkflowConfig(
        job_output_dir=str(tmp_path / "jobs"),
        run_tiled_redraw=True,
        run_color_match=True,
    )
    request = {
        "prompt": "base only",
        "enhancement": {"preset": "base-only", "revision": 1},
    }

    with SubmittedJobQueue(tmp_path / "state") as queue:
        submitted = queue.submit(request, base)
        stored = submitted.as_json()["request"]["enhancement"]
        assert stored["preset"] == "base-only"
        assert stored["tiled_redraw"]["enabled"] is False
        assert stored["seedvr2"]["enabled"] is False
        assert stored["blend"]["enabled"] is False

    changed = replace(base, run_seedvr2=True, run_blend=True)
    with SubmittedJobQueue(tmp_path / "state") as queue:
        render = queue.get(submitted.job_id).render_config(changed)

    assert render.enhancement_preset == "base-only"
    assert render.run_tiled_redraw is False
    assert render.run_color_match is False
    assert render.run_seedvr2 is False
    assert render.run_blend is False


def test_processing_type_keeps_named_stages_when_parameters_change():
    base = WorkflowConfig()
    configured = replace(base, blend_factor=0.25)
    current = JobEnhancement.from_config(configured)
    assert (current.preset, current.revision, current.blend.factor) == ("seedvr2-blend", 1, 0.25)
    changed = JobEnhancement.from_json({
        "preset": "custom",
        "blend": {"factor": 0.65, "refiner_model": None},
        "seedvr2": {"resolution": 3072},
    }, configured)
    assert (changed.preset, changed.revision) == ("seedvr2-blend", 1)
    assert changed.blend.factor == 0.65
    assert changed.blend.refiner_model is None
    assert changed.seedvr2.resolution == 3072
    restored = JobEnhancement.from_json(changed.as_json(), base)
    assert restored == changed


def test_processing_type_distinguishes_primary_stages_not_optional_color():
    base = WorkflowConfig()
    tiled = JobEnhancement.from_json({
        "preset": "tiled-redraw", "revision": 2,
        "color_match": {"enabled": False},
    }, base)
    assert (tiled.preset, tiled.revision, tiled.color_match.enabled) == ("tiled-redraw", 2, False)
    maximum = JobEnhancement.from_json({
        "preset": "tiled-redraw-seedvr2-blend", "revision": 2,
        "color_match": {"enabled": False},
    }, base)
    assert (maximum.preset, maximum.revision, maximum.color_match.enabled) == ("tiled-redraw-seedvr2-blend", 2, False)
    custom = JobEnhancement.from_json({
        "tiled_redraw": {"enabled": True}, "seedvr2": {"enabled": True},
        "blend": {"enabled": False},
    }, base)
    assert (custom.preset, custom.revision) == ("custom", None)


def test_job_can_enable_neutral_tonal_balancing():
    parameters = JobParameters.from_json({"tonal_balance": True})

    rendered = parameters.apply_recipe(
        WorkflowConfig(run_tonal_balance=False),
        "balanced portrait",
    )

    assert rendered.run_tonal_balance is True
    assert JobParameters.effective_json(rendered)["tonal_balance"] is True
    assert parameters.as_json()["tonal_balance"] is True


def test_job_can_request_a_batch_of_images_from_one_prompt():
    parameters = JobParameters.from_json({"batch_size": 6})

    rendered = parameters.apply_recipe(WorkflowConfig(), "six lighthouses")

    assert rendered.batch_size == 6
    assert parameters.as_json()["batch_size"] == 6
    # Omitted means the service's configured batch size.
    assert JobParameters.from_json({}).apply_recipe(
        WorkflowConfig(batch_size=2), "two"
    ).batch_size == 2


@pytest.mark.parametrize("value", [0, 9, True, "4"])
def test_job_batch_size_is_bounded(value):
    # The request is type-checked; the configuration's validation bounds it.
    with pytest.raises(InvalidJobRequest, match="batch.size"):
        JobParameters.from_json({"batch_size": value}).apply_recipe(WorkflowConfig(), "x")


def test_job_batch_rejects_single_image_workflows():
    with pytest.raises(InvalidJobRequest, match="batch-size=1"):
        JobParameters.from_json(
            {"batch_size": 4, "visual_relay_mode": "fast"}
        ).apply_recipe(WorkflowConfig(), "relay")


def test_job_can_select_a_decode_only_vae(tmp_path):
    model_root = tmp_path / "models"
    decoder = model_root / "vae" / "wan2.1-vae__f16.pth"
    decoder.parent.mkdir(parents=True)
    decoder.touch()
    parameters = JobParameters.from_json(
        {"decode_vae": "wan2.1-vae__f16.pth"}
    )

    rendered = parameters.apply_recipe(
        WorkflowConfig(model_root=str(model_root)),
        "sharper decode",
        validate_model=True,
    )

    assert rendered.vae_name == "qwen-image-16ch__bf16.safetensors"
    assert rendered.decode_vae_name == "wan2.1-vae__f16.pth"
    assert parameters.as_json() == {"decode_vae": "wan2.1-vae__f16.pth"}
    assert (
        JobParameters.effective_json(rendered)["decode_vae"]
        == "wan2.1-vae__f16.pth"
    )


def test_job_rejects_non_boolean_tonal_balance_setting():
    with pytest.raises(
        InvalidJobRequest,
        match="params.tonal_balance must be a boolean",
    ):
        JobParameters.from_json({"tonal_balance": 1})


def test_job_parameters_preserve_the_selected_workflow():
    parameters = JobParameters.from_json({"workflow": "fast"})

    rendered = parameters.apply_recipe(
        WorkflowConfig(loras=[], run_seedvr2=False, run_blend=False),
        "fast portrait",
    )

    assert rendered.workflow == "fast"
    assert parameters.as_json() == {"workflow": "fast"}
    assert JobParameters.effective_json(rendered)["workflow"] == "fast"
    assert JobParameters.effective_json(rendered)["steps"] == 4
    assert JobParameters.effective_json(rendered)["sampler"] == "euler"


def test_job_rejects_an_unknown_acceleration_mode():
    with pytest.raises(InvalidJobRequest, match="params.acceleration_mode must be one of"):
        JobParameters.from_json({"acceleration_mode": "fast"})


def test_job_rejects_a_workflow_the_model_does_not_offer():
    with pytest.raises(InvalidJobRequest, match="does not support workflow 'random'"):
        JobParameters(workflow="random").apply_recipe(WorkflowConfig(), "portrait")


def test_job_parameters_apply_visual_relay_settings():
    parameters = JobParameters.from_json(
        {
            "visual_relay_mode": "fidelity",
            "visual_relay_source_prefix": "Custom source.",
            "visual_relay_target_prefix": "Custom target.",
        }
    )

    rendered = parameters.apply_recipe(
        WorkflowConfig(visual_relay_mode="off"),
        "single unchanged prompt",
    )

    assert rendered.visual_relay_mode == "fidelity"
    assert rendered.visual_relay_source_prefix == "Custom source."
    assert rendered.visual_relay_target_prefix == "Custom target."
    assert parameters.as_json() == {
        "visual_relay_mode": "fidelity",
        "visual_relay_source_prefix": "Custom source.",
        "visual_relay_target_prefix": "Custom target.",
    }
    assert (
        JobParameters.effective_json(rendered)["visual_relay_mode"]
        == "fidelity"
    )
    assert (
        JobParameters.effective_json(rendered)["visual_relay_target_prefix"]
        == "Custom target."
    )


def test_job_rejects_unknown_visual_relay_mode():
    with pytest.raises(
        InvalidJobRequest,
        match="visual_relay_mode must be one of: off, fast, fidelity",
    ):
        JobParameters.from_json({"visual_relay_mode": "satirical"})


def test_job_rejects_oversized_visual_relay_prefix():
    with pytest.raises(
        InvalidJobRequest,
        match="visual_relay_target_prefix must be at most 4096 characters",
    ):
        JobParameters.from_json(
            {"visual_relay_target_prefix": "x" * 4097}
        )


def test_job_can_enable_final_cleanup_and_override_strength():
    parameters = JobParameters.from_json(
        {"final_cleanup": True, "final_cleanup_strength": 0.55}
    )

    rendered = parameters.apply_recipe(
        WorkflowConfig(run_final_cleanup=False),
        "clean portrait",
    )

    assert rendered.run_final_cleanup is True
    assert rendered.final_cleanup_strength == 0.55
    assert JobParameters.effective_json(rendered)["final_cleanup"] is True
    assert parameters.as_json()["final_cleanup_strength"] == 0.55


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ({"final_cleanup": 1}, "params.final_cleanup must be a boolean"),
        (
            {"final_cleanup_strength": 1.1},
            "final-cleanup-strength must be between 0 and 1",
        ),
    ],
)
def test_job_rejects_invalid_final_cleanup_setting(value, message):
    with pytest.raises(InvalidJobRequest, match=message):
        JobParameters.from_json(value).apply_recipe(WorkflowConfig(), "x")


def test_job_can_select_restoration_mode_and_strength():
    parameters = JobParameters.from_json(
        {
            "restoration_mode": "smart-sharpen",
            "restoration_strength": 0.65,
        }
    )

    rendered = parameters.apply_recipe(
        WorkflowConfig(),
        "restore portrait",
    )

    assert rendered.restoration_mode == "smart-sharpen"
    assert rendered.restoration_strength == 0.65
    assert JobParameters.effective_json(rendered)["restoration_mode"] == (
        "smart-sharpen"
    )
    assert parameters.as_json()["restoration_strength"] == 0.65


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (
            {"restoration_mode": "unknown"},
            "restoration-mode must be one of",
        ),
        (
            {"restoration_strength": 1.1},
            "restoration-strength must be between 0 and 1",
        ),
    ],
)
def test_job_rejects_invalid_restoration_setting(value, message):
    with pytest.raises(InvalidJobRequest, match=message):
        JobParameters.from_json(value).apply_recipe(WorkflowConfig(), "x")


def test_job_neural_restoration_override_requires_checkpoint(tmp_path):
    parameters = JobParameters.from_json(
        {"restoration_mode": "dncnn-color-blind"}
    )

    with pytest.raises(
        InvalidJobRequest,
        match="dncnn-color-blind restoration model not found",
    ):
        parameters.apply_recipe(
            WorkflowConfig(model_root=str(tmp_path)),
            "restore portrait",
            validate_model=True,
        )


def test_custom_enhancement_rejects_invalid_stage_dependencies():
    base = WorkflowConfig()
    payload = JobEnhancement.from_config(base).as_json()
    payload["seedvr2"]["enabled"] = False

    enhancement = JobEnhancement.from_json(payload, base)

    assert enhancement.preset == "custom"
    with pytest.raises(InvalidJobRequest, match="blend requires SeedVR2"):
        enhancement.apply(base, validate_resources=False)


def test_submitted_job_rejects_unsafe_identity_requests(tmp_path):
    state = tmp_path / "state"
    model_root = tmp_path / "models"
    config = WorkflowConfig(
        model_root=str(model_root),
        width=2_048,
        height=2_048,
    )
    identity_lora = model_root / "loras" / bundled_asset("identity")
    identity_lora.parent.mkdir(parents=True)
    identity_lora.touch()
    resolver = IdentityReferenceStore(state).resolve

    with SubmittedJobQueue(state) as queue:
        with pytest.raises(InvalidJobRequest, match="was not found"):
            queue.submit(
                {
                    "prompt": "identity",
                    "references": {"mode": "identity", "images": {"subject": ["0" * 32]}},
                },
                config,
                resolver,
            )

        reference_store = IdentityReferenceStore(state)
        data = BytesIO()
        Image.new("RGB", (32, 32), "navy").save(data, format="PNG")
        reference = reference_store.put(data.getvalue(), "image/png")
        with pytest.raises(InvalidJobRequest, match="2,000,000 pixels"):
            queue.submit(
                {
                    "prompt": "identity",
                    "references": {"mode": "identity", "images": {"subject": [reference.reference_id]}},
                },
                config,
                resolver,
            )


@pytest.mark.parametrize("queue_type", [SubmittedJobQueue, IdleJobQueue])
@pytest.mark.parametrize(
    "schema_version",
    [None, jobs_module.JOB_REQUEST_SCHEMA_VERSION - 1],
)
def test_persisted_jobs_reject_superseded_request_versions(
    tmp_path, queue_type, schema_version,
):
    state = tmp_path / "state"
    with queue_type(state) as queue:
        submitted = queue.submit("recorded job")
        request = json.loads(queue._db.execute(
            "SELECT request_json FROM submitted_jobs WHERE job_id = ?",
            (submitted.job_id,),
        ).fetchone()["request_json"])
        request["schema_version"] = schema_version
        with queue._db:
            queue._db.execute(
                "UPDATE submitted_jobs SET request_json = ? WHERE job_id = ?",
                (json.dumps(request), submitted.job_id),
            )
        with pytest.raises(
            job_requests.SubmittedJobSchemaError,
            match="unsupported submitted-job request schema",
        ):
            queue.get(submitted.job_id)


@pytest.mark.parametrize("field", ["backend", "program", "accepted_program", "unknown_edit_field"])
@pytest.mark.parametrize("state", ["queued", "running", "succeeded", "failed"])
def test_persisted_jobs_reject_unknown_request_fields(tmp_path, field, state):
    base = WorkflowConfig(job_output_dir=str(tmp_path / "jobs"))
    with SubmittedJobQueue(tmp_path / "state") as queue:
        submitted = queue.submit("recorded Krea2 job", base)
        request = json.loads(queue._db.execute(
            "SELECT request_json FROM submitted_jobs WHERE job_id = ?",
            (submitted.job_id,),
        ).fetchone()[0])
        request[field] = {}
        raw = json.dumps(request)
        with queue._db:
            queue._db.execute(
                "UPDATE submitted_jobs SET request_json = ?, state = ? WHERE job_id = ?",
                (raw, state, submitted.job_id),
            )
        with pytest.raises(
            job_requests.SubmittedJobSchemaError,
            match=f"unknown submitted-job request field: {field}",
        ):
            queue.get(submitted.job_id)
        assert queue._db.execute(
            "SELECT request_json, state FROM submitted_jobs WHERE job_id = ?",
            (submitted.job_id,),
        ).fetchone()[:] == (raw, state)
        assert queue._db.execute("PRAGMA user_version").fetchone()[0] == 2


def test_queue_reinitializes_an_empty_store_but_rejects_old_jobs(tmp_path):
    base = WorkflowConfig(job_output_dir=str(tmp_path / "jobs"))
    with SubmittedJobQueue(tmp_path / "state") as queue:
        assert queue._db.execute("PRAGMA user_version").fetchone()[0] == SubmittedJobQueue._SCHEMA_VERSION
        with queue._db:
            queue._db.execute("PRAGMA user_version=1")
    with SubmittedJobQueue(tmp_path / "state") as queue:
        assert queue._db.execute("PRAGMA user_version").fetchone()[0] == SubmittedJobQueue._SCHEMA_VERSION
        queue.submit("a queued job", base)
        with queue._db:
            queue._db.execute("PRAGMA user_version=1")
    with pytest.raises(job_requests.SubmittedJobSchemaError, match="unsupported submitted-job schema 1"):
        SubmittedJobQueue(tmp_path / "state").__enter__()


@pytest.mark.parametrize("value", [None, False, [], {}, 0])
def test_snapshot_rejects_unknown_fields_even_with_neutral_values(tmp_path, value):
    base = WorkflowConfig(job_output_dir=str(tmp_path / "jobs"))
    with SubmittedJobQueue(tmp_path / "state") as queue:
        submitted = queue.submit("Krea2 snapshot", base)
        snapshot = dict(submitted.config_snapshot)
        snapshot["unsupported_setting"] = value
        with pytest.raises(
            job_requests.SubmittedJobSchemaError,
            match="unknown submitted-job config field: unsupported_setting",
        ):
            replace(submitted, config_snapshot=snapshot).render_config(base)


@pytest.mark.parametrize("payload", [None, [], "invalid"])
def test_persisted_request_must_be_an_object(tmp_path, payload):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        submitted = queue.submit("Krea2 job")
        with queue._db:
            queue._db.execute(
                "UPDATE submitted_jobs SET request_json = ? WHERE job_id = ?",
                (json.dumps(payload), submitted.job_id),
            )
        with pytest.raises(
            job_requests.SubmittedJobSchemaError,
            match="invalid submitted-job request",
        ):
            queue.get(submitted.job_id)


def test_submitted_job_snapshot_excludes_mcp_service_settings(tmp_path):
    base = WorkflowConfig(
        job_output_dir=str(tmp_path / "jobs"),
        mcp_enabled=True,
        mcp_port=8791,
    )
    with SubmittedJobQueue(tmp_path / "state") as queue:
        submitted = queue.submit("service-neutral snapshot", base)

    assert submitted.config_snapshot is not None
    assert not {
        "mcp_enabled",
        "mcp_host",
        "mcp_port",
    } & submitted.config_snapshot.keys()
    assert submitted.render_config(base).mcp_port == 8790


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        (
            {"prompt": "ok", "params": {"width": 1024}},
            "width and params.height",
        ),
        (
            {
                "prompt": "ok",
                "params": {"width": 4104, "height": 1024},
            },
            "must be at most 4096px",
        ),
        (
            {"prompt": "ok", "params": {"steps": 101}},
            "between 1 and 100",
        ),
        (
            {"prompt": "ok", "params": {"model": "../model.safetensors"}},
            "model ID",
        ),
        (
            {"prompt": "ok", "params": {"unknown": 1}},
            "unknown job parameter",
        ),
        (
            {"prompt": "ok", "output": {"subdir": "../escape"}},
            "must not contain",
        ),
        (
            {"prompt": "ok", "output": {"subdir": ".hidden"}},
            "hidden path components",
        ),
        (
            {"prompt": "ok", "output": {"subdir": "compare/manual"}},
            "is reserved",
        ),
        (
            {"prompt": "ok", "output": {"subdir": "workflows"}},
            "is reserved",
        ),
        (
            {"prompt": "ok", "output": {"path": "elsewhere"}},
            "unknown output field",
        ),
        (
            {"prompt": "ok", "output": {"format": "gif"}},
            "output.format must be one of: png, jpg, webp, jpeg",
        ),
    ],
)
def test_submitted_job_rejects_unsafe_or_invalid_overrides(
    tmp_path,
    payload,
    message,
):
    cfg = WorkflowConfig(
        model_root=str(tmp_path / "models"),
        job_output_dir=str(tmp_path / "jobs"),
    )
    with SubmittedJobQueue(tmp_path / "state") as queue:
        with pytest.raises(InvalidJobRequest, match=message):
            queue.submit(payload, cfg)


def test_submitted_job_rejects_missing_model_override(tmp_path):
    model_root = tmp_path / "models"
    model_root.mkdir()
    cfg = WorkflowConfig(
        model_root=str(model_root),
        job_output_dir=str(tmp_path / "jobs"),
    )
    with SubmittedJobQueue(tmp_path / "state") as queue:
        with pytest.raises(InvalidJobRequest, match="not found"):
            queue.submit(
                {
                    "prompt": "ok",
                    "params": {"model": "missing.safetensors"},
                },
                cfg,
            )


def test_submitted_job_worker_applies_persisted_render_config(
    tmp_path,
    monkeypatch,
):
    base = WorkflowConfig(
        output_dir=str(tmp_path / "source"),
        job_output_dir=str(tmp_path / "jobs"),
        seed=1,
    )
    observed = []
    with SubmittedJobQueue(tmp_path / "state") as queue:
        submitted = queue.submit(
            {
                "prompt": "custom render",
                "params": {
                    "seed": 123,
                    "width": 1024,
                    "height": 768,
                    "steps": 11,
                },
                "output": {"subdir": "client-a"},
            },
            base,
        )
        monkeypatch.setattr(
            render_loops, "render",
            lambda cfg, _runtime=None: (
                observed.append(cfg)
                or SimpleNamespace(output_future=None, timings={}, paths=["job.png"])
            ),
        )

        assert render_loops._render_next_submitted(base, queue)
        assert queue.get(submitted.job_id).state == "succeeded"

    assert len(observed) == 1
    cfg = observed[0]
    assert (cfg.seed, cfg.width, cfg.height, cfg.steps) == (
        123,
        1024,
        768,
        11,
    )
    assert cfg.output_dir == str(tmp_path / "jobs")
    assert cfg.subdir == "create/client-a"


def test_submitted_worker_finishes_active_job_before_shutdown(tmp_path, monkeypatch):
    base = WorkflowConfig(
        output_dir=str(tmp_path / "source"),
        job_output_dir=str(tmp_path / "jobs"),
    )
    stop_event = threading.Event()
    rendered: list[str] = []

    with SubmittedJobQueue(tmp_path / "state") as queue:
        first = queue.submit("first prompt")
        second = queue.submit("second prompt")

        def render(cfg, _runtime=None):
            rendered.append(cfg.prompt)
            stop_event.set()
            return SimpleNamespace(output_future=None, timings={}, paths=["completed.png"])

        monkeypatch.setattr(render_loops, "render", render)

        assert render_loops._render_next_submitted(
            base,
            queue,
            stop_event=stop_event,
        )
        assert queue.get(first.job_id).state == "succeeded"
        assert queue.get(second.job_id).state == "queued"
        assert not render_loops._render_next_submitted(
            base,
            queue,
            stop_event=stop_event,
        )

    assert rendered == ["first prompt"]


def test_idle_scheduler_queues_one_reproducible_job_at_a_time(
    tmp_path,
    monkeypatch,
):
    class Generator:
        def __init__(self):
            self.random = SimpleNamespace(getrandbits=lambda _bits: 123)
            self.index = 0

        def generate(self, count):
            assert count == 1
            self.index += 1
            yield f"idle prompt {self.index}"

    generator = Generator()
    monkeypatch.setattr(
        render_loops, "load_bundled_generator",
        lambda seed: generator if seed == 7 else None,
    )
    idle_output = tmp_path / "idle-output"
    scheduler = render_loops.IdleJobScheduler(7, tmp_path / "state", idle_output)
    base = WorkflowConfig(
        output_dir=str(tmp_path / "source"),
        job_output_dir=str(tmp_path / "jobs"),
    )

    with (
        IdleJobQueue(tmp_path / "state") as queue,
        SubmittedJobQueue(tmp_path / "state") as submitted,
    ):
        assert scheduler.submit_next(base, queue)
        assert not scheduler.submit_next(base, queue)

        queued = queue.list_recent(limit=1)[0][0]
        assert queued.prompt == "idle prompt 1"
        assert queued.parameters.seed == 123
        assert queued.output_subdir == ""
        rendered = []
        runtime = cli.RuntimeStatus("source")
        render_loops.update_idle_status(queue, runtime)

        def render_idle(render_cfg, _runtime=None):
            rendered.append(render_cfg)
            assert runtime.snapshot()["idle_queue"]["queued"] == 0
            assert runtime.snapshot()["idle_queue"]["running"] == 1
            return SimpleNamespace(output_future=None, timings={}, paths=["idle.png"])

        monkeypatch.setattr(
            render_loops, "render",
            render_idle,
        )
        assert render_loops._render_next_idle(
            base,
            queue,
            idle_output,
            submitted,
            runtime,
        )
        assert rendered[0].output_dir == str(idle_output)

        assert scheduler.submit_next(base, queue)
        next_job = queue.claim_next()
        assert next_job is not None
        assert next_job.prompt == "idle prompt 2"


def test_idle_scheduler_backs_off_after_a_failed_job(tmp_path, monkeypatch):
    class Generator:
        random = SimpleNamespace(getrandbits=lambda _bits: 123)

        @staticmethod
        def generate(_count):
            yield "idle prompt"

    clock = [0.0]
    monkeypatch.setattr(render_loops, "load_bundled_generator", lambda _seed: Generator())
    monkeypatch.setattr(render_loops.time, "time", lambda: clock[0])
    monkeypatch.setattr(render_loops.time, "time_ns", lambda: int(clock[0] * 1_000_000_000))
    scheduler = render_loops.IdleJobScheduler(
        7,
        tmp_path / "state",
        tmp_path / "idle-output",
    )
    base = WorkflowConfig(
        output_dir=str(tmp_path / "source"),
        job_output_dir=str(tmp_path / "jobs"),
    )

    with IdleJobQueue(tmp_path / "state") as queue:
        assert scheduler.submit_next(base, queue)
        failed = queue.claim_next()
        assert failed is not None
        queue.fail(failed.job_id, "render failed")

        assert not scheduler.submit_next(base, queue)
        clock[0] = render_loops.IDLE_FAILURE_RETRY_SECONDS - 1
        assert not scheduler.submit_next(base, queue)
        clock[0] = render_loops.IDLE_FAILURE_RETRY_SECONDS
        assert scheduler.submit_next(base, queue)


def test_idle_scheduler_backs_off_when_its_request_is_rejected(tmp_path, monkeypatch):
    class Generator:
        random = SimpleNamespace(getrandbits=lambda _bits: 123)

        @staticmethod
        def generate(_count):
            yield "idle prompt"

    def reject(*_args, **_kwargs):
        raise InvalidJobRequest("params.loras entry requires exactly one trigger")

    clock = [0.0]
    monkeypatch.setattr(render_loops, "load_bundled_generator", lambda _seed: Generator())
    monkeypatch.setattr(render_loops.time, "time", lambda: clock[0])
    scheduler = render_loops.IdleJobScheduler(7, tmp_path / "state", tmp_path / "idle-output")
    base = WorkflowConfig(output_dir=str(tmp_path / "source"), job_output_dir=str(tmp_path / "jobs"))

    with IdleJobQueue(tmp_path / "state") as queue:
        monkeypatch.setattr(queue, "submit_if_idle", reject)
        assert not scheduler.submit_next(base, queue)
        monkeypatch.undo()
        monkeypatch.setattr(render_loops, "load_bundled_generator", lambda _seed: Generator())
        monkeypatch.setattr(render_loops.time, "time", lambda: clock[0])
        clock[0] = render_loops.IDLE_FAILURE_RETRY_SECONDS - 1
        assert not scheduler.submit_next(base, queue)
        clock[0] = render_loops.IDLE_FAILURE_RETRY_SECONDS
        assert scheduler.submit_next(base, queue)


def test_idle_scheduler_restores_failure_backoff_after_restart(
    tmp_path,
    monkeypatch,
):
    class Generator:
        random = SimpleNamespace(getrandbits=lambda _bits: 123)

        @staticmethod
        def generate(_count):
            yield "idle prompt"

    clock = [1_000.0]
    monkeypatch.setattr(render_loops, "load_bundled_generator", lambda _seed: Generator())
    monkeypatch.setattr(render_loops.time, "time", lambda: clock[0])
    monkeypatch.setattr(render_loops.time, "time_ns", lambda: int(clock[0] * 1_000_000_000))
    state = tmp_path / "state"
    base = WorkflowConfig(
        output_dir=str(tmp_path / "source"),
        job_output_dir=str(tmp_path / "jobs"),
    )

    idle_output = tmp_path / "idle-output"
    with IdleJobQueue(state) as queue:
        first_scheduler = render_loops.IdleJobScheduler(7, state, idle_output)
        assert first_scheduler.submit_next(base, queue)
        failed = queue.claim_next()
        assert failed is not None
        queue.fail(failed.job_id, "render failed")

        restarted = render_loops.IdleJobScheduler(7, state, idle_output)
        assert not restarted.submit_next(base, queue)
        clock[0] += render_loops.IDLE_FAILURE_RETRY_SECONDS - 1
        restarted_again = render_loops.IdleJobScheduler(7, state, idle_output)
        assert not restarted_again.submit_next(base, queue)
        clock[0] += 1
        assert restarted_again.submit_next(base, queue)


def test_idle_scheduler_preserves_cancel_backoff_across_restart(
    tmp_path,
    monkeypatch,
):
    class Generator:
        random = SimpleNamespace(getrandbits=lambda _bits: 123)

        @staticmethod
        def generate(_count):
            yield "idle prompt"

    clock = [1_000.0]
    monkeypatch.setattr(render_loops, "load_bundled_generator", lambda _seed: Generator())
    monkeypatch.setattr(render_loops.time, "time", lambda: clock[0])
    monkeypatch.setattr(render_loops.time, "time_ns", lambda: int(clock[0] * 1_000_000_000))
    state = tmp_path / "state"
    base = WorkflowConfig(
        output_dir=str(tmp_path / "source"),
        job_output_dir=str(tmp_path / "jobs"),
    )

    idle_output = tmp_path / "idle-output"
    with IdleJobQueue(state) as queue:
        scheduler = render_loops.IdleJobScheduler(7, state, idle_output)
        assert scheduler.submit_next(base, queue)
        first = queue.claim_next()
        assert first is not None
        queue.complete(first.job_id, ["first.png"])
        assert scheduler.submit_next(base, queue)
        second = queue.list_recent(limit=1)[0][0]
        queue.cancel(second.job_id)

        restarted = render_loops.IdleJobScheduler(7, state, idle_output)
        assert not restarted.submit_next(base, queue)
        clock[0] += render_loops.IDLE_CANCEL_RETRY_SECONDS - 1
        restarted_again = render_loops.IdleJobScheduler(7, state, idle_output)
        assert not restarted_again.submit_next(base, queue)
        clock[0] += 1
        assert restarted_again.submit_next(base, queue)


def test_idle_scheduler_adopts_recovered_job_before_render(
    tmp_path,
    monkeypatch,
):
    class Generator:
        random = SimpleNamespace(getrandbits=lambda _bits: 123)

        @staticmethod
        def generate(_count):
            yield "idle prompt"

    clock = [1_000.0]
    monkeypatch.setattr(render_loops, "load_bundled_generator", lambda _seed: Generator())
    monkeypatch.setattr(render_loops.time, "time", lambda: clock[0])
    monkeypatch.setattr(render_loops.time, "time_ns", lambda: int(clock[0] * 1_000_000_000))
    state = tmp_path / "state"
    base = WorkflowConfig(
        output_dir=str(tmp_path / "source"),
        job_output_dir=str(tmp_path / "jobs"),
    )

    with IdleJobQueue(state) as queue:
        scheduler = render_loops.IdleJobScheduler(7, state, tmp_path / "idle-output")
        assert scheduler.submit_next(base, queue)
        recovered = queue.list_recent(limit=1)[0][0]
        (state / render_loops.IDLE_STATE_FILE).write_text(
            json.dumps(
                {
                    "schema": 2,
                    "queue_database": IDLE_JOB_QUEUE_DATABASE_NAME,
                    "last_job_id": "f" * 32,
                    "last_job_sequence": recovered.sequence + 1,
                    "terminal_job_id": None,
                    "consecutive_failures": 0,
                    "next_eligible_at": 0,
                }
            )
        )

        restarted = render_loops.IdleJobScheduler(7, state, tmp_path / "idle-output")
        restarted.adopt_existing(queue)
        claimed = queue.claim_next()
        assert claimed is not None
        queue.complete(claimed.job_id, ["recovered.png"])

        assert restarted.submit_next(base, queue)


def test_idle_scheduler_adopts_a_newer_job_after_submission_crash(
    tmp_path,
    monkeypatch,
):
    class Generator:
        random = SimpleNamespace(getrandbits=lambda _bits: 123)

        @staticmethod
        def generate(_count):
            yield "idle prompt"

    clock = [1_000.0]
    monkeypatch.setattr(render_loops, "load_bundled_generator", lambda _seed: Generator())
    monkeypatch.setattr(render_loops.time, "time", lambda: clock[0])
    monkeypatch.setattr(render_loops.time, "time_ns", lambda: int(clock[0] * 1_000_000_000))
    state = tmp_path / "state"
    base = WorkflowConfig(
        output_dir=str(tmp_path / "source"),
        job_output_dir=str(tmp_path / "jobs"),
    )

    idle_output = tmp_path / "idle-output"
    with IdleJobQueue(state) as queue:
        scheduler = render_loops.IdleJobScheduler(7, state, idle_output)
        assert scheduler.submit_next(base, queue)
        cancelled = queue.list_recent(limit=1)[0][0]
        queue.cancel(cancelled.job_id)
        assert not scheduler.submit_next(base, queue)

        clock[0] += render_loops.IDLE_CANCEL_RETRY_SECONDS
        replacement = queue.submit_if_idle(
            {
                "prompt": "replacement idle prompt",
                "output": {"subdir": ""},
            },
            replace(base, job_output_dir=str(idle_output)),
        )
        assert replacement is not None
        claimed = queue.claim_next()
        assert claimed is not None
        queue.fail(claimed.job_id, "replacement failed")

        restarted = render_loops.IdleJobScheduler(7, state, idle_output)
        assert not restarted.submit_next(base, queue)
        assert restarted._last_job_id == replacement.job_id
        assert restarted._last_job_sequence == replacement.sequence


def test_submitted_jobs_run_before_queued_idle_jobs(tmp_path, monkeypatch):
    cfg = WorkflowConfig(state_dir=str(tmp_path / "state"))
    runtime = cli.RuntimeStatus("source")
    stop_event = threading.Event()
    rendered = []

    with (
        SubmittedJobQueue(cfg.state_dir) as submitted,
        IdleJobQueue(cfg.state_dir) as idle,
    ):
        submitted.submit("foreground prompt")
        idle.submit("idle prompt")

        def render(render_cfg, _runtime=None):
            rendered.append(render_cfg.prompt)
            if len(rendered) == 2:
                stop_event.set()
            return SimpleNamespace(output_future=None, timings={}, paths=[f"{len(rendered)}.png"])

        monkeypatch.setattr(render_loops, "render", render)
        render_loops.run_submitted_idle(
            cfg,
            submitted,
            runtime,
            stop_event,
            idle_scheduler=SimpleNamespace(
                output_dir=str(tmp_path / "idle-output"),
                submit_next=lambda *_args: False,
            ),
            idle_queue=idle,
        )

    assert rendered == ["foreground prompt", "idle prompt"]


def test_submitted_job_waits_for_active_idle_render_then_runs_next(
    tmp_path,
    monkeypatch,
):
    cfg = WorkflowConfig(state_dir=str(tmp_path / "state"))
    runtime = cli.RuntimeStatus("source")
    stop_event = threading.Event()
    rendered = []

    with (
        SubmittedJobQueue(cfg.state_dir) as submitted,
        IdleJobQueue(cfg.state_dir) as idle,
    ):
        idle.submit("active idle prompt")

        def render(render_cfg, _runtime=None):
            rendered.append(render_cfg.prompt)
            if render_cfg.prompt == "active idle prompt":
                submitted.submit("new foreground prompt")
            else:
                stop_event.set()
            return SimpleNamespace(output_future=None, timings={}, paths=[f"{len(rendered)}.png"])

        monkeypatch.setattr(render_loops, "render", render)
        render_loops.run_submitted_idle(
            cfg,
            submitted,
            runtime,
            stop_event,
            idle_scheduler=SimpleNamespace(
                output_dir=str(tmp_path / "idle-output"),
                submit_next=lambda *_args: False,
            ),
            idle_queue=idle,
        )

    assert rendered == ["active idle prompt", "new foreground prompt"]


def test_foreground_submission_wins_the_idle_claim_race(
    tmp_path,
    monkeypatch,
):
    cfg = WorkflowConfig(state_dir=str(tmp_path / "state"))
    runtime = cli.RuntimeStatus("source")
    stop_event = threading.Event()
    rendered = []

    with (
        SubmittedJobQueue(cfg.state_dir) as submitted,
        IdleJobQueue(cfg.state_dir) as idle,
    ):
        idle.submit("idle prompt")
        original_has_queued = submitted.has_queued
        checks = 0

        def submit_between_checks():
            nonlocal checks
            checks += 1
            queued = original_has_queued()
            if checks == 1 and not queued:
                submitted.submit("racing foreground prompt")
            return queued

        monkeypatch.setattr(submitted, "has_queued", submit_between_checks)

        def render(render_cfg, _runtime=None):
            rendered.append(render_cfg.prompt)
            if len(rendered) == 2:
                stop_event.set()
            return SimpleNamespace(output_future=None, timings={}, paths=[f"{len(rendered)}.png"])

        monkeypatch.setattr(render_loops, "render", render)
        render_loops.run_submitted_idle(
            cfg,
            submitted,
            runtime,
            stop_event,
            idle_scheduler=SimpleNamespace(
                output_dir=str(tmp_path / "idle-output"),
                submit_next=lambda *_args: False,
            ),
            idle_queue=idle,
        )

    assert rendered == ["racing foreground prompt", "idle prompt"]


def test_foreground_commit_and_availability_signal_are_atomic_for_idle_claims(
    tmp_path,
    monkeypatch,
):
    class BlockingAvailability:
        def __init__(self):
            self.commit_reached = threading.Event()
            self.release = threading.Event()
            self.available = False

        def set(self):
            self.commit_reached.set()
            assert self.release.wait(2)
            self.available = True

        def clear(self):
            self.available = False

        def is_set(self):
            return self.available

    cfg = WorkflowConfig(state_dir=str(tmp_path / "state"))
    availability = BlockingAvailability()
    guard_checked = threading.Event()
    idle_result = []

    with (
        SubmittedJobQueue(cfg.state_dir) as submitted,
        IdleJobQueue(cfg.state_dir) as idle,
    ):
        idle.submit("idle prompt")
        submitted._available = availability
        original_has_queued = submitted.has_queued

        def has_queued():
            guard_checked.set()
            return original_has_queued()

        monkeypatch.setattr(submitted, "has_queued", has_queued)
        submit_thread = threading.Thread(
            target=lambda: submitted.submit("foreground prompt"),
        )
        submit_thread.start()
        assert availability.commit_reached.wait(2)

        idle_thread = threading.Thread(
            target=lambda: idle_result.append(
                render_loops._render_next_idle(
                    cfg,
                    idle,
                    tmp_path / "idle-output",
                    submitted,
                )
            ),
        )
        idle_thread.start()
        assert not guard_checked.wait(0.25)

        availability.release.set()
        submit_thread.join(2)
        idle_thread.join(2)

        assert not submit_thread.is_alive()
        assert not idle_thread.is_alive()
        assert guard_checked.is_set()
        assert idle_result == [False]
        assert submitted.has_queued()
        assert idle.has_queued()


def test_submitted_job_wakes_source_waiter(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    watcher = batch.SourceWatcher(source)

    with SubmittedJobQueue(tmp_path / "state") as queue:
        queue.set_wake_callback(watcher.wake)
        queue.submit("wake up")

        assert watcher.wait(0.5) == set()


def test_submitted_job_runs_after_current_source_before_remaining_work(
    tmp_path,
    monkeypatch,
):
    class StopFallback(Exception):
        pass

    class SourceQueue:
        def reconcile(self, _should_stop=None):
            return 0

    events = []
    submitted_during_render = False
    cfg = WorkflowConfig(state_dir=str(tmp_path / "state"))

    with SubmittedJobQueue(cfg.state_dir) as submitted:
        def render_pending(*_args, **_kwargs):
            nonlocal submitted_during_render
            if submitted_during_render:
                events.append("next source")
                raise StopFallback
            events.append("current source")
            submitted.submit("urgent prompt")
            submitted_during_render = True
            return 1

        def render(render_cfg, _runtime=None):
            events.append(render_cfg.prompt)
            return SimpleNamespace(output_future=None, timings={}, paths=["submitted.png"])

        monkeypatch.setattr(render_loops, "_render_pending", render_pending)
        monkeypatch.setattr(render_loops, "render", render)

        with pytest.raises(StopFallback):
            render_loops._run_reconciliation_fallback(
                cfg,
                SourceQueue(),
                10,
                submitted_jobs=submitted,
            )

    assert events == ["current source", "urgent prompt", "next source"]


def test_source_fallback_only_schedules_idle_work_after_source_is_empty(
    tmp_path,
    monkeypatch,
):
    class IdleScheduled(Exception):
        pass

    class SourceQueue:
        def reconcile(self, _should_stop=None):
            return 0

        def next_retry_delay(self):
            return None

    class IdleScheduler:
        output_dir = "idle-output"

        def submit_next(self, _cfg, _submitted):
            events.append("idle")
            raise IdleScheduled

    events = []
    cfg = WorkflowConfig(state_dir=str(tmp_path / "state"))
    render_results = iter((1, 0))

    def render_pending(*_args, **_kwargs):
        result = next(render_results)
        events.append(f"source:{result}")
        return result

    monkeypatch.setattr(render_loops, "_render_pending", render_pending)
    monkeypatch.setattr(render_loops.time, "monotonic", lambda: 0.0)

    with (
        SubmittedJobQueue(cfg.state_dir) as submitted,
        IdleJobQueue(cfg.state_dir) as idle_queue,
    ):
        with pytest.raises(IdleScheduled):
            render_loops._run_reconciliation_fallback(
                cfg,
                SourceQueue(),
                10,
                submitted_jobs=submitted,
                idle_scheduler=IdleScheduler(),
                idle_queue=idle_queue,
            )

    assert events == ["source:1", "source:0", "idle"]


def test_source_watcher_reconciles_before_scheduling_more_idle_work(
    tmp_path,
    monkeypatch,
):
    class Reconciled(Exception):
        pass

    class SourceQueue:
        reconciliations = 0

        def reconcile(self, _should_stop=None):
            self.reconciliations += 1
            events.append("reconcile")
            if self.reconciliations == 2:
                raise Reconciled
            return 0

        def counts(self):
            return 0, 0, 0

        def next_retry_delay(self):
            return None

    class Watcher:
        def __init__(self, _source_spec):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_exc):
            pass

        @staticmethod
        def wake():
            pass

        def wait(self, _timeout):
            events.append("poll")
            return set()

    class IdleScheduler:
        output_dir = "idle-output"

        def submit_next(self, _cfg, _submitted):
            events.append("idle")
            return True

    events = []
    clock = iter((0.0, 11.0))
    cfg = WorkflowConfig(state_dir=str(tmp_path / "state"))
    queue = SourceQueue()
    monkeypatch.setattr(cli.batch, "SourceWatcher", Watcher)
    monkeypatch.setattr(
        render_loops, "_render_pending",
        lambda *_args, **_kwargs: events.append("source:0") or 0,
    )
    monkeypatch.setattr(render_loops.time, "monotonic", lambda: next(clock))

    with (
        SubmittedJobQueue(cfg.state_dir) as submitted,
        IdleJobQueue(cfg.state_dir) as idle_queue,
    ):
        with pytest.raises(Reconciled):
            render_loops.run_source_queue(
                cfg,
                SimpleNamespace(),
                10,
                submitted_jobs=submitted,
                prepared_queue=queue,
                idle_scheduler=IdleScheduler(),
                idle_queue=idle_queue,
            )

    assert events == ["reconcile", "source:0", "poll", "reconcile"]


def test_source_reconciliation_yields_to_submitted_job(
    tmp_path,
    monkeypatch,
):
    events = []
    reconciliations = 0
    cfg = WorkflowConfig(state_dir=str(tmp_path / "state"))

    with SubmittedJobQueue(cfg.state_dir) as submitted:
        class SourceQueue:
            def reconcile(self, should_stop):
                nonlocal reconciliations
                reconciliations += 1
                events.append("reconcile")
                if reconciliations == 1:
                    submitted.submit("urgent prompt")
                    assert should_stop()
                    return None
                return 0

        monkeypatch.setattr(
            render_loops, "render",
            lambda render_cfg, _runtime=None: (
                events.append(render_cfg.prompt)
                or SimpleNamespace(output_future=None, timings={}, paths=["submitted.png"])
            ),
        )

        render_loops._reconcile_source_with_priority(
            cfg,
            SourceQueue(),
            submitted,
            None,
        )

    assert events == ["reconcile", "urgent prompt", "reconcile"]


def test_submitted_job_runs_after_current_theme_before_next_theme(
    tmp_path,
    monkeypatch,
):
    cfg = WorkflowConfig(
        state_dir=str(tmp_path / "state"),
        seed=100,
    )
    events = []

    with SubmittedJobQueue(cfg.state_dir) as submitted:
        monkeypatch.setattr(
            render_loops, "expand_theme",
            lambda _cfg, _theme, seed: f"theme {seed}",
        )

        def render(render_cfg, _runtime=None):
            events.append(render_cfg.prompt)
            if render_cfg.prompt == "theme 100":
                submitted.submit("urgent prompt")
            return SimpleNamespace(output_future=None, timings={}, paths=[f"{render_cfg.prompt}.png"])

        monkeypatch.setattr(render_loops, "render", render)

        assert render_loops.render_theme(
            cfg,
            "portraits",
            2,
            submitted_jobs=submitted,
        ) == 2

    assert events == ["theme 100", "urgent prompt", "theme 101"]


def test_submitted_theme_job_uses_service_seeds_not_resumed_theme_seeds(
    tmp_path,
    monkeypatch,
):
    state = str(tmp_path / "state")
    initial = WorkflowConfig(state_dir=state, seed=100)
    monkeypatch.setattr(
        render_loops, "expand_theme",
        lambda _cfg, _theme, seed: f"theme {seed}",
    )
    monkeypatch.setattr(
        render_loops, "render",
        lambda _cfg, _runtime=None: SimpleNamespace(output_future=None, timings={}, paths=["theme.png"]),
    )
    assert render_loops.render_theme(initial, "portraits", 1) == 1

    observed = []
    resumed = WorkflowConfig(state_dir=state, seed=999)
    with SubmittedJobQueue(state) as submitted:
        submitted.submit("urgent prompt")
        monkeypatch.setattr(
            render_loops, "render",
            lambda render_cfg, _runtime=None: (
                observed.append((render_cfg.prompt, render_cfg.seed))
                or SimpleNamespace(output_future=None, timings={}, paths=["image.png"])
            ),
        )

        assert render_loops.render_theme(
            resumed,
            "portraits",
            2,
            submitted_jobs=submitted,
        ) == 1

    assert observed == [("urgent prompt", 999), ("theme 101", 101)]


def test_theme_switches_to_a_new_live_recipe_seed_sequence(
    tmp_path,
    monkeypatch,
):
    state = str(tmp_path / "state")
    cfg = WorkflowConfig(
        state_dir=state,
        seed=100,
        tiled_redraw_seed=200,
    )
    cfg.seedvr2 = replace(cfg.seedvr2, seed=300)
    cfg._generation_recipe_revision = "recipe-a\0revision-1"
    observed = []

    monkeypatch.setattr(
        render_loops, "expand_theme",
        lambda _cfg, _theme, seed: f"theme {seed}",
    )

    with SubmittedJobQueue(state) as submitted:
        submitted.submit("urgent prompt", cfg)

        def render(render_cfg, _runtime=None):
            observed.append(
                (
                    render_cfg.prompt,
                    render_cfg.seed,
                    render_cfg.tiled_redraw_seed,
                    render_cfg.seedvr2.seed,
                )
            )
            if render_cfg.prompt == "urgent prompt":
                cfg.seed = 500
                cfg.tiled_redraw_seed = 600
                cfg.seedvr2 = replace(cfg.seedvr2, seed=700)
                cfg._generation_recipe_revision = "recipe-b\0revision-1"
            return SimpleNamespace(output_future=None, timings={}, paths=["image.png"])

        monkeypatch.setattr(render_loops, "render", render)

        assert render_loops.render_theme(
            cfg,
            "portraits",
            1,
            submitted_jobs=submitted,
        ) == 1

    assert observed == [
        ("urgent prompt", 100, 200, 300),
        ("theme 500", 500, 600, 700),
    ]


def test_theme_does_not_render_past_a_switched_recipes_finite_target(
    tmp_path,
    monkeypatch,
):
    state = str(tmp_path / "state")
    cfg = WorkflowConfig(state_dir=state, seed=100)
    cfg._generation_recipe_revision = "recipe-a\0revision-1"
    completed = batch.ThemeProgress(
        state,
        "portraits",
        {"base": 500, "tiled_redraw": 600, "seedvr2": 700},
        generation_revision="recipe-b\0revision-1",
    )
    completed.mark_completed(0)
    observed = []

    with SubmittedJobQueue(state) as submitted:
        submitted.submit("urgent prompt", cfg)

        def render(render_cfg, _runtime=None):
            observed.append(render_cfg.prompt)
            cfg.seed = 500
            cfg.tiled_redraw_seed = 600
            cfg.seedvr2 = replace(cfg.seedvr2, seed=700)
            cfg._generation_recipe_revision = "recipe-b\0revision-1"
            return SimpleNamespace(output_future=None, timings={}, paths=["image.png"])

        monkeypatch.setattr(render_loops, "render", render)

        assert render_loops.render_theme(
            cfg,
            "portraits",
            1,
            submitted_jobs=submitted,
        ) == 0

    assert observed == ["urgent prompt"]


def test_theme_observes_a_recipe_change_after_the_previous_final_item(
    tmp_path,
    monkeypatch,
):
    cfg = WorkflowConfig(state_dir=str(tmp_path / "state"), seed=100)
    cfg._generation_recipe_revision = "recipe-a\0revision-1"
    observed = []
    monkeypatch.setattr(
        render_loops, "expand_theme",
        lambda _cfg, _theme, seed: f"theme {seed}",
    )

    def render(render_cfg, _runtime=None):
        observed.append(render_cfg.seed)
        if render_cfg.seed == 100:
            cfg.seed = 500
            cfg._generation_recipe_revision = "recipe-b\0revision-1"
        return SimpleNamespace(output_future=None, timings={}, paths=["image.png"])

    monkeypatch.setattr(render_loops, "render", render)

    assert render_loops.render_theme(cfg, "portraits", 1) == 2
    assert observed == [100, 500]












def test_submitted_job_oom_fails_only_the_job(
    tmp_path,
    monkeypatch,
):
    base = WorkflowConfig(
        output_dir=str(tmp_path / "source"),
        job_output_dir=str(tmp_path / "jobs"),
    )
    with SubmittedJobQueue(tmp_path / "state") as queue:
        submitted = queue.submit({"prompt": "large render"}, base)
        monkeypatch.setattr(
            render_loops, "render",
            lambda _cfg, _runtime=None: (_ for _ in ()).throw(
                PipelineOutOfMemoryError("CUDA out of memory during dlss5")
            ),
        )
        assert render_loops._render_next_submitted(base, queue)
        job = queue.get(submitted.job_id)

    assert job.state == "failed"
    assert "CUDA out of memory during dlss5" in job.error


def test_cancelling_a_queued_job_removes_it_and_announces_it(tmp_path):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        events: list[tuple[str, str]] = []
        queue.set_change_callback(
            lambda event, job: events.append((event, job.state))
        )
        first = queue.submit("first prompt")
        second = queue.submit("second prompt")

        cancelled = queue.cancel(first.job_id)

        assert cancelled.state == "cancelled"
        assert cancelled.job_id == first.job_id
        assert ("cancelled", "cancelled") in events
        assert queue.counts() == {
            "queued": 1,
            "running": 0,
            "succeeded": 0,
            "failed": 0,
        }
        with pytest.raises(JobNotFoundError):
            queue.get(first.job_id)

        claimed = queue.claim_next()
        assert claimed is not None
        assert claimed.job_id == second.job_id


def test_cancelling_refuses_running_and_finished_jobs(tmp_path):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        job = queue.submit("prompt")
        claimed = queue.claim_next()
        assert claimed is not None

        with pytest.raises(JobNotCancellableError):
            queue.cancel(job.job_id)

        queue.complete(job.job_id, ["output/first.png"])
        with pytest.raises(JobNotCancellableError):
            queue.cancel(job.job_id)

        assert queue.get(job.job_id).state == "succeeded"

    with pytest.raises(JobNotFoundError):
        SubmittedJobQueue(tmp_path / "other").get("0" * 32)


def test_clearing_the_backlog_leaves_running_and_finished_work(tmp_path):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        running = queue.submit("running prompt")
        queue.claim_next()
        done = queue.submit("done prompt")
        queue.claim_next()
        queue.complete(done.job_id, ["output/done.png"])
        queue.submit("waiting one")
        queue.submit("waiting two")

        assert queue.has_queued()
        assert len(queue.cancel_queued_jobs()) == 2
        assert queue.cancel_queued_jobs() == ()
        assert not queue.has_queued()
        assert queue.counts() == {
            "queued": 0,
            "running": 1,
            "succeeded": 1,
            "failed": 0,
        }
        assert queue.get(running.job_id).state == "running"
        assert queue.claim_next() is None


def test_job_parameters_carry_a_lora_stack():
    params = JobParameters.from_json(
        {
            "loras": [
                {
                    "name": "girlslike/film grain.safetensors",
                    "strength": 1.0,
                    "triggers": ["film grain", "editorial"],
                },
                {
                    "name": "skin detail.safetensors",
                    "strength": -0.25,
                    "triggers": [],
                },
            ]
        }
    )

    assert params.loras == (
        JobLora(
            "girlslike/film grain.safetensors",
            1.0,
            ("film grain", "editorial"),
        ),
        JobLora("skin detail.safetensors", -0.25, ()),
    )
    assert params.as_json() == {
        "loras": [
            {
                "name": "girlslike/film grain.safetensors",
                "strength": 1.0,
                "triggers": ["film grain", "editorial"],
            },
            {
                "name": "skin detail.safetensors",
                "strength": -0.25,
                "triggers": [],
            },
        ]
    }


def _write_trigger_collection(model_root, policy="required_one"):
    write_model_root(model_root)
    collection = model_root / "loras" / "krea2" / "characters"
    collection.mkdir(parents=True)
    filename = "portrait-character__v1.0.0.safetensors"
    write_krea2_lora(collection / filename)
    (collection / ".imago-collection.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "id": "portraits",
                "label": "Portraits",
                "kind": "character",
                "selection": "single",
                "description": "Portrait adapters.",
                "items": [
                    {
                        "id": "portrait",
                        "label": "Portrait",
                        "path": filename,
                        "version": "1.0.0",
                        "description": "A portrait adapter.",
                        "default_strength": 1,
                        "min_strength": 0,
                        "max_strength": 1.5,
                        "step": 0.05,
                    }
                ],
            }
        )
    )
    (collection / ".imago-metadata.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "collection": "portraits",
                "items": [
                    {
                        "id": "portrait",
                        "trigger_policy": policy,
                        "trigger_words": ["alice", "alicia"],
                    }
                ],
            }
        )
    )
    return "krea2/characters/portrait-character__v1.0.0.safetensors"


def _write_style_reference_compatible_control(model_root):
    collection = model_root / "loras" / "krea2" / "human-controls"
    collection.mkdir(parents=True)
    filename = "loraholic-hair-length__v1.0.0.safetensors"
    write_krea2_lora(collection / filename)
    (collection / ".imago-collection.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "id": "human-controls",
                "label": "Human controls",
                "kind": "control",
                "selection": "sliders",
                "description": "Semantic controls.",
                "items": [
                    {
                        "id": "hair-length",
                        "label": "Hair length",
                        "path": filename,
                        "version": "1.0.0",
                        "description": "Hair-length control.",
                        "default_strength": 0,
                        "min_strength": -2,
                        "max_strength": 2,
                        "low_label": "Shorter",
                        "high_label": "Longer",
                        "compatibility": {"style_reference": True},
                    }
                ],
            }
        )
    )
    return f"krea2/human-controls/{filename}"


def test_style_reference_snapshots_catalogued_character_and_control(
    tmp_path,
    monkeypatch,
):
    model_root = tmp_path / "models"
    character = _write_trigger_collection(model_root)
    control = _write_style_reference_compatible_control(model_root)
    base = WorkflowConfig(
        model_root=str(model_root),
        job_output_dir=str(tmp_path / "jobs"),
        loras=[],
    )
    monkeypatch.setattr(
        job_requests,
        "validate_reference_models",
        lambda *_args: None,
    )

    with SubmittedJobQueue(tmp_path / "state") as queue:
        submitted = queue.submit(
            {
                "prompt": "a styled portrait",
                "params": {
                    "loras": [{
                        "name": character,
                        "strength": 0.8,
                        "triggers": ["alice"],
                    }, {
                        "name": control,
                        "strength": 1.5,
                        "triggers": [],
                    }],
                },
                "references": {"mode": "style", "images": {"style": ["a" * 32]}},
            },
            base,
            lambda _reference_id: "style.png",
        )

    with SubmittedJobQueue(tmp_path / "state") as queue:
        render = queue.get(submitted.job_id).render_config(base)

    assert render.loras == [(character, 0.8), (control, 1.5)]
    assert render.lora_trigger_buckets == (
        LoraTriggerBucket(character, ("alice",)),
        LoraTriggerBucket(control, ()),
    )


def test_job_parameters_round_trip_a_lora_stack():
    original = JobParameters.from_json(
        {
            "loras": [
                {
                    "name": "a.safetensors",
                    "strength": 1.0,
                    "triggers": [],
                    "trigger_disabled": True,
                }
            ]
        }
    )

    assert JobParameters.from_json(original.as_json()) == original


@pytest.mark.parametrize(
    ("triggers", "message"),
    [
        ("alice", "triggers must be an array"),
        (["  "], "must not be empty"),
        (["alice", " alice "], "contains duplicate trigger"),
        (["x" * 32_769], "must be at most 32768 characters"),
    ],
)
def test_job_parameters_reject_invalid_trigger_buckets(triggers, message):
    with pytest.raises(InvalidJobRequest, match=message):
        JobParameters.from_json(
            {
                "loras": [
                    {
                        "name": "portrait.safetensors",
                        "strength": 1,
                        "triggers": triggers,
                    }
                ]
            }
        )


def test_job_parameters_apply_a_lora_stack_in_listed_order(tmp_path):
    base = WorkflowConfig(
        model_root=write_model_root(tmp_path / "models", ["a.safetensors", "b.safetensors"]),
        job_output_dir=str(tmp_path / "jobs"),
    )

    cfg = JobParameters(
        loras=(
            JobLora("a.safetensors", 0.4, ("first",)),
            JobLora("b.safetensors", 0.9, ("second",)),
        )
    ).apply(base, "p", "")

    assert cfg.resolve_loras() == [
        ("a.safetensors", 0.4),
        ("b.safetensors", 0.9),
    ]
    assert cfg.resolve_lora_entries() == [
        ("a.safetensors", 0.4, ("first",)),
        ("b.safetensors", 0.9, ("second",)),
    ]


def test_an_empty_lora_stack_disables_every_adapter():
    base = WorkflowConfig(job_output_dir="/tmp/jobs", loras=list(default_bundle().loras))
    assert base.resolve_loras(), "the default model's config ships an adapter"

    cfg = JobParameters(loras=()).apply(base, "p", "")

    assert cfg.resolve_loras() == []


def test_an_absent_lora_stack_inherits_the_service_adapters():
    base = WorkflowConfig(job_output_dir="/tmp/jobs")

    cfg = JobParameters().apply(base, "p", "")

    assert cfg.resolve_loras() == base.resolve_loras()


def test_explore_clears_only_an_inherited_lora_stack():
    base = WorkflowConfig(job_output_dir="/tmp/jobs")

    cfg = JobParameters(workflow="explore").apply_recipe(
        base,
        "varied portrait",
    )

    assert cfg.workflow == "explore"
    assert cfg.resolve_loras() == []


def test_explore_rejects_an_explicit_lora_stack():
    base = WorkflowConfig(job_output_dir="/tmp/jobs", loras=[])

    with pytest.raises(
        InvalidJobRequest,
        match="cannot be combined with creative",
    ):
        JobParameters(
            workflow="explore",
            loras=(JobLora("style.safetensors", 0.5, ()),),
        ).apply_recipe(base, "varied portrait")


def test_job_acceptance_enforces_published_lora_trigger_policy(tmp_path):
    model_root = tmp_path / "models"
    name = _write_trigger_collection(model_root)
    write_krea2_lora(model_root / "loras/plain.safetensors")
    base = WorkflowConfig(
        model_root=str(model_root),
        job_output_dir=str(tmp_path / "jobs"),
        loras=[],
    )

    with SubmittedJobQueue(tmp_path / "state") as queue:
        with pytest.raises(InvalidJobRequest, match="requires exactly one"):
            queue.submit(
                {
                    "prompt": "portrait",
                    "params": {
                        "loras": [
                            {"name": name, "strength": 1, "triggers": []}
                        ]
                    },
                },
                base,
            )
        with pytest.raises(InvalidJobRequest, match="is not published"):
            queue.submit(
                {
                    "prompt": "portrait",
                    "params": {
                        "loras": [
                            {
                                "name": name,
                                "strength": 1,
                                "triggers": ["unknown"],
                            }
                        ]
                    },
                },
                base,
            )
        with pytest.raises(
            InvalidJobRequest,
            match="has no published trigger metadata",
        ):
            queue.submit(
                {
                    "prompt": "portrait",
                    "params": {
                        "loras": [
                            {
                                "name": "plain.safetensors",
                                "strength": 1,
                                "triggers": ["plain"],
                            }
                        ]
                    },
                },
                base,
            )
        accepted = queue.submit(
            {
                "prompt": "portrait",
                "params": {
                    "loras": [
                        {"name": name, "strength": 1, "triggers": ["alicia"]}
                    ]
                },
            },
            base,
        )
        disabled = queue.submit(
            {
                "prompt": "portrait",
                "params": {
                    "loras": [
                        {
                            "name": name,
                            "strength": 1,
                            "triggers": [],
                            "trigger_disabled": True,
                        }
                    ]
                },
            },
            base,
        )
        with pytest.raises(
            InvalidJobRequest,
            match="cannot disable automatic triggers and select a trigger",
        ):
            queue.submit(
                {
                    "prompt": "portrait",
                    "params": {
                        "loras": [
                            {
                                "name": name,
                                "strength": 1,
                                "triggers": ["alicia"],
                                "trigger_disabled": True,
                            }
                        ]
                    },
                },
                base,
            )
        with pytest.raises(InvalidJobRequest, match="unknown request field"):
            queue.submit(
                {
                    "prompt": "alice, portrait",
                    "params": {
                        "loras": [
                            {"name": name, "strength": 1, "triggers": []}
                        ]
                    },
                    "_comparison_required_trigger_omissions": [name],
                },
                base,
            )
        comparison_job = queue.submit_many(
            [
                {
                    "prompt": "portrait",
                    "params": {
                        "loras": [
                            {"name": name, "strength": 1, "triggers": []}
                        ]
                    },
                    "_comparison_required_trigger_omissions": [name],
                }
            ],
            base,
            allow_comparison_trigger_omissions=True,
        )[0]

    assert accepted.parameters.loras == (
        JobLora(name, 1.0, ("alicia",)),
    )
    assert disabled.parameters.loras == (
        JobLora(name, 1.0, (), True),
    )
    assert disabled.parameters.as_json()["loras"][0]["trigger_disabled"] is True
    assert comparison_job.parameters.loras == (
        JobLora(name, 1.0, ()),
    )


def test_job_without_loras_keeps_the_base_stack_and_its_disabled_triggers(tmp_path):
    # A default recipe that disables a required LoRA's triggers resolves to a
    # base with no triggers for it; idle jobs submit no LoRAs of their own.
    model_root = tmp_path / "models"
    name = _write_trigger_collection(model_root)
    base = WorkflowConfig(
        model_root=str(model_root),
        job_output_dir=str(tmp_path / "jobs"),
        loras=[(name, 1.0)],
    )

    with IdleJobQueue(tmp_path / "state") as queue:
        job = queue.submit_if_idle({"prompt": "portrait", "params": {"seed": 1}}, base)

    assert job is not None
    assert job.render_config(base).loras == [(name, 1.0)]


def test_job_acceptance_allows_ordered_optional_trigger_choices(tmp_path):
    model_root = tmp_path / "models"
    name = _write_trigger_collection(model_root, policy="optional")
    base = WorkflowConfig(
        model_root=str(model_root),
        job_output_dir=str(tmp_path / "jobs"),
        loras=[],
    )

    with SubmittedJobQueue(tmp_path / "state") as queue:
        empty = queue.submit(
            {
                "prompt": "portrait",
                "params": {
                    "loras": [
                        {"name": name, "strength": 1, "triggers": []}
                    ]
                },
            },
            base,
        )
        multiple = queue.submit(
            {
                "prompt": "portrait",
                "params": {
                    "loras": [
                        {
                            "name": name,
                            "strength": 1,
                            "triggers": ["alicia", "alice"],
                        }
                    ]
                },
            },
            base,
        )

    assert empty.render_config(base).resolve_lora_entries() == [
        (name, 1.0, ()),
    ]
    assert multiple.render_config(base).resolve_lora_entries() == [
        (name, 1.0, ("alicia", "alice")),
    ]


def test_job_rejects_an_oversized_assembled_effective_prompt(tmp_path):
    model_root = tmp_path / "models"
    name = _write_trigger_collection(model_root)
    base = WorkflowConfig(
        model_root=str(model_root),
        job_output_dir=str(tmp_path / "jobs"),
        loras=[],
    )
    prompt = "x" * (MAX_PROMPT_LENGTH - len("alice, ") + 1)

    with SubmittedJobQueue(tmp_path / "state") as queue:
        with pytest.raises(
            InvalidJobRequest,
            match="effective prompt must be at most 32768 characters",
        ):
            queue.submit(
                {
                    "prompt": prompt,
                    "params": {
                        "loras": [
                            {
                                "name": name,
                                "strength": 1,
                                "triggers": ["alice"],
                            }
                        ]
                    },
                },
                base,
            )


def test_lora_trigger_buckets_survive_reopen_and_retry(tmp_path):
    model_root = tmp_path / "models"
    name = _write_trigger_collection(model_root)
    state = tmp_path / "state"
    base = WorkflowConfig(
        model_root=str(model_root),
        job_output_dir=str(tmp_path / "jobs"),
        loras=[],
    )
    request = {
        "prompt": "portrait",
        "params": {
            "loras": [
                {"name": name, "strength": 0.8, "triggers": ["alice"]}
            ]
        },
    }

    with SubmittedJobQueue(state) as queue:
        submitted = queue.submit(request, base)
        stored = json.loads(
            queue._db.execute(
                "SELECT request_json FROM submitted_jobs WHERE job_id = ?",
                (submitted.job_id,),
            ).fetchone()["request_json"]
        )
        assert stored["schema_version"] == jobs_module.JOB_REQUEST_SCHEMA_VERSION == 25
        assert stored["params"]["loras"] == request["params"]["loras"]
        first = queue.claim_next()
        assert first is not None
        first_config = first.render_config(base)
        assert queue.recover_running() == 1

    (model_root / "loras" / "krea2" / "characters" / ".imago-metadata.json").unlink()
    with SubmittedJobQueue(state) as queue:
        reopened = queue.get(submitted.job_id)
        retried = queue.claim_next()

    assert reopened.as_json()["request"]["params"]["loras"] == (
        request["params"]["loras"]
    )
    assert retried is not None
    assert retried.attempts == 2
    assert retried.render_config(base).resolve_lora_entries() == (
        first_config.resolve_lora_entries()
    )


@pytest.mark.parametrize(
    ("stack", "message"),
    [
        ("film.safetensors", "must be an array"),
        (
            [{"name": "a.safetensors", "strength": 1}],
            "requires a name, strength, and triggers",
        ),
        (["a.safetensors"], r"loras\[0\] must be a JSON object"),
        (
            [
                {
                    "name": "a.safetensors",
                    "strength": 1,
                    "triggers": [],
                    "clip": 1,
                }
            ],
            "unknown params.loras",
        ),
        (
            [{"name": "../escape.safetensors", "strength": 1, "triggers": []}],
            "must be a model ID, not a path",
        ),
        (
            [
                {
                    "name": "girlslike/../escape.safetensors",
                    "strength": 1,
                    "triggers": [],
                }
            ],
            "must be a model ID, not a path",
        ),
        (
            [
                {
                    "name": "krea2/characters/girlslike/person.safetensors",
                    "strength": 1,
                    "triggers": [],
                }
            ],
            "must be a model ID, not a path",
        ),
        (
            [{"name": "a.safetensors", "strength": "strong", "triggers": []}],
            "must be a finite number",
        ),
        (
            [{"name": "a.safetensors", "strength": 10.01, "triggers": []}],
            "strength must be between",
        ),
        (
            [
                {"name": "a.safetensors", "strength": 1, "triggers": []},
                {"name": "a.safetensors", "strength": 0.5, "triggers": []},
            ],
            "listed more than once",
        ),
        (
            [
                {
                    "name": f"{index}.safetensors",
                    "strength": 1,
                    "triggers": [],
                }
                for index in range(17)
            ],
            "at most 16 adapters",
        ),
    ],
)
def test_job_parameters_reject_an_invalid_lora_stack(stack, message):
    # The request is type-checked; the configuration's validation bounds the
    # count and the strengths for every path.
    with pytest.raises(InvalidJobRequest, match=message):
        JobParameters.from_json({"loras": stack}).apply_recipe(WorkflowConfig(), "x")


def test_job_parameters_accept_the_maximum_lora_stack():
    stack = [
        {"name": f"{index}.safetensors", "strength": 1, "triggers": []}
        for index in range(16)
    ]

    assert len(JobParameters.from_json({"loras": stack}).loras or ()) == 16


def test_effective_job_parameters_report_the_resolved_lora_stack():
    cfg = WorkflowConfig(
        loras=[("kept.safetensors", 0.7), ("muted.safetensors", 0.0)]
    )

    assert JobParameters.effective_json(cfg)["loras"] == [
        {"name": "kept.safetensors", "strength": 0.7, "triggers": []}
    ]


def test_enhancement_stage_table_maps_every_stage_field_to_a_config_field():
    cfg = WorkflowConfig()
    for stage, stage_type in job_requests.ENHANCEMENT_STAGE_TYPES.items():
        table = job_requests._ENHANCEMENT_STAGE_FIELDS[stage]
        assert set(table) == {field.name for field in fields(stage_type)}, stage
        for path, _parse in table.values():
            owner, _, name = path.rpartition(".")
            assert hasattr(getattr(cfg, owner) if owner else cfg, name), path


def test_a_config_snapshot_restores_model_settings_exactly():
    import json

    from imago.job_requests import restore_config, snapshot_config

    cfg = WorkflowConfig(loras=[]).with_settings(edit_subject_boost=3.0)
    restored = restore_config(json.loads(json.dumps(snapshot_config(cfg))))
    assert restored.model_settings == cfg.model_settings
    assert restored.setting("edit_subject_boost") == 3.0


def test_a_queued_job_that_cannot_be_loaded_fails_and_the_next_one_is_claimed(tmp_path):
    with SubmittedJobQueue(tmp_path / "state") as queue:
        broken = queue.submit({"prompt": "first"})
        ready = queue.submit({"prompt": "second"})
        stored = json.loads(queue._db.execute(
            "SELECT request_json FROM submitted_jobs WHERE job_id = ?", (broken.job_id,),
        ).fetchone()["request_json"])
        stored["params"] = {"steps": "many"}
        queue._db.execute(
            "UPDATE submitted_jobs SET request_json = ? WHERE job_id = ?", (json.dumps(stored), broken.job_id),
        )
        queue._db.commit()

        claimed = queue.claim_next()

        assert claimed is not None and claimed.job_id == ready.job_id
        row = queue._db.execute(
            "SELECT state, error FROM submitted_jobs WHERE job_id = ?", (broken.job_id,),
        ).fetchone()
        assert row["state"] == "failed" and row["error"].startswith("job cannot be loaded")
        assert queue.counts()["failed"] == 1 and queue.counts()["running"] == 1
