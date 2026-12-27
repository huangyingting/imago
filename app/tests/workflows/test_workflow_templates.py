"""Unit and HTTP API tests for guided workflow templates and batch runs."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image
import pytest

from model_fixtures import write_krea2_checkpoint, write_weight_shapes

from imago.backends.krea2_contract import bundled_asset
from imago.composer_options import build_composer_options, expand_model_backends
from imago.http_api import HttpApiServer
from imago.image_catalog import ImageCatalog
from imago.runtime_status import RuntimeStatus
from imago.jobs import SubmittedJobQueue
from imago.workflow_config import WorkflowConfig
from imago.workflow_templates import (
    BUILTIN_TEMPLATES,
    InvalidWorkflowRunRequest,
    InvalidWorkflowTemplateRequest,
    MAX_OUTPUT_SIDE,
    MAX_RUN_ITEMS,
    MIN_OUTPUT_SIDE,
    ProtectedWorkflowTemplateError,
    WorkflowTemplateNotFoundError,
    WorkflowTemplateStore,
    parse_prompt_file_lines,
    recommend_model_for_template,
)
from imago import workflow_templates as workflow_templates_module
from imago.workflow_runs import compile_workflow_run, preview_workflow_run
from gallery_layout import catalog_for, key_of

QWEN_MODEL = "qwen_image/qwen-image-2.1__bf16.safetensors"
IDEOGRAM_MODEL = "ideogram46/ideogram_4.6_bf16.safetensors"
KREA_MODEL = "krea2/base.safetensors"
Z_MODEL = "z_image/z-image-turbo__bf16.safetensors"

REF_1 = "a" * 32
REF_2 = "b" * 32
REF_3 = "c" * 32


def _png_bytes(
    size: tuple[int, int] = (256, 256),
    color=(180, 120, 90),
    *,
    mode: str = "RGB",
) -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


def _write_multi_family_models(
    tmp_path: Path,
    *,
    include_krea_identity: bool = False,
    include_krea_style: bool = False,
    include_krea_structure: bool = False,
) -> Path:
    root = tmp_path / "models"
    write_krea2_checkpoint(root / "diffusion_models" / KREA_MODEL)
    stub_files = [
        f"diffusion_models/{QWEN_MODEL}",
        f"diffusion_models/{IDEOGRAM_MODEL}",
        f"diffusion_models/{Z_MODEL}",
        "text_encoders/qwen3-vl-8b__bf16.safetensors",
        "text_encoders/qwen3-4b__bf16.safetensors",
        "text_encoders/qwen3-4b.tokenizer.json",
        "vae/qwen-image-64ch-rgba__f32.safetensors",
        "vae/flux2-vae__f32.safetensors",
        "vae/qwen-image-16ch__bf16.safetensors",
        "vae/flux1-ae__f32.safetensors",
    ]
    if include_krea_identity:
        stub_files.append(f"loras/{bundled_asset('identity')}")
        write_weight_shapes(
            root / "text_encoders" / WorkflowConfig().text_encoder_model_name,
            {"model.visual.patch_embed.weight": (4, 4)},
        )
    if include_krea_style:
        stub_files.append(f"loras/{bundled_asset('style_reference')}")
    if include_krea_structure:
        stub_files.append(f"controlnet/{bundled_asset('depth_control')}")
        for filename in ("config.json", "model.safetensors", "preprocessor_config.json"):
            stub_files.append(f"depth_anything/{bundled_asset('depth_estimator')}/{filename}")
    for rel in stub_files:
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stub")
    return root


def _model_backends(cfg: WorkflowConfig) -> dict[str, Any]:
    """The installed models' payloads, as the service's composer options cache them."""
    return expand_model_backends(build_composer_options(cfg))


def _base_config(
    tmp_path: Path,
    *,
    include_krea_identity: bool = False,
    include_krea_style: bool = False,
    include_krea_structure: bool = False,
) -> WorkflowConfig:
    root = _write_multi_family_models(
        tmp_path,
        include_krea_identity=include_krea_identity,
        include_krea_style=include_krea_style,
        include_krea_structure=include_krea_structure,
    )
    return WorkflowConfig(prompt_adherence_strength=0.0, 
        model_root=str(root),
        dit_model_name=QWEN_MODEL,
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch" / "prompts"),
        job_output_dir=str(tmp_path / "media" / "workspaces" / "owner"),
        width=1024,
        height=1024,
        steps=25,
        cfg=1.0,
        sampler_name="euler",
        scheduler="simple",
        loras=[],
        decode_vae_name=None,
    )


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: object | None = None,
    raw_bytes: bytes | None = None,
    content_type: str = "application/json",
) -> tuple[int, dict | None]:
    headers: dict[str, str] = {}
    data: bytes | None = None
    if raw_bytes is not None:
        data = raw_bytes
        headers["Content-Type"] = content_type
    elif payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=10) as resp:
            body = resp.read()
            return resp.status, json.loads(body.decode("utf-8")) if body else None
    except HTTPError as exc:
        body = exc.read()
        return exc.code, json.loads(body.decode("utf-8")) if body else None


def test_parse_prompt_file_lines_skips_comments_and_blanks():
    lines = parse_prompt_file_lines(
        "\n# Wedding shot list\n\n  Shot one in {{ref1}}  \r\n# another comment\nShot two\n"
    )
    assert lines == ["Shot one in {{ref1}}", "Shot two"]


def test_template_store_lists_builtins_and_manages_custom_crud(tmp_path: Path):
    store = WorkflowTemplateStore(tmp_path)
    all_templates = store.list_all()
    builtin_ids = {t.template_id for t in BUILTIN_TEMPLATES}
    assert builtin_ids <= {t.template_id for t in all_templates}

    # Built-ins are protected from edit and delete
    with pytest.raises(ProtectedWorkflowTemplateError):
        store.update("wedding-portrait-set", {"name": "Hacked"})
    with pytest.raises(ProtectedWorkflowTemplateError):
        store.delete("wedding-portrait-set")

    # Create a custom template
    created = store.create(
        {
            "name": "My Studio Bridal Pack",
            "description": "Custom 2-shot bridal set.",
            "category": "portrait-set",
            "execution_mode": "fanout",
            "required_reference_mode": "instruction",
            "slots": [
                {
                    "key": "bride",
                    "label": "Bride face",
                    "role": "source",
                    "required": True,
                }
            ],
            "shots": [
                {
                    "id": "shot-1",
                    "label": "Garden",
                    "prompt": "Portrait of {{bride}} in a sunlit garden.",
                },
                {
                    "id": "shot-2",
                    "label": "Studio",
                    "prompt": "Editorial studio portrait of {{bride}}.",
                },
            ],
            "defaults": {"width": 1024, "height": 1536, "use_source_size": False},
        }
    )
    assert created.builtin is False
    assert store.get(created.template_id).name == "My Studio Bridal Pack"

    # Update custom template
    updated = store.update(
        created.template_id,
        {
            "name": "Updated Bridal Pack",
            "category": "portrait-set",
            "execution_mode": "fanout",
            "required_reference_mode": "instruction",
            "slots": [{"key": "bride", "label": "Bride face", "role": "source", "required": True}],
            "shots": [{"id": "s1", "label": "Only Shot", "prompt": "Close-up of {{bride}}."}],
        },
    )
    assert updated.name == "Updated Bridal Pack"
    assert len(updated.shots) == 1

    # Reload from disk persists custom template
    reloaded = WorkflowTemplateStore(tmp_path)
    assert reloaded.get(created.template_id).name == "Updated Bridal Pack"

    # Delete custom template
    reloaded.delete(created.template_id)
    with pytest.raises(WorkflowTemplateNotFoundError):
        reloaded.get(created.template_id)

    # Validation rejects bad execution mode
    with pytest.raises(InvalidWorkflowTemplateRequest):
        reloaded.create({"name": "Bad", "execution_mode": "invalid", "slots": []})


def test_compile_adapts_reference_tokens_and_toggles_per_backend(tmp_path: Path):
    cfg = _base_config(tmp_path)
    store = WorkflowTemplateStore(tmp_path)

    # 1. Qwen Image uses <image1>, <image2> and strips Ideogram-only snapback/magic_prompt toggles
    plan_qwen, reqs_qwen = compile_workflow_run(
        {
            "template_id": "wedding-portrait-set",
            "model": QWEN_MODEL,
            "slots": {"subject": [REF_1], "outfit": [REF_2]},
            "settings": {"seed": 1000, "seed_strategy": "incremental"},
        },
        store,
        cfg,
        _model_backends(cfg),
    )
    assert plan_qwen["model"] == QWEN_MODEL
    assert len(reqs_qwen) == 8
    first_qwen = reqs_qwen[0]
    assert "<image1>" in first_qwen["prompt"]
    assert "<image2>" in first_qwen["prompt"]
    assert first_qwen["references"]["mode"] == "instruction"
    assert first_qwen["references"]["images"] == {
        "source": [REF_1],
        "reference": [REF_2],
    }
    assert first_qwen["params"]["seed"] == 1000
    assert reqs_qwen[1]["params"]["seed"] == 1001
    # Unsupported backend toggles are cleanly omitted for Qwen Image
    assert "snapback" not in first_qwen["params"]
    assert "magic_prompt" not in first_qwen["params"]

    # 2. Ideogram 4.6 uses `image 1`, omits optional {{#outfit}} block when unbound,
    #    preserves snapback=False from template defaults, and passes explicit magic_prompt toggle!
    plan_ideo, reqs_ideo = compile_workflow_run(
        {
            "template_id": "wedding-portrait-set",
            "model": IDEOGRAM_MODEL,
            "slots": {"subject": [REF_1]},
            "settings": {"seed": 2000, "toggles": {"magic_prompt": True}},
        },
        store,
        cfg,
        _model_backends(cfg),
    )
    first_ideo = reqs_ideo[0]
    assert "image 1" in first_ideo["prompt"]
    assert "wearing the wedding gown" not in first_ideo["prompt"]
    assert "{{#outfit}}" not in first_ideo["prompt"]
    assert first_ideo["params"]["snapback"] is False
    assert first_ideo["params"]["magic_prompt"] is True

    # 3. Subtle photo cleanup defaults snapback=True on Ideogram 4.6
    _, reqs_cleanup = compile_workflow_run(
        {
            "template_id": "subtle-photo-cleanup",
            "model": IDEOGRAM_MODEL,
            "slots": {"photo": [REF_1, REF_2]},
        },
        store,
        cfg,
        _model_backends(cfg),
    )
    assert len(reqs_cleanup) == 2
    assert reqs_cleanup[0]["params"]["snapback"] is True
    assert reqs_cleanup[0]["references"]["images"] == {"source": [REF_1]}
    assert reqs_cleanup[1]["references"]["images"] == {"source": [REF_2]}
    assert reqs_cleanup[0]["references"]["use_source_size"] is True

    # 4. Batch remove background enforces PNG output and Qwen model
    _, reqs_bg = compile_workflow_run(
        {
            "template_id": "batch-remove-background",
            "slots": {"photo": [REF_1, REF_2]},
        },
        store,
        cfg,
        _model_backends(cfg),
    )
    assert len(reqs_bg) == 2
    assert reqs_bg[0]["references"]["mode"] == "remove_background"
    assert reqs_bg[0]["output"]["format"] == "png"

    # 5. Prompt-file + multi-ref batch expands {{ref1}}, {{ref2}} and skips # comments
    plan_pf, reqs_pf = compile_workflow_run(
        {
            "template_id": "prompt-file-reference-batch",
            "model": QWEN_MODEL,
            "slots": {"references": [REF_1, REF_2, REF_3]},
            "prompt_text": "# shot list\nCombine {{ref1}} with {{ref2}}.\n\nStyle {{source}} like {{ref3}}.",
        },
        store,
        cfg,
        _model_backends(cfg),
    )
    assert len(reqs_pf) == 2
    assert reqs_pf[0]["prompt"] == "Combine <image1> with <image2>."
    assert reqs_pf[1]["prompt"] == "Style <image1> like <image3>."
    assert reqs_pf[0]["references"]["images"] == {
        "source": [REF_1],
        "reference": [REF_2, REF_3],
    }
    assert plan_pf["reference_ids"] == [REF_1, REF_2, REF_3]

    # 6. T2I-only model is rejected for instruction templates
    with pytest.raises(InvalidWorkflowRunRequest, match="does not support"):
        compile_workflow_run(
            {
                "template_id": "wedding-portrait-set",
                "model": Z_MODEL,
                "slots": {"subject": [REF_1]},
            },
            store,
            cfg,
            _model_backends(cfg),
        )


def test_http_api_workflow_templates_and_runs_lifecycle(tmp_path: Path):
    cfg = _base_config(tmp_path, include_krea_identity=True)
    source_out = Path(cfg.output_dir)
    job_out = Path(cfg.job_output_dir)
    state_dir = tmp_path / "state"
    source_out.mkdir(parents=True)
    job_out.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True)

    catalog = catalog_for(source_out, state_dir, job_out)
    status = RuntimeStatus("serve")
    queue = SubmittedJobQueue(state_dir / "submitted-jobs.sqlite3")

    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        status,
        submitted_jobs=queue,
        job_config=cfg,
        backfill_thumbnails=False,
    ) as api:
        host, port = api.address
        base = f"http://{host}:{port}"

        # 1. GET /v1/workflow-templates returns built-ins with descriptor-resolved eligible models
        code, body = _http_json(f"{base}/v1/workflow-templates")
        assert code == 200
        assert body is not None
        assert body["max_slot_items"] == MAX_RUN_ITEMS
        assert body["output_side"] == {"min": MIN_OUTPUT_SIDE, "max": MAX_OUTPUT_SIDE}
        by_id = {t["id"]: t for t in body["templates"]}
        assert set(by_id["wedding-portrait-set"]["eligible_models"]) == {QWEN_MODEL, IDEOGRAM_MODEL}
        assert by_id["batch-remove-background"]["eligible_models"] == [QWEN_MODEL]
        assert by_id["identity-restaging-set"]["eligible_models"] == [KREA_MODEL]
        assert Z_MODEL not in by_id["wedding-portrait-set"]["eligible_models"]

        # 2. Custom template CRUD via HTTP
        code, created_body = _http_json(
            f"{base}/v1/workflow-templates",
            method="POST",
            payload={
                "name": "API Custom Set",
                "category": "portrait-set",
                "execution_mode": "fanout",
                "required_reference_mode": "instruction",
                "slots": [{"key": "face", "label": "Face", "role": "source", "required": True}],
                "shots": [
                    {"id": "a", "label": "Shot A", "prompt": "Portrait of {{face}} outdoors."},
                    {"id": "b", "label": "Shot B", "prompt": "Portrait of {{face}} indoors."},
                ],
            },
        )
        assert code == 201
        custom_id = created_body["template"]["id"]

        # Built-in edit returns 409
        code, _ = _http_json(
            f"{base}/v1/workflow-templates/wedding-portrait-set",
            method="PUT",
            payload={"name": "Nope", "execution_mode": "fanout", "slots": []},
        )
        assert code == 409

        # Upload a source photo via /v1/edit-references?kind=source
        code, upload_body = _http_json(
            f"{base}/v1/edit-references?kind=source",
            method="POST",
            raw_bytes=_png_bytes(),
            content_type="image/png",
        )
        assert code == 201
        ref_id = upload_body["reference"]["id"]

        # 3. Preview run
        code, preview_body = _http_json(
            f"{base}/v1/workflow-runs/preview",
            method="POST",
            payload={
                "template_id": custom_id,
                "model": IDEOGRAM_MODEL,
                "slots": {"face": [ref_id]},
                "settings": {"seed": 42, "seed_strategy": "incremental"},
            },
        )
        assert code == 200
        preview = preview_body["preview"]
        assert preview["item_count"] == 2
        assert preview["items"][0]["prompt"] == "Portrait of image 1 outdoors."
        assert preview["items"][1]["seed"] == 43

        # 4. Submit workflow run
        code, run_body = _http_json(
            f"{base}/v1/workflow-runs",
            method="POST",
            payload={
                "name": "Alice Wedding Shoot",
                "template_id": custom_id,
                "model": IDEOGRAM_MODEL,
                "slots": {"face": [ref_id]},
                "settings": {"seed": 42, "seed_strategy": "incremental"},
            },
        )
        assert code == 202
        run = run_body["run"]
        run_id = run["id"]
        assert run["status"] == "queued"
        assert run["counts"]["queued"] == 2
        assert run["output_subdir"] == f"workflows/{run_id}"
        assert len(run["items"]) == 2
        assert ref_id in api.workflow_runs.protected_reference_ids()

        # 5. Simulate first job completing with an actual PNG output in job_out/workflows/<run_id>
        first_job_id = run["items"][0]["job_id"]
        claimed = queue.claim_next()
        assert claimed is not None and claimed.job_id == first_job_id
        out_dir = job_out / "workflows" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_file = out_dir / "shot_01.png"
        out_file.write_bytes(_png_bytes((512, 512), (40, 140, 220)))
        queue.complete(first_job_id, [key_of(catalog, out_file)])

        # GET /v1/workflow-runs/{id} hydrates the completed output with a catalog image record
        code, detail_body = _http_json(f"{base}/v1/workflow-runs/{run_id}")
        assert code == 200
        detail = detail_body["run"]
        assert detail["counts"]["succeeded"] == 1
        assert detail["counts"]["queued"] == 1
        assert detail["items"][0]["state"] == "succeeded"
        assert detail["items"][0]["outputs"][0]["image"]["id"]
        assert detail["items"][1]["state"] == "queued"

        # 6. Cancel remaining queued jobs (item 1) -> item 0 remains succeeded, item 1 becomes cancelled
        code, cancel_body = _http_json(
            f"{base}/v1/workflow-runs/{run_id}/cancel",
            method="POST",
            payload={},
        )
        assert code == 200
        assert len(cancel_body["cancelled_job_ids"]) == 1
        assert cancel_body["run"]["items"][0]["state"] == "succeeded"
        assert cancel_body["run"]["items"][1]["state"] == "cancelled"
        assert cancel_body["run"]["status"] == "completed"

        # 7. Retry cancelled item 1 with a prompt override and explicit seed -> re-enqueues cleanly!
        # Reference ID was protected by WorkflowRunStore even after active jobs cleared!
        code, retry_body = _http_json(
            f"{base}/v1/workflow-runs/{run_id}/items/1/retry",
            method="POST",
            payload={"seed": 999, "prompt": "Retried portrait of image 1 at sunset."},
        )
        assert code == 202
        retried_item = retry_body["run"]["items"][1]
        assert retried_item["state"] == "queued"
        assert retried_item["seed"] == 999
        assert retried_item["prompt"] == "Retried portrait of image 1 at sunset."
        assert retried_item["attempts"] == 2

        # 8. List runs returns summary without items
        code, list_body = _http_json(f"{base}/v1/workflow-runs")
        assert code == 200
        assert len(list_body["runs"]) == 1
        assert list_body["runs"][0]["id"] == run_id
        assert "items" not in list_body["runs"][0]

        # 9. Delete run cancels queued retry job and removes run, keeping output PNG intact
        code, _ = _http_json(f"{base}/v1/workflow-runs/{run_id}", method="DELETE")
        assert code == 204
        assert out_file.is_file()
        code, _ = _http_json(f"{base}/v1/workflow-runs/{run_id}")
        assert code == 404

        # 10. Delete custom template
        code, _ = _http_json(f"{base}/v1/workflow-templates/{custom_id}", method="DELETE")
        assert code == 204


def test_missing_identity_assets_excludes_model_and_run_protects_refs_from_pruning(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from imago import identity_references

    cfg = _base_config(tmp_path, include_krea_identity=False)
    source_out = Path(cfg.output_dir)
    job_out = Path(cfg.job_output_dir)
    state_dir = tmp_path / "state"
    source_out.mkdir(parents=True)
    job_out.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True)

    monkeypatch.setattr(identity_references, "MAX_STORED_REFERENCES", 2)

    catalog = catalog_for(source_out, state_dir, job_out)
    status = RuntimeStatus("serve")
    queue = SubmittedJobQueue(state_dir / "submitted-jobs.sqlite3")

    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        status,
        submitted_jobs=queue,
        job_config=cfg,
        backfill_thumbnails=False,
    ) as api:
        host, port = api.address
        base = f"http://{host}:{port}"

        # Without Krea identity adapter assets on disk, identity-restaging-set has no eligible models
        code, body = _http_json(f"{base}/v1/workflow-templates")
        assert code == 200
        by_id = {t["id"]: t for t in body["templates"]}
        assert by_id["identity-restaging-set"]["eligible_models"] == []

        # Upload a reference and submit a 1-photo cleanup run, then complete its job
        code, up1 = _http_json(
            f"{base}/v1/edit-references?kind=source",
            method="POST",
            raw_bytes=_png_bytes((256, 256), (10, 20, 30)),
            content_type="image/png",
        )
        assert code == 201
        protected_id = up1["reference"]["id"]

        code, run_body = _http_json(
            f"{base}/v1/workflow-runs",
            method="POST",
            payload={
                "template_id": "subtle-photo-cleanup",
                "model": IDEOGRAM_MODEL,
                "slots": {"photo": [protected_id]},
            },
        )
        assert code == 202, run_body
        job_id = run_body["run"]["items"][0]["job_id"]
        claimed = queue.claim_next()
        assert claimed is not None and claimed.job_id == job_id
        out_file = job_out / "workflows" / run_body["run"]["id"] / "clean.png"
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_bytes(_png_bytes((256, 256), (10, 20, 30)))
        queue.complete(job_id, [key_of(catalog, out_file)])

        # Upload 3 additional distinct images to exceed MAX_STORED_REFERENCES=2
        for color in ((40, 50, 60), (70, 80, 90), (100, 110, 120)):
            code, _ = _http_json(
                f"{base}/v1/edit-references?kind=source",
                method="POST",
                raw_bytes=_png_bytes((128, 128), color),
                content_type="image/png",
            )
            assert code == 201

        # Protected workflow-run reference must still resolve cleanly for retries!
        assert api.identity_references.resolve(protected_id).is_file()


def test_builtin_catalog_completeness_and_capability_model_recommendation(tmp_path: Path):
    cfg = _base_config(
        tmp_path,
        include_krea_identity=True,
        include_krea_style=True,
        include_krea_structure=True,
    )
    store = WorkflowTemplateStore(tmp_path)
    templates = {t.template_id: t for t in store.list_all()}
    assert len(BUILTIN_TEMPLATES) == 21
    assert len(templates) == 21
    assert "multi-angle-variations" in templates
    for tmpl in BUILTIN_TEMPLATES:
        if tmpl.category == "cutout":
            assert not tmpl.defaults.get("draft")
        else:
            assert tmpl.defaults.get("draft") is True
            if tmpl.execution_mode == "per_image":
                assert tmpl.defaults.get("reference_resolution") == 1536

    # Covers all five backend reference modes without hardcoding model families
    modes = {t.required_reference_mode for t in BUILTIN_TEMPLATES}
    assert modes == {"instruction", "remove_background", "identity", "style", "structure"}

    # Templates whose defaults enable a backend toggle (snapback=True) recommend the
    # eligible model declaring that toggle, while still accepting all eligible models.
    cleanup = templates["subtle-photo-cleanup"]
    object_cleanup = templates["batch-object-cleanup"]
    eligible = [QWEN_MODEL, IDEOGRAM_MODEL]
    model_backends = {
        QWEN_MODEL: {"backend_params": []},
        IDEOGRAM_MODEL: {"backend_params": ["snapback", "magic_prompt"]},
    }
    assert (
        recommend_model_for_template(cleanup, eligible, model_backends)
        == IDEOGRAM_MODEL
    )
    assert (
        recommend_model_for_template(object_cleanup, eligible, model_backends)
        == IDEOGRAM_MODEL
    )

    # Style and structure templates compile cleanly against eligible Krea2 backend
    _, style_reqs = compile_workflow_run(
        {
            "template_id": "style-consistent-batch",
            "model": KREA_MODEL,
            "slots": {"style": [REF_1]},
            "variables": {"style_note": "painterly gouache texture"},
            "prompt_text": "Sunlit alpine lake in the visual language of {{style}}, {{style_note}}.\nWarm dusk alley.",
        },
        store,
        cfg,
        _model_backends(cfg),
    )
    assert len(style_reqs) == 2
    assert style_reqs[0]["references"]["mode"] == "style"
    assert "Picture 1" in style_reqs[0]["prompt"]
    assert "painterly gouache texture" in style_reqs[0]["prompt"]

    _, struct_reqs = compile_workflow_run(
        {
            "template_id": "structure-restyling-set",
            "model": KREA_MODEL,
            "slots": {"structure": [REF_1]},
            "settings": {
                "reference_variant": "fidelity",
                "reference_strength": 0.85,
            },
        },
        store,
        cfg,
        _model_backends(cfg),
    )
    assert len(struct_reqs) == 6
    assert struct_reqs[0]["references"]["mode"] == "structure"
    assert struct_reqs[0]["references"]["variant"] == "fidelity"
    assert struct_reqs[0]["references"]["strength"] == pytest.approx(0.85)

    # Out-of-bounds reference strength or invalid variant is rejected cleanly
    with pytest.raises(InvalidWorkflowRunRequest, match="reference_strength"):
        compile_workflow_run(
            {
                "template_id": "structure-restyling-set",
                "model": KREA_MODEL,
                "slots": {"structure": [REF_1]},
                "settings": {"reference_strength": 5.0},
            },
            store,
            cfg,
            _model_backends(cfg),
        )
    with pytest.raises(InvalidWorkflowRunRequest, match="reference_variant"):
        compile_workflow_run(
            {
                "template_id": "structure-restyling-set",
                "model": KREA_MODEL,
                "slots": {"structure": [REF_1]},
                "settings": {"reference_variant": "bogus"},
            },
            store,
            cfg,
            _model_backends(cfg),
        )


def test_template_variables_substitution_validation_and_persistence(tmp_path: Path):
    cfg = _base_config(tmp_path)
    store = WorkflowTemplateStore(tmp_path)

    # 1. Select variables on fanout template (id-headshot-set)
    plan, reqs = compile_workflow_run(
        {
            "template_id": "id-headshot-set",
            "model": IDEOGRAM_MODEL,
            "slots": {"subject": [REF_1]},
            "variables": {
                "id_backdrop": "standard studio royal blue",
                "attire": "classic charcoal suit and tie",
            },
        },
        store,
        cfg,
        _model_backends(cfg),
    )
    assert plan["variables"]["id_backdrop"] == "standard studio royal blue"
    assert "standard studio royal blue" in reqs[0]["prompt"]
    assert "classic charcoal suit and tie" in reqs[0]["prompt"]

    # Invalid choice for select variable is rejected
    with pytest.raises(InvalidWorkflowRunRequest, match="must be one of"):
        compile_workflow_run(
            {
                "template_id": "id-headshot-set",
                "model": IDEOGRAM_MODEL,
                "slots": {"subject": [REF_1]},
                "variables": {"id_backdrop": "neon disco"},
            },
            store,
            cfg,
            _model_backends(cfg),
        )

    # 2. Required text variable on per_image template (batch-text-localize)
    with pytest.raises(InvalidWorkflowRunRequest, match="required"):
        compile_workflow_run(
            {
                "template_id": "batch-text-localize",
                "model": QWEN_MODEL,
                "slots": {"photo": [REF_1]},
                "variables": {"text_instruction": "   "},
            },
            store,
            cfg,
            _model_backends(cfg),
        )
    _, loc_reqs = compile_workflow_run(
        {
            "template_id": "batch-text-localize",
            "model": QWEN_MODEL,
            "slots": {"photo": [REF_1]},
            "variables": {"text_instruction": "Translate all visible text into natural Japanese"},
        },
        store,
        cfg,
        _model_backends(cfg),
    )
    assert "Japanese" in loc_reqs[0]["prompt"]
    assert "<image1>" in loc_reqs[0]["prompt"]

    # 3. Custom template variables persist across reloads & reject slot-key collision
    with pytest.raises(InvalidWorkflowTemplateRequest, match="collides"):
        store.create(
            {
                "name": "Bad Collision",
                "execution_mode": "fanout",
                "required_reference_mode": "instruction",
                "slots": [{"key": "subject", "label": "Subject", "role": "source", "required": True}],
                "variables": [{"key": "subject", "label": "Conflict", "kind": "text"}],
                "shots": [{"id": "s1", "label": "S1", "prompt": "Test {{subject}}"}],
            }
        )

    custom = store.create(
        {
            "name": "Variable Custom Pack",
            "category": "creative",
            "execution_mode": "fanout",
            "required_reference_mode": "instruction",
            "produces": ["portrait"],
            "accepts": ["photo", "cutout"],
            "i18n": {"zh-CN": {"name": "自定义变量套系"}},
            "slots": [{"key": "hero", "label": "Hero", "role": "source", "required": True}],
            "variables": [
                {
                    "key": "mood",
                    "label": "Mood",
                    "kind": "select",
                    "options": [
                        {
                            "value": "Cyberpunk neon",
                            "label": "Cyberpunk neon",
                            "i18n": {"zh-CN": {"label": "赛博朋克霓虹"}},
                        },
                        {
                            "value": "Warm film",
                            "label": "Warm film",
                            "i18n": {"zh-CN": {"label": "温暖胶片"}},
                        },
                    ],
                    "default": "Warm film",
                },
                {
                    "key": "extra",
                    "label": "Extra note",
                    "kind": "text",
                    "required": False,
                },
            ],
            "shots": [
                {
                    "id": "s1",
                    "label": "Main",
                    "prompt": "Portrait of {{hero}}, {{mood}}{{#extra}}, {{extra}}{{/extra}}.",
                }
            ],
        }
    )
    reloaded = WorkflowTemplateStore(tmp_path)
    loaded = reloaded.get(custom.template_id)
    assert len(loaded.variables) == 2
    assert tuple(opt.value for opt in loaded.variables[0].options) == ("Cyberpunk neon", "Warm film")
    assert loaded.variables[0].options[0].i18n["zh-CN"]["label"] == "赛博朋克霓虹"
    assert loaded.produces == ("portrait",)
    assert loaded.accepts == ("photo", "cutout")
    assert loaded.i18n["zh-CN"]["name"] == "自定义变量套系"

    # Conditional {{#extra}} omitted when empty, expanded (with nested slot token!) when provided
    _, reqs_empty = compile_workflow_run(
        {
            "template_id": custom.template_id,
            "model": IDEOGRAM_MODEL,
            "slots": {"hero": [REF_1]},
        },
        reloaded,
        cfg,
        _model_backends(cfg),
    )
    assert reqs_empty[0]["prompt"] == "Portrait of image 1, Warm film."

    _, reqs_nested = compile_workflow_run(
        {
            "template_id": custom.template_id,
            "model": IDEOGRAM_MODEL,
            "slots": {"hero": [REF_1]},
            "variables": {
                "mood": "Cyberpunk neon",
                "extra": "keeping the smile from {{hero}}",
            },
        },
        reloaded,
        cfg,
        _model_backends(cfg),
    )
    assert (
        reqs_nested[0]["prompt"]
        == "Portrait of image 1, Cyberpunk neon, keeping the smile from image 1."
    )


def test_http_api_export_references_for_chaining_preserves_rgba(tmp_path: Path):
    cfg = _base_config(tmp_path)
    source_out = Path(cfg.output_dir)
    job_out = Path(cfg.job_output_dir)
    state_dir = tmp_path / "state"
    source_out.mkdir(parents=True)
    job_out.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True)

    catalog = catalog_for(source_out, state_dir, job_out)
    status = RuntimeStatus("serve")
    queue = SubmittedJobQueue(state_dir / "submitted-jobs.sqlite3")

    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        status,
        submitted_jobs=queue,
        job_config=cfg,
        backfill_thumbnails=False,
    ) as api:
        host, port = api.address
        base = f"http://{host}:{port}"

        code, up = _http_json(
            f"{base}/v1/edit-references?kind=source",
            method="POST",
            raw_bytes=_png_bytes((256, 256), (120, 80, 60)),
            content_type="image/png",
        )
        assert code == 201
        src_ref_id = up["reference"]["id"]

        # Submit a 1-image background removal workflow run
        code, run_body = _http_json(
            f"{base}/v1/workflow-runs",
            method="POST",
            payload={
                "name": "Product Cutout Stage 1",
                "template_id": "batch-remove-background",
                "slots": {"photo": [src_ref_id]},
            },
        )
        assert code == 202, run_body
        run_id = run_body["run"]["id"]
        job_id = run_body["run"]["items"][0]["job_id"]

        # Exporting before any job succeeds returns HTTP 400
        code, err_body = _http_json(
            f"{base}/v1/workflow-runs/{run_id}/export-references",
            method="POST",
            payload={"kind": "source"},
        )
        assert code == 400
        assert err_body is not None

        # Complete the cutout job with a real RGBA transparent PNG
        claimed = queue.claim_next()
        assert claimed is not None and claimed.job_id == job_id
        out_dir = job_out / "workflows" / run_id
        out_dir.mkdir(parents=True, exist_ok=True)
        rgba_img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
        for x in range(64, 192):
            for y in range(64, 192):
                rgba_img.putpixel((x, y), (200, 140, 80, 255))
        cutout_path = out_dir / "cutout_01.png"
        rgba_img.save(cutout_path, format="PNG")
        queue.complete(job_id, [key_of(catalog, cutout_path)])

        # Export succeeded outputs as lossless "source" references -> preserves RGBA alpha!
        code, exp_body = _http_json(
            f"{base}/v1/workflow-runs/{run_id}/export-references",
            method="POST",
            payload={"kind": "source", "item_indices": [0]},
        )
        assert code == 200, exp_body
        assert exp_body["kind"] == "source"
        assert len(exp_body["references"]) == 1
        exported = exp_body["references"][0]
        assert exported["source_item_index"] == 0
        exported_path = api.identity_references.resolve(exported["id"])
        with Image.open(exported_path) as loaded_img:
            assert loaded_img.mode == "RGBA"
            assert loaded_img.getpixel((0, 0))[3] == 0
            assert loaded_img.getpixel((128, 128))[3] == 255

        # Export as "identity" kind succeeds cleanly and out-of-range item index returns 400
        code, id_exp = _http_json(
            f"{base}/v1/workflow-runs/{run_id}/export-references",
            method="POST",
            payload={"kind": "identity"},
        )
        assert code == 200
        assert len(id_exp["references"]) == 1

        code, _ = _http_json(
            f"{base}/v1/workflow-runs/{run_id}/export-references",
            method="POST",
            payload={"kind": "source", "item_indices": [99]},
        )
        assert code == 400

        # Run payload preserves declarative produces tags for chaining
        code, fetched_run = _http_json(f"{base}/v1/workflow-runs/{run_id}")
        assert code == 200
        assert "cutout" in fetched_run["run"]["produces"]

        # Import catalog images directly into workflow references (server-side, preserves RGBA)
        catalog_record = catalog.resolve_key(key_of(catalog, cutout_path))
        code, imported = _http_json(
            f"{base}/v1/workflow-references/from-images",
            method="POST",
            payload={
                "image_ids": [catalog_record.image_id, "missing-image-id"],
                "kind": "source",
            },
        )
        assert code == 200, imported
        assert imported["kind"] == "source"
        assert len(imported["references"]) == 1
        assert imported["references"][0]["source_image_id"] == catalog_record.image_id
        assert imported["skipped_ids"] == ["missing-image-id"]
        imp_path = api.identity_references.resolve(imported["references"][0]["id"])
        with Image.open(imp_path) as loaded_img:
            assert loaded_img.mode == "RGBA"
            assert loaded_img.getpixel((0, 0))[3] == 0

        code, _ = _http_json(
            f"{base}/v1/workflow-references/from-images",
            method="POST",
            payload={"image_ids": ["nonexistent"], "kind": "source"},
        )
        assert code == 400


def test_builtin_catalog_has_complete_i18n_tags_and_preview_dimensions(tmp_path: Path):
    for tpl in BUILTIN_TEMPLATES:
        assert tpl.produces, f"{tpl.template_id} missing produces tags"
        assert tpl.accepts, f"{tpl.template_id} missing accepts tags"
        assert tpl.i18n.get("zh-CN", {}).get("name"), f"{tpl.template_id} missing zh-CN name"
        assert tpl.i18n.get("zh-CN", {}).get("description"), f"{tpl.template_id} missing zh-CN description"
        for slot in tpl.slots:
            assert slot.i18n.get("zh-CN", {}).get("label"), f"{tpl.template_id}.{slot.key} missing zh-CN label"
        for var in tpl.variables:
            assert var.i18n.get("zh-CN", {}).get("label"), f"{tpl.template_id}.{var.key} missing zh-CN label"
            for opt in var.options:
                assert opt.label and opt.value
                assert opt.i18n.get("zh-CN", {}).get("label"), f"{tpl.template_id}.{var.key} option missing zh-CN label"
        for shot in tpl.shots:
            assert shot.i18n.get("zh-CN", {}).get("label"), f"{tpl.template_id}.{shot.shot_id} missing zh-CN label"

    cfg = _base_config(tmp_path)
    store = WorkflowTemplateStore(tmp_path)
    preview = preview_workflow_run(
        {
            "template_id": "ecommerce-product-scenes",
            "model": IDEOGRAM_MODEL,
            "slots": {"product": [REF_1]},
        },
        store,
        cfg,
        _model_backends(cfg),
    )
    assert preview["items"][0]["width"] == 1024
    assert preview["items"][0]["height"] == 1024
    assert preview["items"][1]["width"] == 1024
    assert preview["items"][1]["height"] == 1280
    assert preview["items"][2]["width"] == 1280
    assert preview["items"][2]["height"] == 1024
    assert preview["items"][0]["use_source_size"] is False





def test_workflow_run_history_keeps_runs_with_active_jobs(tmp_path):
    from imago.workflow_runs import WORKFLOW_RUN_STORE_VERSION, WorkflowRunStore

    store = WorkflowRunStore(tmp_path)
    for index in range(4):
        store.create({
            "schema": WORKFLOW_RUN_STORE_VERSION,
            "id": f"{index:032x}",
            "created_at": f"2026-12-23T00:00:0{index}Z",
            "items": [{"job_id": f"job-{index}"}],
        })
    # Two runs exceed a limit of two; the oldest still has a job queued, so
    # the next two go instead.
    assert store.retention_candidates({"job-0"}, limit=2) == [f"{1:032x}", f"{2:032x}"]
    assert store.job_ids(store.get(f"{3:032x}")) == {"job-3"}


def test_every_execution_mode_has_an_item_source():
    from imago import workflow_runs, workflow_templates

    assert set(workflow_runs._ITEM_SOURCES) == workflow_templates.EXECUTION_MODES


def test_reference_export_requests_are_parsed_strictly():
    from imago.workflow_runs import InvalidWorkflowRunRequest, parse_reference_export

    assert parse_reference_export(None) == ("source", None)
    assert parse_reference_export({"kind": "identity", "item_indices": [2, 0, 2]}) == ("identity", [2, 0])
    for payload, message in (
        ([], "JSON object"),
        ({"kind": "mask"}, "kind must be"),
        ({"item_indices": []}, "non-empty list"),
        ({"item_indices": [1, True]}, "non-negative integers"),
        ({"item_indices": [-1]}, "non-negative integers"),
    ):
        with pytest.raises(InvalidWorkflowRunRequest, match=message):
            parse_reference_export(payload)


def test_workflow_run_promote_and_retry_failed_endpoints(tmp_path: Path):
    cfg = _base_config(tmp_path)
    sv2 = cfg.resolve_seedvr2()
    for asset in (
        Path(sv2.model_dir) / sv2.dit_model,
        Path(sv2.model_dir) / sv2.vae_model,
        tmp_path / "models" / "upscale_models" / cfg.upscale_model_name,
        tmp_path / "models" / "upscale_models" / cfg.blend_upscale_model_name,
    ):
        asset.parent.mkdir(parents=True, exist_ok=True)
        asset.write_bytes(b"0")
    source_out = Path(cfg.output_dir)
    job_out = Path(cfg.job_output_dir)
    state_dir = tmp_path / "state"
    source_out.mkdir(parents=True)
    job_out.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True)

    catalog = catalog_for(source_out, state_dir, job_out)
    status = RuntimeStatus("serve")
    queue = SubmittedJobQueue(state_dir / "submitted-jobs.sqlite3")

    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        status,
        submitted_jobs=queue,
        job_config=cfg,
        backfill_thumbnails=False,
    ) as api:
        host, port = api.address
        base = f"http://{host}:{port}"

        code, uploaded = _http_json(
            f"{base}/v1/edit-references?kind=source",
            method="POST",
            raw_bytes=_png_bytes(),
            content_type="image/png",
        )
        assert code == 201
        ref_id = uploaded["reference"]["id"]

        # Create a 2-shot draft workflow run
        code, created = _http_json(
            f"{base}/v1/workflow-runs",
            method="POST",
            payload={
                "template_id": "wedding-portrait-set",
                "model": IDEOGRAM_MODEL,
                "slots": {"subject": [ref_id]},
                "shots": [
                    {"id": "s1", "label": "Shot 1", "prompt": "Portrait of {{subject}} in daylight.", "enabled": True},
                    {"id": "s2", "label": "Shot 2", "prompt": "Portrait of {{subject}} at sunset.", "enabled": True},
                ],
                "settings": {"draft": True},
            },
        )
        assert code == 202, created
        run_id = created["run"]["id"]
        assert all(item["draft"] is True for item in created["run"]["items"])

        # Complete item 0 as a succeeded draft on disk, and fail item 1
        job0 = queue.claim_next()
        assert job0 is not None
        out0 = job_out / "workflows" / run_id / "wf_draft_0.png"
        out0.parent.mkdir(parents=True)
        out0.write_bytes(_png_bytes())
        queue.complete(job0.job_id, [key_of(catalog, out0)])

        job1 = queue.claim_next()
        assert job1 is not None
        queue.fail(job1.job_id, "transient error")

        # Promote succeeded draft item(s) to 4K
        code, promoted = _http_json(
            f"{base}/v1/workflow-runs/{run_id}/promote",
            method="POST",
            payload={"enhancement": {"preset": "seedvr2-blend"}},
        )
        assert code == 202, promoted
        assert len(promoted["promoted_job_ids"]) == 1
        item0 = promoted["run"]["items"][0]
        assert len(item0["promoted_jobs"]) == 1
        assert item0["promoted_jobs"][0]["job_id"] == promoted["promoted_job_ids"][0]
        assert item0["promoted_jobs"][0]["state"] == "queued"

        # Retry all failed items in one click
        code, retried = _http_json(
            f"{base}/v1/workflow-runs/{run_id}/retry-failed",
            method="POST",
            payload={},
        )
        assert code == 202, retried
        assert retried["retried_indices"] == [1]
        item1 = retried["run"]["items"][1]
        assert item1["state"] == "queued"
        assert item1["attempts"] == 2
        assert item1["job_id"] != job1.job_id


def test_builtin_template_previews_assets_http_and_capability_routing(tmp_path: Path):
    from imago.workflow_templates import resolve_template_preview_path

    # 1. Every built-in template ships valid <=480px WebP preview assets on disk
    assert len(BUILTIN_TEMPLATES) >= 21
    for tpl in BUILTIN_TEMPLATES:
        assert tpl.preview is not None, f"{tpl.template_id} missing preview manifest"
        frame_objs = [
            f
            for f in (
                tpl.preview.before,
                tpl.preview.after,
                tpl.preview.input,
                *tpl.preview.frames,
            )
            if f is not None
        ]
        assert frame_objs, f"{tpl.template_id} preview has no frames"
        for filename in dict.fromkeys(f.file for f in frame_objs):
            path, content_type = resolve_template_preview_path(tpl.template_id, filename)
            assert content_type == "image/webp"
            with Image.open(path) as img:
                assert max(img.size) <= 480
                if tpl.template_id == "batch-remove-background" and filename == "after.webp":
                    assert img.mode == "RGBA"
                    alpha_min, alpha_max = img.getchannel("A").getextrema()
                    assert alpha_min < 255 and alpha_max > 0

    # Traversal and invalid preview filenames are rejected
    with pytest.raises(WorkflowTemplateNotFoundError):
        resolve_template_preview_path("wedding-portrait-set", "../01-portraits.json")
    with pytest.raises(WorkflowTemplateNotFoundError):
        resolve_template_preview_path("nonexistent-template", "after.webp")

    # 2. Capability-driven routing prefers vision_conditioned & matching toggles
    cfg = _base_config(tmp_path)
    store = WorkflowTemplateStore(tmp_path)
    eligible = [IDEOGRAM_MODEL, QWEN_MODEL]
    model_backends = {
        IDEOGRAM_MODEL: {
            "backend_params": ["snapback", "magic_prompt"],
            "reference_modes": [
                {"id": "instruction", "vision_conditioned": False},
            ],
        },
        QWEN_MODEL: {
            "backend_params": [],
            "reference_modes": [
                {"id": "instruction", "vision_conditioned": True},
                {"id": "remove_background", "vision_conditioned": True},
            ],
        },
    }
    cutout_tpl = store.get("batch-remove-background")
    assert cutout_tpl.defaults.get("draft") is False
    assert recommend_model_for_template(cutout_tpl, [QWEN_MODEL], model_backends) == QWEN_MODEL
    # Toggle-enabled template prefers backend declaring the toggle (snapback)
    localize_tpl = store.get("batch-text-localize")
    assert recommend_model_for_template(localize_tpl, eligible, model_backends) == IDEOGRAM_MODEL
    # Open-ended instruction template without special toggles prefers vision_conditioned
    batch_tpl = store.get("prompt-file-reference-batch")
    assert batch_tpl.required_reference_mode == "instruction"
    assert recommend_model_for_template(batch_tpl, eligible, model_backends) == QWEN_MODEL

    # 3. HTTP endpoint serves WebP previews with immutable caching and 404 on unknown files
    source_out = Path(cfg.output_dir)
    job_out = Path(cfg.job_output_dir)
    state_dir = tmp_path / "state"
    source_out.mkdir(parents=True)
    job_out.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True)
    catalog = catalog_for(source_out, state_dir, job_out)
    status = RuntimeStatus("serve")
    queue = SubmittedJobQueue(state_dir / "submitted-jobs.sqlite3")

    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        status,
        submitted_jobs=queue,
        job_config=cfg,
        backfill_thumbnails=False,
    ) as api:
        host, port = api.address
        base = f"http://{host}:{port}"

        req = Request(
            f"{base}/v1/workflow-templates/structure-restyling-set/previews/shot1.webp",
            method="GET",
        )
        with urlopen(req, timeout=10) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/webp"
            assert "immutable" in (resp.headers.get("Cache-Control") or "")
            assert len(resp.read()) > 100

        with pytest.raises(HTTPError) as exc_info:
            urlopen(
                f"{base}/v1/workflow-templates/structure-restyling-set/previews/missing.webp",
                timeout=10,
            )
        assert exc_info.value.code == 404


def test_custom_workflow_template_preview_save_serve_preserve_and_delete(tmp_path: Path):
    cfg = _base_config(tmp_path)
    source_out = Path(cfg.output_dir)
    job_out = Path(cfg.job_output_dir)
    state_dir = tmp_path / "state"
    source_out.mkdir(parents=True)
    job_out.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True)

    # Create 2 catalog images to act as run outputs
    (job_out / "create" / "2026-12").mkdir(parents=True)
    img1_path = job_out / "create" / "2026-12" / "preview_out_1.png"
    img2_path = job_out / "create" / "2026-12" / "preview_out_2.png"
    img1_path.write_bytes(_png_bytes((960, 1200), (40, 120, 210)))
    img2_path.write_bytes(_png_bytes((960, 1200), (210, 90, 60)))

    catalog = catalog_for(source_out, state_dir, job_out)
    catalog.reconcile()
    rec1 = catalog.resolve_key(key_of(catalog, img1_path))
    rec2 = catalog.resolve_key(key_of(catalog, img2_path))
    assert rec1 is not None and rec2 is not None

    status = RuntimeStatus("serve")
    queue = SubmittedJobQueue(state_dir / "submitted-jobs.sqlite3")

    with HttpApiServer(
        "127.0.0.1",
        0,
        catalog,
        status,
        submitted_jobs=queue,
        job_config=cfg,
        backfill_thumbnails=False,
    ) as api:
        host, port = api.address
        base = f"http://{host}:{port}"

        # Built-in template preview mutation is rejected with 409
        code, _ = _http_json(
            f"{base}/v1/workflow-templates/wedding-portrait-set/preview",
            method="POST",
            payload={"kind": "single", "after_image_id": rec1.image_id},
        )
        assert code == 409

        # Create a custom template
        code, created = _http_json(
            f"{base}/v1/workflow-templates",
            method="POST",
            payload={
                "name": "Custom Visual Pack",
                "category": "portrait-set",
                "execution_mode": "fanout",
                "required_reference_mode": "instruction",
                "slots": [{"key": "subject", "label": "Subject", "role": "source", "required": True}],
                "shots": [
                    {"id": "s1", "label": "Look 1", "prompt": "Editorial portrait of {{subject}}."},
                    {"id": "s2", "label": "Look 2", "prompt": "Outdoor portrait of {{subject}}."},
                ],
            },
        )
        assert code == 201
        tpl_id = created["template"]["id"]
        assert created["template"].get("preview") is None

        # Save a multi-shot preview from the two catalog images
        code, saved = _http_json(
            f"{base}/v1/workflow-templates/{tpl_id}/preview",
            method="POST",
            payload={
                "kind": "multi_shot",
                "image_ids": [rec1.image_id, rec2.image_id],
                "labels": ["Look 1", "Look 2"],
            },
        )
        assert code == 200, saved
        preview = saved["template"]["preview"]
        assert preview["kind"] == "multi_shot"
        assert preview["aspect_ratio"] == "4:5"
        assert len(preview["frames"]) == 2
        first_file = preview["frames"][0]["file"]

        # Generated WebP preview is served via GET .../previews/{file} and resized <= 480px
        with urlopen(f"{base}/v1/workflow-templates/{tpl_id}/previews/{first_file}", timeout=10) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/webp"
            raw_webp = resp.read()
        with Image.open(io.BytesIO(raw_webp)) as thumb:
            assert max(thumb.size) == 480

        # Updating template text fields via PUT preserves the saved preview
        code, updated = _http_json(
            f"{base}/v1/workflow-templates/{tpl_id}",
            method="PUT",
            payload={
                "name": "Custom Visual Pack v2",
                "category": "portrait-set",
                "execution_mode": "fanout",
                "required_reference_mode": "instruction",
                "slots": [{"key": "subject", "label": "Subject", "role": "source", "required": True}],
                "shots": [
                    {"id": "s1", "label": "Look 1", "prompt": "Editorial portrait of {{subject}}."},
                    {"id": "s2", "label": "Look 2", "prompt": "Outdoor portrait of {{subject}}."},
                ],
            },
        )
        assert code == 200, updated
        assert updated["template"]["preview"]["frames"][0]["file"] == first_file

        # Deleting the preview clears metadata and removes the WebP file
        code, cleared = _http_json(
            f"{base}/v1/workflow-templates/{tpl_id}/preview",
            method="DELETE",
        )
        assert code == 200, cleared
        assert cleared["template"].get("preview") is None
        with pytest.raises(HTTPError) as exc_info:
            urlopen(f"{base}/v1/workflow-templates/{tpl_id}/previews/{first_file}", timeout=10)
        assert exc_info.value.code == 404


def _template(template_id: str) -> dict:
    return {
        "id": template_id, "name": "Portrait", "category": "creative",
        "execution_mode": "fanout", "required_reference_mode": "instruction",
        "slots": [{"key": "hero", "label": "Hero", "role": "source", "required": True}],
        "shots": [{"id": "s1", "label": "S1", "prompt": "A portrait of {{hero}}"}],
    }


def test_a_template_store_that_cannot_write_keeps_what_is_on_disk(tmp_path, monkeypatch):
    store = WorkflowTemplateStore(tmp_path)
    kept = store.create(_template("kept"))

    def disk_full(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(workflow_templates_module, "write_json_store", disk_full)
    with pytest.raises(OSError):
        store.create(_template("lost"))
    with pytest.raises(OSError):
        store.delete("kept")
    with pytest.raises(OSError):
        store.update("kept", {**_template("kept"), "name": "Renamed"})
    monkeypatch.undo()

    assert {tpl.template_id for tpl in store.list_all()} >= {"kept"}
    with pytest.raises(WorkflowTemplateNotFoundError):
        store.get("lost")
    assert store.get("kept") == kept
    reopened = WorkflowTemplateStore(tmp_path)
    assert reopened.get("kept") == kept
    with pytest.raises(WorkflowTemplateNotFoundError):
        reopened.get("lost")


def test_a_superseded_preview_never_removes_the_stored_one(tmp_path):
    store = WorkflowTemplateStore(tmp_path)
    store.create(_template("shots"))
    image = tmp_path / "image.png"
    Image.new("RGB", (64, 80), (10, 20, 30)).save(image)

    first = store.set_preview("shots", kind="single", after_path=image)
    second = store.set_preview("shots", kind="single", after_path=image)

    folder = store.preview_root / "shots"
    assert {path.name for path in folder.iterdir()} == {second.preview.after.file}
    assert first.preview.after.file != second.preview.after.file

    store.clear_preview("shots")
    assert not folder.exists()
