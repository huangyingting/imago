"""Tests for conversational multi-turn image editing sessions (/v1/edit-sessions)."""

from __future__ import annotations

import io
import json
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from PIL import Image, PngImagePlugin

from imago.http_api import HttpApiServer
from imago.image_catalog import ImageCatalog
from imago.jobs import JobNotFoundError, SubmittedJobQueue
from imago.metadata import PNG_KEY, SCHEMA, SCHEMA_VERSION
from imago.runtime_status import RuntimeStatus
from imago.workflow_config import WorkflowConfig
from gallery_layout import catalog_for, key_of


IDEOGRAM_MODEL = "ideogram46/ideogram_4.6_bf16.safetensors"
QWEN_MODEL = "qwen_image/qwen-image-2.1__bf16.safetensors"


def _png_bytes(
    size: tuple[int, int] = (512, 512),
    color: tuple[int, int, int] = (100, 140, 200),
    *,
    manifest: dict | None = None,
) -> bytes:
    buf = io.BytesIO()
    pnginfo = None
    if manifest is not None:
        pnginfo = PngImagePlugin.PngInfo()
        pnginfo.add_text(PNG_KEY, json.dumps(manifest))
    Image.new("RGB", size, color).save(buf, format="PNG", pnginfo=pnginfo)
    return buf.getvalue()


def _base_config(tmp_path: Path) -> WorkflowConfig:
    model_root = tmp_path / "models"
    stub_files = [
        f"diffusion_models/{IDEOGRAM_MODEL}",
        f"diffusion_models/{QWEN_MODEL}",
        "text_encoders/qwen3-vl-8b__bf16.safetensors",
        "text_encoders/qwen3-4b__bf16.safetensors",
        "text_encoders/qwen3-4b.tokenizer.json",
        "vae/qwen-image-64ch-rgba__f32.safetensors",
        "vae/flux2-vae__f32.safetensors",
        "vae/qwen-image-16ch__bf16.safetensors",
        "vae/flux1-ae__f32.safetensors",
    ]
    for rel in stub_files:
        path = model_root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"stub")
    return WorkflowConfig(prompt_adherence_strength=0.0, 
        model_root=str(model_root),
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
    data = raw_bytes if raw_bytes is not None else (
        json.dumps(payload).encode("utf-8") if payload is not None else None
    )
    headers = {"Content-Type": content_type} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=10) as resp:
            body = resp.read()
            return resp.status, json.loads(body.decode("utf-8")) if body else None
    except HTTPError as exc:
        body = exc.read()
        return exc.code, json.loads(body.decode("utf-8")) if body else None


def test_edit_session_multi_turn_branching_extra_refs_and_promotion(tmp_path: Path):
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

        # Upload source photo and an extra reference photo
        code, up_src = _http_json(
            f"{base}/v1/edit-references?kind=source",
            method="POST",
            raw_bytes=_png_bytes((1536, 1024), (80, 120, 160)),
            content_type="image/png",
        )
        assert code == 201
        src_ref = up_src["reference"]["id"]

        code, up_extra = _http_json(
            f"{base}/v1/edit-references?kind=source",
            method="POST",
            raw_bytes=_png_bytes((512, 512), (200, 80, 80)),
            content_type="image/png",
        )
        assert code == 201
        extra_ref = up_extra["reference"]["id"]

        # 1. Create conversational edit session
        code, created = _http_json(
            f"{base}/v1/edit-sessions",
            method="POST",
            payload={
                "title": "Evening jacket test",
                "source_reference_id": src_ref,
                "model": IDEOGRAM_MODEL,
                "reference_resolution": 1536,
            },
        )
        assert code == 201, created
        session = created["session"]
        session_id = session["id"]
        assert session["source_reference_id"] == src_ref
        assert session["source_width"] == 1536
        assert session["source_height"] == 1024
        assert session["base_recovered"] is False
        assert session["model"] == IDEOGRAM_MODEL
        assert session["mode"] == "instruction"
        assert session["output_subdir"] == f"edits/{session_id}"
        assert session["turns"] == []

        # 2. Submit Turn 0 against the original source photo
        code, t0_body = _http_json(
            f"{base}/v1/edit-sessions/{session_id}/turns",
            method="POST",
            payload={
                "instruction": "Change the sky in {{source}} to golden hour sunset.",
                "seed": 42,
            },
        )
        assert code == 202
        t0 = t0_body["turn"]
        assert t0["index"] == 0
        assert t0["parent_turn_id"] is None
        assert t0["draft"] is True
        assert t0["compiled_prompt"] == "Change the sky in image 1 to golden hour sunset."
        assert t0["state"] == "queued"

        # Attempting to chain from Turn 0 before it finishes fails with 400
        code, _ = _http_json(
            f"{base}/v1/edit-sessions/{session_id}/turns",
            method="POST",
            payload={
                "instruction": "Now add warm café bokeh lights.",
                "parent_turn_id": t0["id"],
            },
        )
        assert code == 400

        # Complete Turn 0 with a base-resolution output PNG
        claimed0 = queue.claim_next()
        assert claimed0 is not None and claimed0.job_id == t0["job_id"]
        assert claimed0.config_snapshot["draft"] is True
        out_dir = job_out / "edits" / session_id
        out_dir.mkdir(parents=True, exist_ok=True)
        t0_path = out_dir / "turn0.png"
        t0_path.write_bytes(_png_bytes((1536, 1024), (220, 140, 80)))
        queue.complete(claimed0.job_id, [key_of(catalog, t0_path)])

        # 3. Submit Turn 1 chained from Turn 0 with an extra reference attachment
        code, t1_body = _http_json(
            f"{base}/v1/edit-sessions/{session_id}/turns",
            method="POST",
            payload={
                "instruction": "Keep {{source}} intact and dress the subject in the jacket from {{ref2}}.",
                "parent_turn_id": t0["id"],
                "extra_reference_ids": [extra_ref],
                "model": QWEN_MODEL,
                "seed": 43,
            },
        )
        assert code == 202
        t1 = t1_body["turn"]
        assert t1["index"] == 1
        assert t1["parent_turn_id"] == t0["id"]
        assert t1["extra_reference_ids"] == [extra_ref]
        # Turn 0 output was automatically ingested as a reusable source reference
        t0_refreshed = t1_body["session"]["turns"][0]
        assert t0_refreshed["result_reference_id"]
        assert t1["input_reference_id"] == t0_refreshed["result_reference_id"]
        # Prompt placeholders resolved using Qwen's prompt_reference_template ("<imageN>")
        assert "<image1>" in t1["compiled_prompt"]
        assert "<image2>" in t1["compiled_prompt"]

        # 4. Branch Turn 2 directly from Turn 0 (sibling of Turn 1)
        code, t2_body = _http_json(
            f"{base}/v1/edit-sessions/{session_id}/turns",
            method="POST",
            payload={
                "instruction": "Turn the scene into moody rain at night.",
                "parent_turn_id": t0["id"],
                "seed": 44,
            },
        )
        assert code == 202
        t2 = t2_body["turn"]
        assert t2["parent_turn_id"] == t0["id"]
        assert t2["input_reference_id"] == t0_refreshed["result_reference_id"]

        # 5. Promote succeeded Turn 0 to final 4K output
        code, promo = _http_json(
            f"{base}/v1/edit-sessions/{session_id}/turns/{t0['id']}/promote",
            method="POST",
            payload={},
        )
        assert code == 202
        assert promo["job"]["state"] == "queued"
        t0_after = promo["session"]["turns"][0]
        assert len(t0_after["promoted_jobs"]) == 1
        assert t0_after["promoted_jobs"][0]["job_id"] == promo["job"]["id"]

        # Promoting unfinished Turn 1 returns 400
        code, _ = _http_json(
            f"{base}/v1/edit-sessions/{session_id}/turns/{t1['id']}/promote",
            method="POST",
            payload={},
        )
        assert code == 400

        # 6. References owned by the session are protected from pruning
        protected = api.edit_sessions.protected_reference_ids()
        assert src_ref in protected
        assert extra_ref in protected
        assert t0_refreshed["result_reference_id"] in protected

        # 7. List sessions returns summary without turns; detail returns turns
        code, listed = _http_json(f"{base}/v1/edit-sessions")
        assert code == 200
        assert len(listed["sessions"]) == 1
        assert listed["sessions"][0]["id"] == session_id
        assert listed["sessions"][0]["turn_count"] == 3
        assert "turns" not in listed["sessions"][0]

        # 7b. PATCH renames the session and validates input cleanly
        code, renamed = _http_json(
            f"{base}/v1/edit-sessions/{session_id}",
            method="PATCH",
            payload={"title": "Rainy portrait study"},
        )
        assert code == 200
        assert renamed["session"]["title"] == "Rainy portrait study"
        code, fetched = _http_json(f"{base}/v1/edit-sessions/{session_id}")
        assert code == 200
        assert fetched["session"]["title"] == "Rainy portrait study"

        for bad_payload in ({"title": "   "}, {"title": "ok", "extra": 1}, {}):
            code, _ = _http_json(
                f"{base}/v1/edit-sessions/{session_id}",
                method="PATCH",
                payload=bad_payload,
            )
            assert code == 400
        code, _ = _http_json(
            f"{base}/v1/edit-sessions/nonexistent-id",
            method="PATCH",
            payload={"title": "Nope"},
        )
        assert code == 404
        code, _ = _http_json(
            f"{base}/v1/status",
            method="PATCH",
            payload={"title": "Wrong route"},
        )
        assert code == 405

        # 8. Delete session removes it cleanly
        code, _ = _http_json(f"{base}/v1/edit-sessions/{session_id}", method="DELETE")
        assert code == 204
        code, _ = _http_json(f"{base}/v1/edit-sessions/{session_id}")
        assert code == 404


def test_edit_session_recovers_pre_upscale_base_from_promoted_gallery_image(
    tmp_path: Path,
):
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

    create = job_out / "create" / "2026-12"
    create.mkdir(parents=True)

    # Seed a completed 1280x960 draft job in the store
    draft_job = queue.submit(
        {"prompt": "Studio portrait", "draft": True, "params": {"seed": 7}},
        cfg,
    )
    claimed = queue.claim_next()
    assert claimed is not None and claimed.job_id == draft_job.job_id
    draft_path = create / "draft_base.png"
    draft_path.write_bytes(_png_bytes((1280, 960), (60, 90, 130)))
    queue.complete(draft_job.job_id, [key_of(catalog, draft_path)])

    # Write a 4K promoted gallery image whose manifest points back to draft_job.job_id
    promoted_path = create / "promoted_4k.png"
    promoted_path.write_bytes(
        _png_bytes(
            (3840, 2880),
            (65, 95, 135),
            manifest={
                "schema": SCHEMA,
                "schema_version": SCHEMA_VERSION,
                "promoted_from": draft_job.job_id,
            },
        )
    )
    promoted_record = catalog.resolve_key(key_of(catalog, promoted_path))
    assert promoted_record is not None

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

        code, created = _http_json(
            f"{base}/v1/edit-sessions",
            method="POST",
            payload={"source_image_id": promoted_record.image_id},
        )
        assert code == 201
        session = created["session"]
        # Automatically recovered the 1280x960 pre-upscale draft PNG instead of re-editing the 4K image!
        assert session["base_recovered"] is True
        assert session["recovered_from_job_id"] == draft_job.job_id
        assert session["source_width"] == 1280
        assert session["source_height"] == 960
        assert session["original_width"] == 3840
        assert session["original_height"] == 2880
        assert session["source_image_id"] == promoted_record.image_id


def test_edit_session_4k_downscale_fallback_multihop_retry_and_missing_image(
    tmp_path: Path,
):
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

    create = job_out / "create" / "2026-12"
    create.mkdir(parents=True)

    # 1. Standalone 4K JPEG with NO draft lineage -> automatic Lanczos downscale <= 2048px
    standalone_4k = create / "standalone_4k.jpg"
    Image.new("RGB", (4096, 3072), (80, 120, 160)).save(standalone_4k, format="JPEG")

    # 2. Two-hop promoted lineage: draft -> hop1 -> hop2
    draft_job = queue.submit(
        {"prompt": "Base portrait", "draft": True, "params": {"seed": 1}},
        cfg,
    )
    queue.claim_next()
    draft_path = create / "hop_draft.png"
    draft_path.write_bytes(_png_bytes((1024, 1024), (90, 90, 90)))
    queue.complete(draft_job.job_id, [key_of(catalog, draft_path)])

    hop1_job = queue.submit(
        {"prompt": "Hop 1", "draft": False, "params": {"seed": 2}},
        cfg,
    )
    queue.claim_next()
    hop1_path = create / "hop1.png"
    hop1_path.write_bytes(
        _png_bytes(
            (2048, 2048),
            (95, 95, 95),
            manifest={
                "schema": SCHEMA,
                "schema_version": SCHEMA_VERSION,
                "promoted_from": draft_job.job_id,
            },
        )
    )
    queue.complete(hop1_job.job_id, [key_of(catalog, hop1_path)])

    hop2_path = create / "hop2_4k.png"
    hop2_path.write_bytes(
        _png_bytes(
            (4096, 4096),
            (100, 100, 100),
            manifest={
                "schema": SCHEMA,
                "schema_version": SCHEMA_VERSION,
                "promoted_from": hop1_job.job_id,
            },
        )
    )

    # 3. Gallery record whose backing file was deleted after indexing -> clean 404
    deleted_path = create / "vanished.png"
    deleted_path.write_bytes(_png_bytes((512, 512), (40, 40, 40)))
    catalog.reconcile()
    standalone_record = catalog.resolve_key(key_of(catalog, standalone_4k))
    hop2_record = catalog.resolve_key(key_of(catalog, hop2_path))
    deleted_record = catalog.resolve_key(key_of(catalog, deleted_path))
    assert standalone_record is not None
    assert hop2_record is not None
    assert deleted_record is not None
    deleted_path.unlink()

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

        # Standalone 4K downscales cleanly without recovery
        code, created = _http_json(
            f"{base}/v1/edit-sessions",
            method="POST",
            payload={"source_image_id": standalone_record.image_id},
        )
        assert code == 201, created
        sess = created["session"]
        assert sess["base_recovered"] is False
        assert sess["source_downscaled"] is True
        assert sess["original_width"] == 4096
        assert sess["original_height"] == 3072
        assert max(sess["source_width"], sess["source_height"]) <= 2048
        assert sess["source_quality"]["metrics"]["source_width"] == 4096
        assert sess["source_quality"]["metrics"]["source_height"] == 3072

        # Submit Turn 0 and retry non-destructively via POST .../turns/<id>/retry
        code, t0_body = _http_json(
            f"{base}/v1/edit-sessions/{sess['id']}/turns",
            method="POST",
            payload={
                "instruction": "Make the lighting dramatic neon",
                "model": QWEN_MODEL,
                "seed": 111,
            },
        )
        assert code == 202, t0_body
        t0 = t0_body["turn"]
        assert t0["chain_depth"] == 1
        assert t0["retried_from_turn_id"] is None

        code, retry_body = _http_json(
            f"{base}/v1/edit-sessions/{sess['id']}/turns/{t0['id']}/retry",
            method="POST",
            payload={"seed": 222},
        )
        assert code == 202, retry_body
        t1 = retry_body["turn"]
        assert t1["id"] != t0["id"]
        assert t1["index"] == 1
        assert t1["parent_turn_id"] == t0["parent_turn_id"]
        assert t1["retried_from_turn_id"] == t0["id"]
        assert t1["chain_depth"] == 1
        assert t1["seed"] == 222
        assert len(retry_body["session"]["turns"]) == 2

        # Multi-hop lineage walks hop2 -> hop1 -> draft
        code, multi = _http_json(
            f"{base}/v1/edit-sessions",
            method="POST",
            payload={"source_image_id": hop2_record.image_id},
        )
        assert code == 201, multi
        assert multi["session"]["base_recovered"] is True
        assert multi["session"]["recovered_from_job_id"] == draft_job.job_id
        assert multi["session"]["source_width"] == 1024
        assert multi["session"]["source_height"] == 1024

        # Vanished gallery image file returns clean 404 image_not_found
        code, missing = _http_json(
            f"{base}/v1/edit-sessions",
            method="POST",
            payload={"source_image_id": deleted_record.image_id},
        )
        assert code == 404, missing
        assert missing["error"]["code"] == "image_not_found"


def test_snapback_masked_composite_and_region_description(tmp_path: Path):
    import numpy as np
    import torch
    from imago.snapback import describe_mask_region, masked_composite

    # Build a 64x64 mask with a white box painted in the upper-left quadrant
    mask_arr = np.zeros((64, 64), dtype=np.uint8)
    mask_arr[4:28, 6:30] = 255
    mask_path = tmp_path / "mask.png"
    Image.fromarray(mask_arr, mode="L").save(mask_path)

    cue = describe_mask_region(mask_path)
    assert cue is not None
    assert "upper-left" in cue

    # Full-white and all-black masks produce no spatial cue
    full_path = tmp_path / "full.png"
    Image.fromarray(np.full((32, 32), 255, dtype=np.uint8), mode="L").save(full_path)
    empty_path = tmp_path / "empty.png"
    Image.fromarray(np.zeros((32, 32), dtype=np.uint8), mode="L").save(empty_path)
    assert describe_mask_region(full_path) is None
    assert describe_mask_region(empty_path) is None

    # Source is solid blue (0, 0, 1); edited is solid red (1, 0, 0).
    # Outside the painted mask (far from boundary) MUST stay 100% source blue;
    # inside the painted mask center MUST become edited red.
    source = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
    source[..., 2] = 1.0
    edited = torch.zeros((1, 64, 64, 3), dtype=torch.float32)
    edited[..., 0] = 1.0

    blended = masked_composite(source, edited, mask_path, feather=4, shade_match=False)
    assert blended.shape == source.shape
    # Far outside painted mask (bottom-right) is untouched source
    assert torch.allclose(blended[0, 50, 50], source[0, 50, 50], atol=1e-5)
    # Deep inside painted mask is edited red
    assert torch.allclose(blended[0, 16, 18], edited[0, 16, 18], atol=1e-3)

    # Empty or full mask leaves edited untouched (no-op safeguard)
    assert torch.allclose(masked_composite(source, edited, empty_path), edited)
    assert torch.allclose(masked_composite(source, edited, full_path), edited)


def test_edit_session_masked_turn_attaches_edit_mask_and_preserves_on_retry(tmp_path: Path):
    import numpy as np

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

        code, up_src = _http_json(
            f"{base}/v1/edit-references?kind=source",
            method="POST",
            raw_bytes=_png_bytes((512, 512), (90, 110, 130)),
            content_type="image/png",
        )
        assert code == 201
        src_ref = up_src["reference"]["id"]

        # Upload painted mask with white box in lower-right
        mask_arr = np.zeros((512, 512), dtype=np.uint8)
        mask_arr[300:480, 300:480] = 255
        buf = io.BytesIO()
        Image.fromarray(mask_arr, mode="L").save(buf, format="PNG")
        code, up_mask = _http_json(
            f"{base}/v1/edit-references?kind=mask",
            method="POST",
            raw_bytes=buf.getvalue(),
            content_type="image/png",
        )
        assert code == 201
        mask_ref = up_mask["reference"]["id"]

        code, created = _http_json(
            f"{base}/v1/edit-sessions",
            method="POST",
            payload={"source_reference_id": src_ref, "model": QWEN_MODEL},
        )
        assert code == 201
        sess_id = created["session"]["id"]

        code, t0_body = _http_json(
            f"{base}/v1/edit-sessions/{sess_id}/turns",
            method="POST",
            payload={
                "instruction": "Add a red ceramic vase",
                "mask_reference_id": mask_ref,
                "seed": 501,
            },
        )
        assert code == 202, t0_body
        t0 = t0_body["turn"]
        assert t0["mask_reference_id"] == mask_ref
        assert "lower-right" in t0["compiled_prompt"]

        # Job request recorded edit_mask and protects the mask reference from pruning
        job = queue.get(t0["job_id"])
        assert job.as_json()["request"]["references"]["edit_mask"] == mask_ref
        assert mask_ref in api.edit_sessions.protected_reference_ids()

        # Retry preserves mask_reference_id automatically
        code, retry_body = _http_json(
            f"{base}/v1/edit-sessions/{sess_id}/turns/{t0['id']}/retry",
            method="POST",
            payload={"seed": 502},
        )
        assert code == 202, retry_body
        t1 = retry_body["turn"]
        assert t1["mask_reference_id"] == mask_ref
        retried_job = queue.get(t1["job_id"])
        assert retried_job.as_json()["request"]["references"]["edit_mask"] == mask_ref


def test_delete_edit_turn_cancels_queued_job_reparents_children_and_keeps_indices_unique(
    tmp_path: Path,
):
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

        code, up_src = _http_json(
            f"{base}/v1/edit-references?kind=source",
            method="POST",
            raw_bytes=_png_bytes((512, 512), (90, 110, 130)),
            content_type="image/png",
        )
        assert code == 201
        src_ref = up_src["reference"]["id"]

        code, created = _http_json(
            f"{base}/v1/edit-sessions",
            method="POST",
            payload={"source_reference_id": src_ref, "model": QWEN_MODEL},
        )
        assert code == 201
        sess_id = created["session"]["id"]

        code, t0_body = _http_json(
            f"{base}/v1/edit-sessions/{sess_id}/turns",
            method="POST",
            payload={"instruction": "First edit", "seed": 11},
        )
        assert code == 202
        t0 = t0_body["turn"]

        # Complete turn 0 so turn 1 can branch from it.
        t0_out = job_out / f"edits/{sess_id}/t0.png"
        t0_out.parent.mkdir(parents=True, exist_ok=True)
        t0_out.write_bytes(_png_bytes((512, 512), (120, 80, 70)))
        claimed = queue.claim_next()
        assert claimed is not None and claimed.job_id == t0["job_id"]
        queue.complete(claimed.job_id, [key_of(catalog, t0_out)])

        code, t1_body = _http_json(
            f"{base}/v1/edit-sessions/{sess_id}/turns",
            method="POST",
            payload={"instruction": "Second edit", "parent_turn_id": t0["id"], "seed": 12},
        )
        assert code == 202
        t1 = t1_body["turn"]
        assert t1["parent_turn_id"] == t0["id"]

        # Deleting queued turn 1 cancels and removes its queued job cleanly.
        code, after_del_t1 = _http_json(
            f"{base}/v1/edit-sessions/{sess_id}/turns/{t1['id']}",
            method="DELETE",
        )
        assert code == 200, after_del_t1
        assert [t["id"] for t in after_del_t1["session"]["turns"]] == [t0["id"]]
        with pytest.raises(JobNotFoundError):
            queue.get(t1["job_id"])

        # Submit another child turn from t0, then delete t0 and confirm child re-parents to None.
        code, t2_body = _http_json(
            f"{base}/v1/edit-sessions/{sess_id}/turns",
            method="POST",
            payload={"instruction": "Third edit", "parent_turn_id": t0["id"], "seed": 13},
        )
        assert code == 202
        t2 = t2_body["turn"]
        assert t2["index"] == 1

        code, after_del_t0 = _http_json(
            f"{base}/v1/edit-sessions/{sess_id}/turns/{t0['id']}",
            method="DELETE",
        )
        assert code == 200, after_del_t0
        remaining = after_del_t0["session"]["turns"]
        assert [t["id"] for t in remaining] == [t2["id"]]
        assert remaining[0]["parent_turn_id"] is None

        # Subsequent turns keep strictly higher indices instead of colliding with t2.index.
        code, t3_body = _http_json(
            f"{base}/v1/edit-sessions/{sess_id}/turns",
            method="POST",
            payload={"instruction": "Fourth edit", "seed": 14},
        )
        assert code == 202
        assert t3_body["turn"]["index"] == 2

        # Deleting a non-existent turn returns 404.
        code, missing = _http_json(
            f"{base}/v1/edit-sessions/{sess_id}/turns/nonexistent",
            method="DELETE",
        )
        assert code == 404, missing

