"""CPU-safe unit and HTTP API tests for region detection, segmentation, and redraw."""

from __future__ import annotations

import base64
import io
import json
import threading
from pathlib import Path
from unittest import mock
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
import torch
from PIL import Image

from imago import image_ops
from imago.http_api import HttpApiServer
from imago.image_catalog import ImageCatalog
from imago.runtime_status import RuntimeStatus
from imago.region_detection import (
    DetectedRegion,
    InvalidRegionRequest,
    SegmentedRegion,
    decode_mask_data_url,
    detect_regions,
    mask_array_to_data_url,
    region_models_status,
    segment_region,
)
from imago.region_redraw import (
    AppliedRegionSummary,
    CropGeometry,
    InvalidRedrawRequest,
    RegionRedrawResult,
    RegionRedrawSpec,
    composite_redrawn_crop,
    compute_crop_geometry,
    parse_region_redraw_payload,
    prepare_blend_mask,
    redraw_capabilities,
    redraw_regions,
)
from imago.workflow_config import WorkflowConfig
from gallery_layout import catalog_for


def _make_circle_mask(width: int, height: int, cx: int, cy: int, radius: int) -> np.ndarray:
    yy, xx = np.ogrid[:height, :width]
    return ((xx - cx) ** 2 + (yy - cy) ** 2) <= radius ** 2


def _make_png_data_url(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _http_json(
    url: str,
    *,
    method: str = "GET",
    payload: dict | None = None,
) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = Request(url, data=data, headers=headers, method=method)
    try:
        with urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


# ---------------------------------------------------------------------------
# Crop geometry & seam-free compositing
# ---------------------------------------------------------------------------


def test_compute_crop_geometry_centers_and_aligns_to_multiple():
    mask = _make_circle_mask(1024, 1024, cx=512, cy=512, radius=64).astype(np.float32)
    geom = compute_crop_geometry(
        mask,
        1024,
        1024,
        context_scale=2.2,
        guide_size=768,
        multiple=32,
        min_dimension=256,
        max_dimension=1536,
    )
    assert geom.crop_w >= 128
    assert geom.crop_h >= 128
    assert geom.target_w % 32 == 0
    assert geom.target_h % 32 == 0
    assert max(geom.target_w, geom.target_h) <= 768 + 32
    assert geom.x0 < 512 - 64 and geom.x1 > 512 + 64
    assert geom.y0 < 512 - 64 and geom.y1 > 512 + 64


def test_compute_crop_geometry_clamps_near_image_corner():
    mask = _make_circle_mask(512, 512, cx=30, cy=25, radius=20).astype(np.float32)
    geom = compute_crop_geometry(
        mask,
        512,
        512,
        context_scale=3.0,
        guide_size=512,
        multiple=16,
    )
    assert geom.x0 == 0
    assert geom.y0 == 0
    assert geom.x1 <= 512
    assert geom.y1 <= 512
    assert geom.target_w % 16 == 0
    assert geom.target_h % 16 == 0


def test_compute_crop_geometry_rejects_empty_mask():
    empty = np.zeros((128, 128), dtype=np.float32)
    with pytest.raises(InvalidRedrawRequest, match="empty"):
        compute_crop_geometry(empty, 128, 128)


def test_prepare_blend_mask_preserves_interior_and_fades_crop_border():
    full_mask = np.zeros((512, 512), dtype=np.float32)
    # Place mask near center of a sub-crop that does NOT touch full image borders
    full_mask[200:300, 200:300] = 1.0
    geom = compute_crop_geometry(
        full_mask, 512, 512, context_scale=1.6, guide_size=512,
    )
    crop_mask = full_mask[geom.y0:geom.y1, geom.x0:geom.x1]
    touches = (geom.x0 == 0, geom.y0 == 0, geom.x1 >= 512, geom.y1 >= 512)
    alpha = prepare_blend_mask(
        crop_mask,
        dilate_px=8,
        feather_px=24,
        crop_touches_edges=touches,
    )
    assert alpha.shape == crop_mask.shape
    # Center of the original mask stays at full weight (~1.0)
    cy, cx = crop_mask.shape[0] // 2, crop_mask.shape[1] // 2
    assert alpha[cy, cx] > 0.98
    # Interior crop boundaries must fade cleanly to ~0 to eliminate hard paste seams
    assert float(alpha[0, :].max()) < 0.05
    assert float(alpha[-1, :].max()) < 0.05
    assert float(alpha[:, 0].max()) < 0.05
    assert float(alpha[:, -1].max()) < 0.05


def test_composite_redrawn_crop_leaves_unmasked_pixels_untouched():
    h, w = 256, 256
    src = torch.full((1, h, w, 3), 0.25, dtype=torch.float32)
    mask = _make_circle_mask(w, h, cx=128, cy=128, radius=32).astype(np.float32)
    geom = compute_crop_geometry(mask, w, h, context_scale=2.0, guide_size=256)
    redrawn_crop = torch.full((1, geom.target_h, geom.target_w, 3), 0.85, dtype=torch.float32)

    out = composite_redrawn_crop(
        src,
        redrawn_crop,
        mask,
        geom,
        dilate_px=4,
        feather_px=12,
        apply_color_match=False,
    )
    # Center of masked circle replaced with ~0.85
    assert float(out[0, 128, 128, 0]) > 0.80
    # Corners far outside crop are completely unchanged
    assert torch.allclose(out[:, :20, :20, :], src[:, :20, :20, :])
    assert torch.allclose(out[:, -20:, -20:, :], src[:, -20:, -20:, :])


def test_composite_redrawn_crop_with_color_match_aligns_exposure():
    h, w = 256, 256
    rng = np.random.default_rng(7)
    base = np.clip(0.35 + 0.08 * rng.standard_normal((h, w, 3)), 0.05, 0.95).astype(np.float32)
    src = torch.from_numpy(base).unsqueeze(0)
    mask_bool = _make_circle_mask(w, h, cx=128, cy=128, radius=36)
    mask = mask_bool.astype(np.float32)
    geom = compute_crop_geometry(mask, w, h, context_scale=2.2, guide_size=256)
    # Create a strongly warm-shifted redrawn crop
    crop_src = base[geom.y0:geom.y1, geom.x0:geom.x1].copy()
    shifted = np.clip(crop_src * np.array([1.35, 0.9, 0.7], dtype=np.float32) + 0.12, 0.0, 1.0)
    redrawn_crop = image_ops.resize_bhwc(
        torch.from_numpy(shifted).unsqueeze(0), "lanczos", geom.target_w, geom.target_h,
    )

    no_cm = composite_redrawn_crop(
        src, redrawn_crop, mask, geom, dilate_px=4, feather_px=12, apply_color_match=False,
    )
    with_cm = composite_redrawn_crop(
        src, redrawn_crop, mask, geom, dilate_px=4, feather_px=12,
        apply_color_match=True, color_match_strength=1.0,
    )
    # Color-matched patch mean should be dramatically closer to source mean than unmatched
    mask_t = torch.from_numpy(mask_bool)
    err_no_cm = (no_cm[0][mask_t].mean(dim=0) - src[0][mask_t].mean(dim=0)).abs().mean()
    err_cm = (with_cm[0][mask_t].mean(dim=0) - src[0][mask_t].mean(dim=0)).abs().mean()
    assert float(err_cm) < float(err_no_cm) * 0.5


# ---------------------------------------------------------------------------
# Mask encode/decode & payload validation
# ---------------------------------------------------------------------------


def test_mask_data_url_roundtrip():
    mask = _make_circle_mask(160, 120, cx=80, cy=60, radius=30)
    url = mask_array_to_data_url(mask)
    assert url.startswith("data:image/png;base64,")
    decoded = decode_mask_data_url(url, expected_size=(160, 120))
    assert decoded.shape == (120, 160)
    assert np.array_equal(decoded > 0.5, mask)


def test_parse_region_redraw_payload_supports_mask_and_bbox():
    mask = _make_circle_mask(200, 150, cx=100, cy=75, radius=25)
    spec = parse_region_redraw_payload(
        {
            "mask_png": mask_array_to_data_url(mask),
            "label": "face",
            "mode": "refine",
            "prompt": "sharp natural eyes",
            "denoise": 0.4,
            "steps": 10,
            "guide_size": 768,
            "feather_px": 24,
            "dilate_px": 6,
            "color_match": True,
        },
        image_size=(200, 150),
    )
    assert spec.label == "face"
    assert spec.mode == "refine"
    assert spec.denoise == pytest.approx(0.4)
    assert spec.steps == 10
    assert spec.mask.shape == (150, 200)

    bbox_spec = parse_region_redraw_payload(
        {"bbox": [40, 30, 140, 120], "label": "hand", "mode": "edit"},
        image_size=(200, 150),
    )
    assert bbox_spec.label == "hand"
    assert bbox_spec.mode == "edit"
    assert bool(bbox_spec.mask[75, 90])
    assert not bool(bbox_spec.mask[5, 5])


def test_parse_region_redraw_payload_rejects_invalid_inputs():
    with pytest.raises(InvalidRedrawRequest, match="mode"):
        parse_region_redraw_payload({"bbox": [10, 10, 50, 50], "mode": "bogus"}, image_size=(100, 100))

    with pytest.raises(InvalidRedrawRequest, match="reference"):
        parse_region_redraw_payload({"bbox": [10, 10, 50, 50], "mode": "identity"}, image_size=(100, 100))

    with pytest.raises(InvalidRedrawRequest, match="mask_png or bbox"):
        parse_region_redraw_payload({"mode": "refine"}, image_size=(100, 100))


def test_region_detection_argument_validation(tmp_path):
    img = Image.new("RGB", (64, 64), (120, 120, 120))
    status = region_models_status(str(tmp_path))
    assert status["detector_available"] is False
    assert status["segmenter_available"] is False

    with pytest.raises(InvalidRegionRequest, match="unsupported region labels"):
        detect_regions(img, str(tmp_path), "cpu", labels=["unicorn"], image_key="test")

    with pytest.raises(InvalidRegionRequest, match="at least one point or a box"):
        segment_region(img, str(tmp_path), "cpu", points=[], box=None, image_key="test")


# ---------------------------------------------------------------------------
# Capabilities discovery & redraw_regions orchestration (CPU stub runner)
# ---------------------------------------------------------------------------


def test_redraw_capabilities_derives_modes_from_descriptors(tmp_path):
    caps = redraw_capabilities(
        str(tmp_path),
        installed_models=[
            "ideogram46/ideogram-4.6.safetensors",
            "qwen_image/qwen_image_2.1.safetensors",
            "krea2/krea2.safetensors",
            "z_image/z_image.safetensors",
        ],
        default_model="krea2/krea2.safetensors",
    )
    by_name = {m["model"]: m for m in caps["models"]}
    assert "refine" in by_name["z_image/z_image.safetensors"]["modes"]
    assert "edit" not in by_name["z_image/z_image.safetensors"]["modes"]
    assert "edit" in by_name["ideogram46/ideogram-4.6.safetensors"]["modes"]
    assert "identity" in by_name["ideogram46/ideogram-4.6.safetensors"]["modes"]
    assert "identity" in by_name["krea2/krea2.safetensors"]["modes"]
    assert caps["recommended"]["refine"] is not None
    assert caps["recommended"]["edit"] is not None
    assert caps["recommended"]["identity"] is not None


def test_redraw_regions_applies_multiple_regions_sequentially(tmp_path):
    img = Image.new("RGB", (256, 256), (40, 40, 40))
    m1 = _make_circle_mask(256, 256, cx=70, cy=128, radius=24)
    m2 = _make_circle_mask(256, 256, cx=186, cy=128, radius=24)

    calls: list[tuple[str, str]] = []

    def stub_runner(cfg, desc, model_name, crop_bhwc, prompt, spec, seed):
        calls.append((spec.label, spec.mode))
        color = torch.tensor([0.9, 0.2, 0.2]) if spec.label == "face" else torch.tensor([0.2, 0.9, 0.2])
        return color.view(1, 1, 1, 3).expand_as(crop_bhwc).clone()

    cfg = WorkflowConfig(
        model_root=str(tmp_path),
        dit_model_name="krea2/krea2.safetensors",
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch"),
    )
    res = redraw_regions(
        cfg,
        img,
        [
            RegionRedrawSpec(mask=m1, label="face", mode="refine", color_match=False, dilate_px=2, feather_px=6),
            RegionRedrawSpec(mask=m2, label="hand", mode="refine", color_match=False, dilate_px=2, feather_px=6),
        ],
        installed_models=["krea2/krea2.safetensors"],
        patch_runner=stub_runner,
    )
    assert calls == [("face", "refine"), ("hand", "refine")]
    assert len(res.regions_applied) == 2
    # Region 1 turned reddish, region 2 turned greenish, center stayed dark gray
    assert float(res.image[0, 128, 70, 0]) > 0.8
    assert float(res.image[0, 128, 186, 1]) > 0.8
    assert abs(float(res.image[0, 10, 10, 0]) - (40.0 / 255.0)) < 0.02


# ---------------------------------------------------------------------------
# HTTP API routes: /v1/regions/*
# ---------------------------------------------------------------------------


def _start_region_api(tmp_path: Path, *, region_redrawer=None):
    workspace = tmp_path / "media" / "workspaces" / "owner"
    out_dir = workspace.parent.parent / "system" / "source"
    state_dir = tmp_path / "state"
    out_dir.mkdir(parents=True, exist_ok=True)
    state_dir.mkdir(parents=True, exist_ok=True)
    src_img_path = out_dir / "portrait.png"
    Image.new("RGB", (256, 256), (90, 110, 130)).save(src_img_path)

    catalog = catalog_for(
        output_dir=out_dir,
        state_dir=state_dir,
    )
    catalog.reconcile()
    cfg = WorkflowConfig(
        model_root=str(tmp_path / "models"),
        dit_model_name="krea2/krea2.safetensors",
        output_dir=str(out_dir),
        job_output_dir=str(workspace),
    )
    server = HttpApiServer(
        host="127.0.0.1",
        port=0,
        catalog=catalog,
        status=RuntimeStatus(mode="serve"),
        job_config=cfg,
        region_redrawer=region_redrawer,
        backfill_thumbnails=False,
    )
    return server, catalog


def test_http_region_endpoints_full_lifecycle(tmp_path):
    def fake_redrawer(snapshot, pil_img, specs, *, source_prompt="", installed_models=()):
        arr = image_ops.pil_to_tensor(pil_img)
        # Brighten the masked area so we can verify iterative previews differ
        out = arr.clone()
        for spec in specs:
            out[0, torch.from_numpy(spec.mask > 0.5)] = torch.tensor([0.95, 0.85, 0.75])
        return RegionRedrawResult(
            image=out,
            width=pil_img.width,
            height=pil_img.height,
            regions_applied=tuple(
                AppliedRegionSummary(
                    index=i,
                    label=s.label,
                    mode=s.mode,
                    model="krea2/krea2.safetensors",
                    seed=42 + i,
                    crop=CropGeometry(
                        x0=30, y0=30, x1=170, y1=170,
                        target_w=512, target_h=512,
                    ),
                    mask_coverage=0.05,
                    elapsed_ms=12.5,
                    prompt=s.prompt or f"default {s.label} prompt",
                    sampling=(("steps", 8), ("cfg", 1.0)),
                    spec=s,
                )
                for i, s in enumerate(specs)
            ),
            total_ms=12.5,
        )

    server, catalog = _start_region_api(tmp_path, region_redrawer=fake_redrawer)
    with server:
        host, port = server.address
        base = f"http://{host}:{port}"
        code, listing = _http_json(f"{base}/v1/images")
        assert code == 200
        assert len(listing["images"]) == 1
        img_id = listing["images"][0]["id"]

        # 1. GET /v1/regions/capabilities
        code, caps = _http_json(f"{base}/v1/regions/capabilities")
        assert code == 200
        assert "modes" in caps and "detector_available" in caps

        # 2. POST /v1/regions/detect (mock CV detector on CPU)
        fake_mask = _make_circle_mask(256, 256, cx=128, cy=100, radius=32)
        fake_detected = [
            DetectedRegion(
                region_id="face-1",
                label="face",
                score=0.92,
                bbox=(96, 68, 160, 132),
                area_ratio=0.05,
                mask_png=mask_array_to_data_url(fake_mask),
            )
        ]
        with mock.patch("imago.api.routes.regions.detect_regions", return_value=fake_detected):
            code, det = _http_json(
                f"{base}/v1/regions/detect",
                method="POST",
                payload={"image_id": img_id, "labels": ["face", "hand"]},
            )
        assert code == 200
        assert det["image"] == {"width": 256, "height": 256}
        assert len(det["regions"]) == 1
        assert det["regions"][0]["label"] == "face"

        # 3. POST /v1/regions/segment (mock SAM 2.1 on CPU)
        fake_seg = SegmentedRegion(
            score=0.96,
            bbox=(96, 68, 160, 132),
            area_ratio=0.05,
            mask_png=mask_array_to_data_url(fake_mask),
        )
        with mock.patch("imago.api.routes.regions.segment_region", return_value=fake_seg):
            code, seg = _http_json(
                f"{base}/v1/regions/segment",
                method="POST",
                payload={
                    "image_id": img_id,
                    "points": [{"x": 128, "y": 100, "label": 1}],
                },
            )
        assert code == 200
        assert seg["score"] == pytest.approx(0.96)
        assert seg["mask_png"].startswith("data:image/png;base64,")

        # 4. POST /v1/regions/redraw -> preview_id + preview PNG
        code, redraw_resp = _http_json(
            f"{base}/v1/regions/redraw",
            method="POST",
            payload={
                "image_id": img_id,
                "regions": [
                    {
                        "mask_png": seg["mask_png"],
                        "label": "face",
                        "mode": "refine",
                        "prompt": "detailed portrait face",
                    }
                ],
            },
        )
        assert code == 200
        preview_id = redraw_resp["preview_id"]
        assert redraw_resp["preview_url"] == f"/v1/regions/previews/{preview_id}"
        assert len(redraw_resp["regions_applied"]) == 1

        # 5. GET /v1/regions/previews/<preview_id> returns valid PNG
        with urlopen(f"{base}{redraw_resp['preview_url']}", timeout=5) as resp:
            assert resp.status == 200
            assert resp.headers.get("Content-Type") == "image/png"
            preview_img = Image.open(io.BytesIO(resp.read()))
            assert preview_img.size == (256, 256)
            assert preview_img.getpixel((128, 100))[0] > 230

        # 6. Iterative second redraw chaining from preview_id
        code, step2 = _http_json(
            f"{base}/v1/regions/redraw",
            method="POST",
            payload={
                "preview_id": preview_id,
                "regions": [{"bbox": [10, 10, 50, 50], "label": "hand", "mode": "refine"}],
            },
        )
        assert code == 200
        assert step2["preview_id"] != preview_id

        # 7. POST /v1/regions/save defaults to JPEG when format is omitted,
        # persists to gallery, and registers in catalog.
        code, saved_default = _http_json(
            f"{base}/v1/regions/save",
            method="POST",
            payload={"preview_id": step2["preview_id"]},
        )
        assert code == 201
        assert saved_default["image"]["format"] == "jpeg"
        saved_default_record = catalog.get(saved_default["image"]["id"])
        assert saved_default_record.origin == "redraw"
        assert saved_default_record.key.startswith("workspaces/owner/redraw/")
        assert saved_default_record.key.endswith(".jpg")

        code, saved = _http_json(
            f"{base}/v1/regions/save",
            method="POST",
            payload={"preview_id": step2["preview_id"], "format": "png"},
        )
        assert code == 201
        saved_id = saved["image"]["id"]
        assert saved_id != img_id
        media = catalog.blob_store.root
        assert (media / catalog.get(saved_id).key).is_file()
        code, listing2 = _http_json(f"{base}/v1/images")
        assert code == 200
        assert len(listing2["images"]) == 3

        # The saved manifest holds both rounds and the prompts that ran.
        manifest = catalog.generation_data(saved_id)
        assert manifest["kind"] == "region_redraw"
        assert manifest["source_image_id"] == img_id
        assert [[region["label"] for region in round_] for round_ in manifest["rounds"]] == [["face"], ["hand"]]
        assert manifest["prompt"]["positive"] == "detailed portrait face\ndefault hand prompt"
        assert manifest["rounds"][0][0]["steps"] == 8
        assert manifest["rounds"][0][0]["color_match"]["strength"] == pytest.approx(0.65)
        with Image.open(media / catalog.get(saved_id).key) as stored:
            assert "Steps: 1" not in stored.info["parameters"]

        # Concurrent saves of one preview never share or overwrite a file.
        def save(_index):
            return _http_json(
                f"{base}/v1/regions/save",
                method="POST",
                payload={"preview_id": step2["preview_id"], "format": "png"},
            )

        from concurrent.futures import ThreadPoolExecutor

        with ThreadPoolExecutor(4) as pool:
            results = list(pool.map(save, range(4)))
        assert [code for code, _ in results] == [201] * 4
        saved_ids = {body["image"]["id"] for _, body in results}
        assert len(saved_ids) == 4
        assert len({catalog.get(image_id).key for image_id in saved_ids}) == 4
        assert all((media / catalog.get(image_id).key).is_file() for image_id in saved_ids)


def test_region_summaries_record_what_ran_and_honour_zero_color_match(tmp_path):
    img = Image.new("RGB", (256, 256), (40, 40, 40))
    mask = _make_circle_mask(256, 256, cx=128, cy=128, radius=24).astype(np.float32)
    spec = parse_region_redraw_payload(
        {
            "mask_png": mask_array_to_data_url(mask),
            "label": "face",
            "mode": "refine",
            "negative_prompt": "blurry",
            "color_match_strength": 0,
            "seed": 7,
        },
        image_size=(256, 256),
    )
    assert spec.color_match_strength == 0.0

    def stub_runner(cfg, desc, model_name, crop_bhwc, prompt, spec, seed):
        return crop_bhwc.clone()

    cfg = WorkflowConfig(
        model_root=str(tmp_path),
        dit_model_name="krea2/krea2.safetensors",
        output_dir=str(tmp_path / "media" / "workspaces" / "owner" / "batch"),
    )
    result = redraw_regions(
        cfg, img, [spec], installed_models=["krea2/krea2.safetensors"], patch_runner=stub_runner,
    )
    summary = result.regions_applied[0].as_json()
    assert summary["prompt"].startswith("detailed natural human face")
    assert summary["negative_prompt"] == "blurry"
    assert summary["seed"] == 7
    assert {"steps", "cfg", "sampler", "scheduler", "denoise"} <= set(summary)
    assert summary["color_match"] == {"enabled": True, "method": "mkl", "strength": 0.0}
    assert summary["guide_size"] == 768


def test_region_request_parsing_rejects_ambiguous_values():
    with pytest.raises(InvalidRedrawRequest, match="color_match"):
        parse_region_redraw_payload({"bbox": [10, 10, 50, 50], "color_match": "false"}, image_size=(100, 100))
    with pytest.raises(InvalidRedrawRequest, match="finite"):
        parse_region_redraw_payload({"bbox": [10, 10, float("inf"), 50]}, image_size=(100, 100))
    spec = parse_region_redraw_payload({"bbox": [10, 10, 50, 50], "color_match": False}, image_size=(100, 100))
    assert spec.color_match is False


def test_mask_decoding_refuses_oversized_masks_and_keeps_alpha():
    huge = Image.new("L", (900, 900), 255)
    with pytest.raises(InvalidRegionRequest, match="too large"):
        decode_mask_data_url(_make_png_data_url(huge), expected_size=(100, 100))
    overlay = Image.new("LA", (100, 100), (255, 0))
    overlay.paste((255, 255), (10, 10, 30, 30))
    decoded = decode_mask_data_url(_make_png_data_url(overlay), expected_size=(100, 100))
    assert decoded[20, 20] == pytest.approx(1.0)
    assert decoded[50, 50] == pytest.approx(0.0)


def test_http_region_redraw_rejects_concurrent_request(tmp_path):
    entered = threading.Event()
    release = threading.Event()

    def slow_redrawer(snapshot, pil_img, specs, *, source_prompt="", installed_models=()):
        entered.set()
        release.wait(timeout=5)
        return RegionRedrawResult(
            image=image_ops.pil_to_tensor(pil_img),
            width=pil_img.width,
            height=pil_img.height,
            regions_applied=(),
            total_ms=10.0,
        )

    server, catalog = _start_region_api(tmp_path, region_redrawer=slow_redrawer)
    with server:
        host, port = server.address
        base = f"http://{host}:{port}"
        _, listing = _http_json(f"{base}/v1/images")
        img_id = listing["images"][0]["id"]
        body = {
            "image_id": img_id,
            "regions": [{"bbox": [20, 20, 100, 100], "label": "face", "mode": "refine"}],
        }
        first_result: list[tuple[int, dict]] = []
        t = threading.Thread(
            target=lambda: first_result.append(_http_json(f"{base}/v1/regions/redraw", method="POST", payload=body))
        )
        t.start()
        assert entered.wait(timeout=5)
        try:
            code2, err2 = _http_json(f"{base}/v1/regions/redraw", method="POST", payload=body)
            assert code2 == 409
            assert err2["error"]["code"] == "redraw_busy"
        finally:
            release.set()
            t.join(timeout=5)
        assert first_result[0][0] == 200


def test_region_edits_key_references_by_their_pixels_and_fill_the_modes_declared_roles(monkeypatch):
    """Reference encodings are cached by key, so two different crops of one
    size must never share a key; roles come from the mode's declaration."""
    from types import SimpleNamespace

    from imago import region_redraw
    from imago.backends.qwen_image import prepare_reference_image
    from imago.backends.registry import descriptor_for
    from imago.workflow_config import WorkflowConfig

    seen = []
    canvases = []

    class Backend:
        def prepare_render(self, _runtime, request, **_kwargs):
            seen.append(request.reference_keys)
            canvases.append((request.width, request.height))
            return SimpleNamespace(sample_latent=lambda _seed: None, decode=lambda _latent: "decoded")

    configs = []
    monkeypatch.setattr(region_redraw, "resolve_execution_plan", lambda cfg: configs.append(cfg) or SimpleNamespace(
        render=SimpleNamespace(conditioning=SimpleNamespace(protocol="edit")),
    ))
    monkeypatch.setattr(region_redraw, "resolve_backend", lambda _plan: Backend())
    monkeypatch.setattr(region_redraw, "_cached_pipeline", lambda _cfg, _plan, **_kwargs: object())
    monkeypatch.setattr(region_redraw.RenderInputs, "from_config", staticmethod(lambda _cfg, _protocol: None))
    monkeypatch.setattr(region_redraw, "redraw_settings", lambda _descriptor, _model: {})

    descriptor = descriptor_for("qwen_image")
    spec = region_redraw.RegionRedrawSpec(mask=np.ones((8, 8), dtype=bool), label="custom", mode="edit", model="m")
    base = WorkflowConfig(loras=[], dit_model_name="qwen_image/qwen-image-2.1__bf16.safetensors")
    for value in (0.25, 0.75):
        crop = torch.full((1, 64, 64, 3), value)
        assert region_redraw._run_crop_edit(base, descriptor, "m", crop, "make it red", spec, 7) == "decoded"

    assert seen[0] != seen[1]
    # The instruction mode keeps the source canvas: the crop renders at the
    # canvas Qwen sizes for a source of its size, as its prepared reference is.
    _, prepared = prepare_reference_image(torch.zeros(1, 64, 64, 3))
    assert canvases == [(prepared.shape[2], prepared.shape[1])] * 2 == [(1024, 1024)] * 2
    assert (configs[0].width, configs[0].height) == canvases[0]
    assert configs[0].reference_mode == "instruction"
    assert [role for role, _, _ in configs[0].references] == [descriptor.reference_mode("instruction").roles[0].role]


def test_region_modes_follow_what_each_reference_mode_declares():
    """An edit region takes a free-form edit of the source; an identity
    region a mode taking a second image, one conditioning on the subject
    directly before an instruction editor."""
    from imago.backends.registry import registered_descriptors
    from imago.region_redraw import _region_mode, supported_modes_for_descriptor

    found = {
        descriptor.backend_id: (
            supported_modes_for_descriptor(descriptor),
            getattr(_region_mode(descriptor, "identity"), "id", None),
        )
        for descriptor in registered_descriptors()
    }
    assert found == {
        "ideogram46": (["refine", "edit", "identity"], "instruction"),
        "krea2": (["refine", "identity"], "identity"),
        "moss_image": (["refine"], None),
        "moss_image_dmd": ([], None),
        "qwen_image": (["refine", "edit", "identity"], "instruction"),
        "z_image": (["refine"], None),
    }
