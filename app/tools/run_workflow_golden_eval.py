"""Golden evaluation harness for Imago workflow templates and Chat Edit.

Supports two execution modes:
1. ``--dry-run`` (CPU-only, offline): Validates every golden template case
   against the packaged workflow template catalog and runs contract checks on
   slots, variables, shot IDs, and prompt compilation.
2. Live server mode (``--base-url http://127.0.0.1:8787``): Uploads deterministic
   test fixtures (or real photos from ``--fixture-dir``), runs the selected
   workflow templates and conversational/masked edit flows against the HTTP API,
   measures latency, output quality metrics, cutout transparency, and outside-
   mask pixel preservation, and writes JSON + Markdown reports.

Usage:
    python tools/run_workflow_golden_eval.py --dry-run
    python tools/run_workflow_golden_eval.py --base-url http://127.0.0.1:8787 --only id-headshot-set,chat-edit-masked-local-edit --cleanup
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_ROOT = PROJECT_ROOT / "backend"
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from imago.image_quality import analyze_image_quality
from imago.workflow_templates import BUILTIN_TEMPLATES_BY_ID


@dataclass(frozen=True)
class GoldenTemplateCase:
    """Declarative specification for one workflow-template golden evaluation."""

    id: str
    template_id: str
    fixture_slots: dict[str, str]
    variables: dict[str, str] = field(default_factory=dict)
    prompt_lines: tuple[str, ...] = ()
    per_image_prompt: str | None = None
    max_shots: int = 2
    expect_alpha: bool = False
    description: str = ""


@dataclass(frozen=True)
class GoldenEditCase:
    """Declarative specification for one conversational Chat Edit golden check."""

    id: str
    fixture: str
    instruction: str
    masked: bool = False
    branch_instruction: str | None = None
    test_retry: bool = False
    test_promote: bool = False
    expect_downscaled: bool = False
    max_outside_mask_mad: float = 1.5
    description: str = ""


GOLDEN_TEMPLATE_CASES: tuple[GoldenTemplateCase, ...] = (
    GoldenTemplateCase(
        id="tpl-wedding-portrait",
        template_id="wedding-portrait-set",
        fixture_slots={"subject": "portrait"},
        max_shots=2,
        description="Fanout portrait pack preserving facial likeness across bridal scenes.",
    ),
    GoldenTemplateCase(
        id="tpl-id-headshot",
        template_id="id-headshot-set",
        fixture_slots={"subject": "portrait"},
        max_shots=2,
        description="Formal studio headshot pack with clean backdrop consistency.",
    ),
    GoldenTemplateCase(
        id="tpl-ecommerce-product",
        template_id="ecommerce-product-scenes",
        fixture_slots={"product": "product"},
        max_shots=2,
        description="Multi-scene e-commerce product photography preserving object geometry.",
    ),
    GoldenTemplateCase(
        id="tpl-old-photo-restoration",
        template_id="old-photo-restoration",
        fixture_slots={"photo": "vintage"},
        max_shots=1,
        description="Per-image vintage photo restoration removing haze and scratches.",
    ),
    GoldenTemplateCase(
        id="tpl-subtle-photo-cleanup",
        template_id="subtle-photo-cleanup",
        fixture_slots={"photo": "portrait"},
        max_shots=1,
        description="Per-image subtle retouching while preserving source identity and framing.",
    ),
    GoldenTemplateCase(
        id="tpl-remove-background",
        template_id="batch-remove-background",
        fixture_slots={"photo": "product"},
        max_shots=1,
        expect_alpha=True,
        description="Subject cutout returning an RGBA image with transparent background.",
    ),
    GoldenTemplateCase(
        id="tpl-text-localize",
        template_id="batch-text-localize",
        fixture_slots={"photo": "poster"},
        variables={"target_language": "English"},
        max_shots=1,
        description="Per-image graphic text localization preserving layout and lighting.",
    ),
    GoldenTemplateCase(
        id="tpl-identity-restaging",
        template_id="identity-restaging-set",
        fixture_slots={"subject": "portrait"},
        max_shots=2,
        description="Identity-locked restaging pack across varied studio scenes.",
    ),
    GoldenTemplateCase(
        id="tpl-style-consistent-batch",
        template_id="style-consistent-batch",
        fixture_slots={"style": "style_ref"},
        prompt_lines=(
            "A serene ceramic vase on a stone windowsill in the visual style of {{ref1}}",
            "A classic brass desk lamp beside open notebooks in the visual style of {{ref1}}",
        ),
        max_shots=2,
        description="Prompt-file batch applying a shared visual style reference.",
    ),
    GoldenTemplateCase(
        id="tpl-structure-restyling",
        template_id="structure-restyling-set",
        fixture_slots={"structure": "architecture"},
        variables={"subject_desc": "a sunlit stone courtyard with arched colonnades"},
        max_shots=2,
        description="Structure-locked restyling pack preserving architectural layout.",
    ),
)

GOLDEN_EDIT_CASES: tuple[GoldenEditCase, ...] = (
    GoldenEditCase(
        id="edit-4k-downscale-promote",
        fixture="scene_4k",
        instruction="Warm golden hour sunlight casting soft shadows across the scene",
        expect_downscaled=True,
        test_promote=True,
        description="4K input auto-downscales to fast base canvas, edits cleanly, and promotes back to 4K.",
    ),
    GoldenEditCase(
        id="edit-branch-and-retry",
        fixture="portrait",
        instruction="Change the jacket color to deep burgundy wool",
        branch_instruction="Replace the background with a sunlit botanical conservatory",
        test_retry=True,
        description="Supports branching from Original (parent_turn_id=null) and fresh-seed retry.",
    ),
    GoldenEditCase(
        id="edit-masked-local",
        fixture="portrait",
        instruction="Replace the painted central region with a bright crimson silk scarf",
        masked=True,
        max_outside_mask_mad=1.5,
        description="In-chat painted mask restricts modification to painted region while keeping outside pixels intact.",
    ),
)


def synthesize_fixture_png(name: str) -> bytes:
    """Create a deterministic, sharp synthetic PNG fixture for headless testing."""

    rng = np.random.default_rng(abs(hash(name)) % (2**32))
    if name == "scene_4k":
        w, h = 3840, 2160
        x = np.linspace(0, 1, w, dtype=np.float32)
        y = np.linspace(0, 1, h, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)
        r = np.clip(60 + 140 * xx + 25 * np.sin(xx * 24) + rng.normal(0, 4, (h, w)), 0, 255)
        g = np.clip(80 + 100 * (1 - yy) + 20 * np.cos(yy * 18) + rng.normal(0, 4, (h, w)), 0, 255)
        b = np.clip(110 + 90 * yy + 15 * np.sin((xx + yy) * 16) + rng.normal(0, 4, (h, w)), 0, 255)
        img = Image.fromarray(np.stack([r, g, b], axis=-1).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img)
        draw.rectangle([900, 500, 2940, 1660], outline=(240, 230, 200), width=18)
        draw.ellipse([1520, 680, 2320, 1480], fill=(195, 145, 105), outline=(45, 35, 30), width=10)
    elif name == "mask_center":
        w, h = 1024, 1024
        img = Image.new("L", (w, h), 0)
        draw = ImageDraw.Draw(img)
        draw.rectangle([320, 320, 704, 704], fill=255)
    else:
        w, h = 1024, 1024
        x = np.linspace(0, 1, w, dtype=np.float32)
        y = np.linspace(0, 1, h, dtype=np.float32)
        xx, yy = np.meshgrid(x, y)
        if name == "vintage":
            base = 115 + 45 * np.sin(xx * 14) * np.cos(yy * 14) + rng.normal(0, 10, (h, w))
            arr = np.stack([base * 1.05, base * 0.96, base * 0.82], axis=-1)
        elif name == "product":
            r = 225 - 40 * yy + rng.normal(0, 2, (h, w))
            g = 222 - 35 * yy + rng.normal(0, 2, (h, w))
            b = 218 - 30 * yy + rng.normal(0, 2, (h, w))
            arr = np.stack([r, g, b], axis=-1)
        else:
            r = 70 + 130 * xx + 18 * np.sin(xx * 30) + rng.normal(0, 4, (h, w))
            g = 85 + 95 * (1 - yy) + 18 * np.cos(yy * 24) + rng.normal(0, 4, (h, w))
            b = 105 + 80 * yy + 14 * np.sin((xx + yy) * 20) + rng.normal(0, 4, (h, w))
            arr = np.stack([r, g, b], axis=-1)
        img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8), mode="RGB")
        draw = ImageDraw.Draw(img)
        if name == "product":
            draw.rounded_rectangle([320, 240, 704, 800], radius=48, fill=(42, 92, 118), outline=(22, 42, 58), width=10)
            draw.rectangle([380, 380, 644, 520], fill=(242, 236, 224), outline=(180, 165, 140), width=4)
        elif name == "poster":
            draw.rectangle([140, 140, 884, 884], fill=(28, 36, 52), outline=(224, 188, 120), width=12)
            draw.rectangle([220, 360, 804, 480], fill=(238, 226, 200))
            draw.rectangle([280, 560, 744, 640], fill=(208, 120, 72))
        else:
            # High-contrast studio subject & crisp structural edges
            draw.ellipse([340, 180, 684, 540], fill=(212, 170, 142), outline=(58, 42, 34), width=8)
            draw.polygon([(220, 960), (340, 560), (684, 560), (804, 960)], fill=(38, 86, 74), outline=(18, 46, 38))
            draw.rectangle([100, 100, 240, 240], outline=(235, 220, 185), width=6)
            draw.rectangle([784, 100, 924, 240], outline=(235, 220, 185), width=6)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def measure_outside_mask_preservation(
    source_bytes: bytes,
    output_bytes: bytes,
    mask_bytes: bytes,
    *,
    erode_margin: int = 32,
) -> dict[str, float]:
    """Compute MAD and PSNR strictly outside the painted mask (ignoring feather margin)."""

    src = np.asarray(Image.open(io.BytesIO(source_bytes)).convert("RGB"), dtype=np.float32)
    out_img = Image.open(io.BytesIO(output_bytes)).convert("RGB")
    if out_img.size != (src.shape[1], src.shape[0]):
        out_img = out_img.resize((src.shape[1], src.shape[0]), Image.Resampling.LANCZOS)
    out = np.asarray(out_img, dtype=np.float32)
    mask_img = Image.open(io.BytesIO(mask_bytes)).convert("L")
    if mask_img.size != (src.shape[1], src.shape[0]):
        mask_img = mask_img.resize((src.shape[1], src.shape[0]), Image.Resampling.NEAREST)
    mask = np.asarray(mask_img, dtype=np.uint8)

    # Dilate mask by erode_margin via simple box check to stay clear of feathering ring
    h, w = mask.shape
    ys, xs = np.where(mask > 16)
    outside = np.ones((h, w), dtype=bool)
    if ys.size > 0:
        y0 = max(0, int(ys.min()) - erode_margin)
        y1 = min(h, int(ys.max()) + erode_margin + 1)
        x0 = max(0, int(xs.min()) - erode_margin)
        x1 = min(w, int(xs.max()) + erode_margin + 1)
        outside[y0:y1, x0:x1] = False

    if not np.any(outside):
        return {"outside_mad": 0.0, "outside_psnr_db": 99.0}

    diff = np.abs(src[outside] - out[outside])
    mad = float(diff.mean())
    mse = float(np.mean(diff**2))
    psnr = 99.0 if mse < 1e-12 else 10.0 * math.log10((255.0**2) / mse)
    return {
        "outside_mad": round(mad, 3),
        "outside_psnr_db": round(psnr, 2),
    }


def validate_golden_cases_offline(
    *,
    only: set[str] | None = None,
) -> list[dict[str, Any]]:
    """Validate every golden case specification against the packaged template catalog."""

    catalog = BUILTIN_TEMPLATES_BY_ID
    results: list[dict[str, Any]] = []

    for case in GOLDEN_TEMPLATE_CASES:
        if only and case.id not in only and case.template_id not in only:
            continue
        errors: list[str] = []
        tpl = catalog.get(case.template_id)
        if tpl is None:
            errors.append(f"unknown template_id {case.template_id!r}")
        else:
            slot_map = {slot.key: slot for slot in tpl.slots}
            for slot_key in case.fixture_slots:
                if slot_key not in slot_map:
                    errors.append(f"unknown slot {slot_key!r} for {tpl.template_id}")
            for slot in tpl.slots:
                if slot.required and slot.key not in case.fixture_slots:
                    errors.append(f"missing required slot {slot.key!r} for {tpl.template_id}")
            for var in tpl.variables:
                if var.required and not case.variables.get(var.key, var.default).strip():
                    errors.append(f"missing required variable {var.key!r} for {tpl.template_id}")
            if tpl.execution_mode == "prompt_file" and not case.prompt_lines:
                errors.append(f"prompt_file template {tpl.template_id} requires prompt_lines")
            if tpl.execution_mode == "fanout" and not tpl.shots:
                errors.append(f"fanout template {tpl.template_id} has no shots")
        results.append(
            {
                "id": case.id,
                "kind": "template",
                "template_id": case.template_id,
                "status": "passed" if not errors else "failed",
                "errors": errors,
            }
        )

    for case in GOLDEN_EDIT_CASES:
        if only and case.id not in only:
            continue
        errors = []
        if not case.instruction.strip():
            errors.append("empty instruction")
        png = synthesize_fixture_png(case.fixture)
        with Image.open(io.BytesIO(png)) as fixture_img:
            report = analyze_image_quality(fixture_img)
        metrics = report["metrics"]
        if case.expect_downscaled and max(metrics["width"], metrics["height"]) <= 2048:
            errors.append(f"fixture {case.fixture!r} is not >2048px")
        results.append(
            {
                "id": case.id,
                "kind": "edit",
                "status": "passed" if not errors else "failed",
                "fixture_size": [metrics["width"], metrics["height"]],
                "errors": errors,
            }
        )

    return results


class _EvalClient:
    def __init__(self, base_url: str, *, timeout: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout

    def json(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body).encode("utf-8")
        headers = {"Content-Type": "application/json"} if body is not None else {}
        req = urllib.request.Request(
            f"{self.base_url}{path}", data=data, headers=headers, method=method
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            raw = resp.read()
            return json.loads(raw) if raw else {}

    def upload_reference(self, png_bytes: bytes, *, kind: str) -> str:
        path = (
            "/v1/identity-references"
            if kind == "identity"
            else f"/v1/edit-references?kind={kind}"
        )
        req = urllib.request.Request(
            f"{self.base_url}{path}",
            data=png_bytes,
            headers={"Content-Type": "image/png"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            payload = json.loads(resp.read())
        return str(payload["reference"]["id"])

    def download_bytes(self, path: str) -> bytes:
        with urllib.request.urlopen(f"{self.base_url}{path}", timeout=self.timeout) as resp:
            return resp.read()


def _load_fixture(name: str, fixture_dir: Path | None) -> bytes:
    if fixture_dir is not None:
        for ext in (".png", ".jpg", ".jpeg", ".webp"):
            candidate = fixture_dir / f"{name}{ext}"
            if candidate.is_file():
                return candidate.read_bytes()
    return synthesize_fixture_png(name)


def _wait_workflow_run(client: _EvalClient, run_id: str, timeout_s: float = 600.0) -> dict[str, Any]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        run = client.json("GET", f"/v1/workflow-runs/{run_id}")["run"]
        if run["status"] in ("completed", "completed_with_errors", "failed", "cancelled"):
            return run
        time.sleep(1.0)
    raise TimeoutError(f"workflow run {run_id} did not finish within {timeout_s}s")


def _wait_edit_turn(
    client: _EvalClient,
    session_id: str,
    turn_id: str,
    *,
    expect_promoted: bool = False,
    timeout_s: float = 600.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        session = client.json("GET", f"/v1/edit-sessions/{session_id}")["session"]
        turns = {t["id"]: t for t in session.get("turns", [])}
        turn = turns.get(turn_id)
        if turn is not None:
            if not expect_promoted and turn["state"] in ("succeeded", "failed", "cancelled"):
                return session, turn
            if expect_promoted:
                promoted = turn.get("promoted_jobs") or []
                if promoted and promoted[-1]["state"] in ("succeeded", "failed", "cancelled"):
                    return session, turn
        time.sleep(1.0)
    raise TimeoutError(f"edit turn {turn_id} did not finish within {timeout_s}s")


def run_live_golden_eval(
    base_url: str,
    *,
    only: set[str] | None = None,
    fixture_dir: Path | None = None,
    draft: bool = True,
    cleanup: bool = False,
) -> list[dict[str, Any]]:
    """Execute golden template and edit cases against a live Imago server."""

    client = _EvalClient(base_url)
    catalog_resp = client.json("GET", "/v1/workflow-templates")
    templates = {t["id"]: t for t in catalog_resp.get("templates", [])}
    results: list[dict[str, Any]] = []
    created_image_ids: list[str] = []
    created_run_ids: list[str] = []
    created_session_ids: list[str] = []

    try:
        for case in GOLDEN_TEMPLATE_CASES:
            if only and case.id not in only and case.template_id not in only:
                continue
            tpl = templates.get(case.template_id)
            if tpl is None:
                results.append(
                    {"id": case.id, "kind": "template", "status": "failed", "errors": ["template missing on server"]}
                )
                continue
            if not tpl.get("eligible_models"):
                results.append(
                    {"id": case.id, "kind": "template", "status": "skipped", "errors": ["no compatible model installed"]}
                )
                continue

            t0 = time.monotonic()
            errors: list[str] = []
            slots: dict[str, list[str]] = {}
            slot_meta = {s["key"]: s for s in tpl["slots"]}
            req_mode = tpl.get("required_reference_mode") or "source"
            for slot_key, fixture_name in case.fixture_slots.items():
                meta = slot_meta.get(slot_key, {})
                kind = "mask" if meta.get("mask") else ("identity" if req_mode == "identity" else "source")
                ref_id = client.upload_reference(_load_fixture(fixture_name, fixture_dir), kind=kind)
                slots[slot_key] = [ref_id]

            submission: dict[str, Any] = {
                "template_id": case.template_id,
                "name": f"Golden Eval: {case.id}",
                "slots": slots,
                "settings": {"draft": draft, "seed": 424242},
            }
            if case.variables:
                submission["variables"] = dict(case.variables)
            if tpl["execution_mode"] == "fanout":
                enabled_shots = []
                for idx, shot in enumerate(tpl.get("shots", [])):
                    shot_copy = dict(shot)
                    shot_copy["enabled"] = idx < case.max_shots
                    enabled_shots.append(shot_copy)
                submission["shots"] = enabled_shots
            elif tpl["execution_mode"] == "prompt_file":
                submission["prompt_lines"] = list(case.prompt_lines[: case.max_shots])
            elif tpl["execution_mode"] == "per_image" and case.per_image_prompt:
                submission["prompt"] = case.per_image_prompt

            run = client.json("POST", "/v1/workflow-runs", submission)["run"]
            created_run_ids.append(run["id"])
            finished = _wait_workflow_run(client, run["id"])
            elapsed = round(time.monotonic() - t0, 2)
            if finished["status"] != "completed":
                errors.append(f"run status={finished['status']}")

            alpha_ok = None
            sharpness_scores: list[float] = []
            for item in finished.get("items", []):
                outputs = item.get("outputs") or []
                if not outputs or not outputs[0].get("image"):
                    errors.append(f"item {item['index']} missing output")
                    continue
                img_rec = outputs[0]["image"]
                created_image_ids.append(img_rec["id"])
                img_bytes = client.download_bytes(img_rec["urls"]["image"])
                with Image.open(io.BytesIO(img_bytes)) as out_img:
                    q = analyze_image_quality(out_img)
                q_metrics = q["metrics"]
                sharpness_scores.append(round(float(q_metrics.get("sharpness", 0.0)), 2))
                if case.expect_alpha:
                    alpha_ok = bool(q_metrics.get("has_alpha"))
                    if not alpha_ok:
                        errors.append("expected transparent alpha channel in output")

            results.append(
                {
                    "id": case.id,
                    "kind": "template",
                    "template_id": case.template_id,
                    "model": finished.get("model"),
                    "status": "passed" if not errors else "failed",
                    "elapsed_s": elapsed,
                    "succeeded": finished["counts"]["succeeded"],
                    "total": finished["counts"]["total"],
                    "alpha_ok": alpha_ok,
                    "sharpness": sharpness_scores,
                    "errors": errors,
                }
            )

        for case in GOLDEN_EDIT_CASES:
            if only and case.id not in only:
                continue
            t0 = time.monotonic()
            errors = []
            src_bytes = _load_fixture(case.fixture, fixture_dir)
            src_ref_id = client.upload_reference(src_bytes, kind="source")
            session = client.json(
                "POST",
                "/v1/edit-sessions",
                {"title": f"Golden Eval: {case.id}", "source_reference_id": src_ref_id},
            )["session"]
            created_session_ids.append(session["id"])

            if case.expect_downscaled and not session.get("source_downscaled"):
                errors.append("expected source_downscaled=true for 4K input")

            mask_bytes: bytes | None = None
            mask_ref_id: str | None = None
            if case.masked:
                mask_bytes = synthesize_fixture_png("mask_center")
                mask_ref_id = client.upload_reference(mask_bytes, kind="mask")

            turn_payload: dict[str, Any] = {"instruction": case.instruction, "draft": True}
            if mask_ref_id:
                turn_payload["mask_reference_id"] = mask_ref_id
            turn1 = client.json(
                "POST", f"/v1/edit-sessions/{session['id']}/turns", turn_payload
            )["turn"]
            session, turn1 = _wait_edit_turn(client, session["id"], turn1["id"])
            if turn1["state"] != "succeeded" or not turn1.get("outputs"):
                errors.append(f"turn1 failed: {turn1.get('error')}")

            metrics: dict[str, Any] = {}
            if turn1.get("outputs") and turn1["outputs"][0].get("image"):
                img_rec = turn1["outputs"][0]["image"]
                created_image_ids.append(img_rec["id"])
                out_bytes = client.download_bytes(img_rec["urls"]["image"])
                if mask_bytes is not None:
                    pres = measure_outside_mask_preservation(src_bytes, out_bytes, mask_bytes)
                    metrics.update(pres)
                    if pres["outside_mad"] > case.max_outside_mask_mad:
                        errors.append(
                            f"outside-mask MAD {pres['outside_mad']} exceeded {case.max_outside_mask_mad}"
                        )

            if case.branch_instruction and not errors:
                b_turn = client.json(
                    "POST",
                    f"/v1/edit-sessions/{session['id']}/turns",
                    {"instruction": case.branch_instruction, "parent_turn_id": None, "draft": True},
                )["turn"]
                session, b_turn = _wait_edit_turn(client, session["id"], b_turn["id"])
                if b_turn["state"] != "succeeded":
                    errors.append(f"branch turn failed: {b_turn.get('error')}")
                elif b_turn.get("outputs") and b_turn["outputs"][0].get("image"):
                    created_image_ids.append(b_turn["outputs"][0]["image"]["id"])

            if case.test_retry and not errors:
                r_turn = client.json(
                    "POST",
                    f"/v1/edit-sessions/{session['id']}/turns/{turn1['id']}/retry",
                    {},
                )["turn"]
                session, r_turn = _wait_edit_turn(client, session["id"], r_turn["id"])
                if r_turn["state"] != "succeeded":
                    errors.append(f"retry turn failed: {r_turn.get('error')}")
                else:
                    if r_turn.get("seed") == turn1.get("seed"):
                        errors.append("retry reused identical seed")
                    if r_turn.get("outputs") and r_turn["outputs"][0].get("image"):
                        created_image_ids.append(r_turn["outputs"][0]["image"]["id"])

            if case.test_promote and not errors:
                client.json(
                    "POST",
                    f"/v1/edit-sessions/{session['id']}/turns/{turn1['id']}/promote",
                    {},
                )
                session, p_turn = _wait_edit_turn(
                    client, session["id"], turn1["id"], expect_promoted=True
                )
                promoted = (p_turn.get("promoted_jobs") or [])[-1]
                if promoted["state"] != "succeeded":
                    errors.append(f"promote job failed: {promoted.get('error')}")
                elif promoted.get("outputs") and promoted["outputs"][0].get("image"):
                    p_img = promoted["outputs"][0]["image"]
                    created_image_ids.append(p_img["id"])
                    metrics["promoted_size"] = [p_img["width"], p_img["height"]]

            results.append(
                {
                    "id": case.id,
                    "kind": "edit",
                    "status": "passed" if not errors else "failed",
                    "elapsed_s": round(time.monotonic() - t0, 2),
                    "metrics": metrics,
                    "errors": errors,
                }
            )
    finally:
        if cleanup:
            if created_image_ids:
                try:
                    client.json("POST", "/v1/images/delete", {"ids": created_image_ids})
                except Exception:
                    pass
            for run_id in created_run_ids:
                try:
                    client.json("DELETE", f"/v1/workflow-runs/{run_id}")
                except Exception:
                    pass
            for session_id in created_session_ids:
                try:
                    client.json("DELETE", f"/v1/edit-sessions/{session_id}")
                except Exception:
                    pass

    return results


def format_markdown_report(results: list[dict[str, Any]]) -> str:
    lines = [
        "# Imago Workflow & Edit Golden Evaluation",
        "",
        "| Case | Kind | Status | Latency | Details |",
        "| --- | --- | --- | --- | --- |",
    ]
    for row in results:
        elapsed = f"{row['elapsed_s']:.2f} s" if "elapsed_s" in row else "—"
        details = ", ".join(row.get("errors") or []) or json.dumps(
            row.get("metrics") or ({"model": row.get("model")} if row.get("model") else {}),
            ensure_ascii=False,
        )
        lines.append(
            f"| `{row['id']}` | {row['kind']} | **{row['status']}** | {elapsed} | {details} |"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Imago workflow & edit golden evaluation.")
    parser.add_argument("--dry-run", action="store_true", help="Validate all golden specs offline on CPU.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8787", help="Live Imago HTTP API base URL.")
    parser.add_argument("--only", default="", help="Comma-separated case IDs or template IDs to run.")
    parser.add_argument("--fixture-dir", type=Path, default=None, help="Optional directory of real PNG/JPG fixtures.")
    parser.add_argument("--final", action="store_true", help="Run full 4K final renders instead of fast base drafts.")
    parser.add_argument("--cleanup", action="store_true", help="Delete created eval images, runs, and sessions afterwards.")
    parser.add_argument("--output-json", type=Path, default=None, help="Write JSON results to this path.")
    parser.add_argument("--output-md", type=Path, default=None, help="Write Markdown table to this path.")
    args = parser.parse_args(argv)

    only = {item.strip() for item in args.only.split(",") if item.strip()} or None
    if args.dry_run:
        results = validate_golden_cases_offline(only=only)
    else:
        results = run_live_golden_eval(
            args.base_url,
            only=only,
            fixture_dir=args.fixture_dir,
            draft=not args.final,
            cleanup=args.cleanup,
        )

    md = format_markdown_report(results)
    print(md)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(md, encoding="utf-8")

    return 0 if all(r["status"] != "failed" for r in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
