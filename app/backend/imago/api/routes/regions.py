"""ASGI routes: region detection, SAM 2.1 segmentation, targeted redraw, and preview cache."""

from __future__ import annotations

import io
import re
import secrets
import time
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any

from PIL import Image, ImageOps
from starlette.responses import Response
from torch import Tensor

from ... import image_ops, image_output, metadata
from ...identity_references import InvalidIdentityReference
from ...image_catalog import (
    GenerationDataNotFoundError,
    ImageNotFoundError,
    InvalidGenerationDataError,
    InvalidImageRequest,
)
from ...image_description import open_image
from ...lru import LruCache
from ...region_detection import (
    DEFAULT_DETECT_LABELS,
    InvalidRegionRequest,
    detect_regions,
    region_models_status,
    segment_region,
)
from ...region_redraw import (
    InvalidRedrawRequest,
    decode_image_data_url,
    parse_region_redraw_payload,
    redraw_capabilities,
    redraw_regions,
)
from ...residency import MemoryAdmissionError
from ...workflow import _OUTPUT_LOCK as OUTPUT_LOCK
from ..runtime import (
    ApiContext,
    ApiRoute,
    MAX_REGION_REQUEST_BYTES,
    bytes_response,
    error_response,
    json_response,
    server_error_response,
)
from ..schemas import (
    ImageEnvelope,
    RegionsCapabilitiesResponse,
    RegionsDetectRequest,
    RegionsDetectResponse,
    RegionsRedrawRequest,
    RegionsRedrawResponse,
    RegionsSaveRequest,
    RegionsSegmentRequest,
    RegionsSegmentResponse,
)

PREVIEW_ID_PATTERN = re.compile(r"^[0-9a-f]{16,32}$")
MAX_PREVIEW_ENTRIES = 16
#: Previews are full-resolution PNGs; past this many bytes the oldest go.
MAX_PREVIEW_BYTES = 512 * 1024**2

RedrawRounds = tuple[tuple[dict[str, Any], ...], ...]


@dataclass(frozen=True)
class CachedRedrawPreview:
    preview_id: str
    png_bytes: bytes
    width: int
    height: int
    source_image_id: str | None
    source_prompt: str
    rounds: RedrawRounds


class RedrawPreviewStore:
    """Bounded in-memory LRU cache for iterative interactive redraw previews."""

    def __init__(self, max_entries: int = MAX_PREVIEW_ENTRIES) -> None:
        self._entries: LruCache[str, CachedRedrawPreview] = LruCache(
            max(1, int(max_entries)),
            max_bytes=MAX_PREVIEW_BYTES,
            size_of=lambda entry: len(entry.png_bytes),
        )

    def put(
        self,
        png_bytes: bytes,
        *,
        width: int,
        height: int,
        source_image_id: str | None = None,
        source_prompt: str = "",
        rounds: RedrawRounds = (),
    ) -> CachedRedrawPreview:
        preview_id = secrets.token_hex(12)
        entry = CachedRedrawPreview(
            preview_id=preview_id,
            png_bytes=png_bytes,
            width=width,
            height=height,
            source_image_id=source_image_id,
            source_prompt=source_prompt,
            rounds=rounds,
        )
        return self._entries.put(preview_id, entry)

    def get(self, preview_id: str) -> CachedRedrawPreview | None:
        return self._entries.get(preview_id)


def _open_rgb(source: Any) -> Image.Image:
    with open_image(source) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


def _region_config_snapshot(ctx: ApiContext) -> Any:
    if ctx.plane.job_config is None:
        raise InvalidRedrawRequest(
            "region endpoints require a configured generation service"
        )
    return ctx.defaults_service.config_snapshot()


def _installed_models_for_regions(ctx: ApiContext, snapshot: Any) -> list[str]:
    options = ctx.defaults_service.composer_options(snapshot)
    return list(options.get("models") or ())


def _resolve_region_source(
    ctx: ApiContext,
    payload: dict[str, Any],
) -> tuple[Image.Image, str, str | None, str, RedrawRounds]:
    if not isinstance(payload, dict):
        raise InvalidRegionRequest("request body must be a JSON object")

    preview_id = payload.get("preview_id")
    if isinstance(preview_id, str) and preview_id.strip():
        pid = preview_id.strip()
        cached = ctx.plane.region_previews.get(pid)
        if cached is None:
            raise ImageNotFoundError(
                f"redraw preview not found or expired: {pid}"
            )
        img = _open_rgb(cached.png_bytes)
        return (
            img,
            f"preview:{pid}",
            cached.source_image_id,
            cached.source_prompt,
            cached.rounds,
        )

    image_id = payload.get("image_id")
    if isinstance(image_id, str) and image_id.strip():
        iid = image_id.strip()
        record = ctx.plane.catalog.get(iid)
        img = _open_rgb(ctx.plane.catalog.read_image_bytes(record))
        source_prompt = ""
        try:
            gen = ctx.plane.catalog.generation_data(
                iid, expected_revision=record.revision
            )
            prompt_block = gen.get("prompt") if isinstance(gen, dict) else None
            if isinstance(gen, dict) and gen.get("kind") == "region_redraw":
                if isinstance(gen.get("source_prompt"), str):
                    source_prompt = gen["source_prompt"]
            elif isinstance(prompt_block, dict):
                raw_prompt = (
                    prompt_block.get("positive")
                    or prompt_block.get("user")
                    or ""
                )
                if isinstance(raw_prompt, str):
                    source_prompt = raw_prompt
        except (
            GenerationDataNotFoundError,
            InvalidGenerationDataError,
            ImageNotFoundError,
        ):
            pass
        return (
            img,
            f"image:{record.image_id}:{record.revision}",
            record.image_id,
            source_prompt,
            (),
        )

    ref_id = payload.get("reference_id")
    if isinstance(ref_id, str) and ref_id.strip():
        if ctx.plane.identity_references is None:
            raise InvalidRegionRequest("reference store is unavailable")
        rid = ref_id.strip()
        img = _open_rgb(ctx.plane.identity_references.resolve(rid))
        return img, f"ref:{rid}", None, "", ()

    data_url = payload.get("image_data_url")
    if isinstance(data_url, str) and data_url.strip():
        img, digest = decode_image_data_url(data_url)
        src_id = payload.get("source_image_id")
        return (
            img,
            digest,
            str(src_id).strip()
            if isinstance(src_id, str) and src_id.strip()
            else None,
            "",
            (),
        )

    raise InvalidRegionRequest(
        "provide one of image_id, preview_id, reference_id, or image_data_url"
    )


def _load_region_reference(
    ctx: ApiContext,
    reference_id: str | None,
    reference_image_id: str | None,
):
    if reference_id:
        if ctx.plane.identity_references is None:
            raise InvalidRedrawRequest("reference store is unavailable")
        try:
            path = ctx.plane.identity_references.resolve(reference_id)
        except InvalidIdentityReference as exc:
            raise InvalidRedrawRequest(str(exc)) from exc
        return image_ops.pil_to_tensor(_open_rgb(path)), f"ref:{reference_id}"
    if reference_image_id:
        try:
            record = ctx.plane.catalog.get(reference_image_id)
        except ImageNotFoundError as exc:
            raise InvalidRedrawRequest(
                f"reference image not found: {reference_image_id}"
            ) from exc
        return (
            image_ops.pil_to_tensor(_open_rgb(ctx.plane.catalog.read_image_bytes(record))),
            f"img:{record.image_id}:{record.revision}",
        )
    return None, None


def _save_redraw_to_gallery(
    ctx: ApiContext,
    image: Tensor,
    *,
    source_image_id: str | None,
    source_prompt: str,
    rounds: RedrawRounds,
    extension: str | None = None,
    quality: int = 95,
) -> dict[str, Any]:
    snapshot = _region_config_snapshot(ctx)
    ext = image_output.resolve_output_format(
        extension,
        error_type=InvalidRedrawRequest,
        label="format",
    )
    qual = max(1, min(100, int(quality)))
    manifest = metadata.region_redraw_manifest(
        source_image_id, source_prompt, rounds
    )
    param_lines: list[str] = []
    if manifest["prompt"].get("positive"):
        param_lines.append(manifest["prompt"]["positive"])
    summary_parts = [
        f"{item.get('label', 'custom')}:{item.get('mode', 'refine')}"
        f"({item.get('model', '')}, seed {item.get('seed', '')})"
        for round_regions in rounds
        for item in round_regions
    ]
    param_lines.append(
        f"Region redraw: {', '.join(summary_parts) if summary_parts else 'custom'}"
    )
    with OUTPUT_LOCK:
        saved_paths = image_output.save_image_batch(
            image,
            output_dir=snapshot.job_output_dir or snapshot.output_dir,
            filename="redraw-%time-%counter",
            subdir="redraw",
            extension=ext,
            quality=qual,
            metadata="\n".join(param_lines),
            generation_manifest=manifest,
        )
    if not saved_paths:
        raise RuntimeError("redraw image was not written to disk")
    ctx.plane.catalog.register_outputs(saved_paths)
    record = ctx.plane.catalog.resolve_key(saved_paths[0])
    ctx.plane.events.publish(
        "images",
        {"outputs": saved_paths, "count": len(saved_paths)},
    )
    return record.as_json(
        favorite=ctx.plane.favorites.contains(record.image_id)
    )


def get_regions_capabilities(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest(
            "regions/capabilities does not accept query parameters"
        )
    snapshot = _region_config_snapshot(ctx)
    installed = _installed_models_for_regions(ctx, snapshot)
    payload = {
        **region_models_status(snapshot.model_root),
        **redraw_capabilities(
            snapshot.model_root,
            installed,
            default_model=snapshot.dit_model_name,
        ),
    }
    return json_response(ctx, HTTPStatus.OK, payload)


def get_region_preview(ctx: ApiContext) -> Response:
    if ctx.raw_query:
        raise InvalidImageRequest(
            "region preview does not accept query parameters"
        )
    preview_id = ctx.parts[3]
    if not PREVIEW_ID_PATTERN.fullmatch(preview_id):
        raise ImageNotFoundError(f"invalid redraw preview id: {preview_id}")
    cached = ctx.plane.region_previews.get(preview_id)
    if cached is None:
        raise ImageNotFoundError(f"redraw preview not found: {preview_id}")
    return bytes_response(
        ctx,
        HTTPStatus.OK,
        cached.png_bytes,
        "image/png",
        cache_control="private, max-age=3600",
    )


def post_regions_detect(ctx: ApiContext) -> Response:
    payload = ctx.body
    try:
        snapshot = _region_config_snapshot(ctx)
        img, cache_key, *_ = _resolve_region_source(ctx, payload)
        labels = payload.get("labels", DEFAULT_DETECT_LABELS)
        if not isinstance(labels, list):
            raise InvalidRegionRequest("labels must be an array of strings")
        threshold = float(payload.get("threshold", 0.45))
        max_regions = int(payload.get("max_regions", 16))
        refine_masks = bool(payload.get("refine_masks", True))
    except (
        InvalidRegionRequest,
        InvalidIdentityReference,
        ValueError,
        TypeError,
    ) as exc:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_region_request",
            str(exc),
            close_connection=True,
        )

    t0 = time.perf_counter()
    try:
        with ctx.plane.region_analysis_lock:
            regions = detect_regions(
                img,
                snapshot.model_root,
                snapshot.device,
                labels=labels,
                threshold=threshold,
                max_regions=max_regions,
                refine_masks=refine_masks,
                image_key=cache_key,
            )
    except FileNotFoundError as exc:
        return error_response(
            HTTPStatus.SERVICE_UNAVAILABLE,
            "region_models_unavailable",
            str(exc),
            close_connection=True,
        )
    except InvalidRegionRequest as exc:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_region_request",
            str(exc),
            close_connection=True,
        )
    except Exception:
        return server_error_response(
            "region_detection_failed",
            "Region detection could not process this image",
            "region detection failed",
            close_connection=True,
        )

    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "image": {"width": img.width, "height": img.height},
            "regions": [r.as_json() for r in regions],
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        },
    )


def post_regions_segment(ctx: ApiContext) -> Response:
    payload = ctx.body
    try:
        snapshot = _region_config_snapshot(ctx)
        img, cache_key, *_ = _resolve_region_source(ctx, payload)
        raw_points = payload.get("points") or []
        if not isinstance(raw_points, list):
            raise InvalidRegionRequest("points must be an array")
        points: list[tuple[float, float]] = []
        point_labels: list[int] = []
        for pt in raw_points:
            if not isinstance(pt, dict) or "x" not in pt or "y" not in pt:
                raise InvalidRegionRequest(
                    "each point must contain numeric x and y"
                )
            points.append((float(pt["x"]), float(pt["y"])))
            point_labels.append(1 if int(pt.get("label", 1)) > 0 else 0)
        raw_box = payload.get("box")
        box = None
        if raw_box is not None:
            if not isinstance(raw_box, list) or len(raw_box) != 4:
                raise InvalidRegionRequest(
                    "box must be a 4-element numeric array [x0, y0, x1, y1]"
                )
            box = [float(v) for v in raw_box]
    except (
        InvalidRegionRequest,
        InvalidIdentityReference,
        ValueError,
        TypeError,
    ) as exc:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_region_request",
            str(exc),
            close_connection=True,
        )

    t0 = time.perf_counter()
    try:
        with ctx.plane.region_analysis_lock:
            seg = segment_region(
                img,
                snapshot.model_root,
                snapshot.device,
                points=points,
                point_labels=point_labels,
                box=box,
                image_key=cache_key,
            )
    except FileNotFoundError as exc:
        return error_response(
            HTTPStatus.SERVICE_UNAVAILABLE,
            "region_models_unavailable",
            str(exc),
            close_connection=True,
        )
    except InvalidRegionRequest as exc:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_region_request",
            str(exc),
            close_connection=True,
        )
    except Exception:
        return server_error_response(
            "region_segmentation_failed",
            "Interactive segmentation could not process this image",
            "region segmentation failed",
            close_connection=True,
        )

    return json_response(
        ctx,
        HTTPStatus.OK,
        {
            "image": {"width": img.width, "height": img.height},
            **seg.as_json(),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        },
    )


def post_regions_redraw(ctx: ApiContext) -> Response:
    payload = ctx.body
    try:
        snapshot = _region_config_snapshot(ctx)
        img, _, source_image_id, source_prompt, earlier_rounds = (
            _resolve_region_source(ctx, payload)
        )
        raw_regions = payload.get("regions")
        if not isinstance(raw_regions, list) or not raw_regions:
            raise InvalidRedrawRequest("regions must be a non-empty list")
        specs = [
            parse_region_redraw_payload(
                item,
                image_size=(img.width, img.height),
                load_reference=lambda rid, riid: _load_region_reference(
                    ctx, rid, riid
                ),
            )
            for item in raw_regions
        ]
        save_to_gallery = bool(payload.get("save_to_gallery", False))
        save_format = image_output.resolve_output_format(
            payload.get("format"),
            error_type=InvalidRedrawRequest,
            label="format",
        )
        save_quality = int(payload.get("quality", 95))
        installed = _installed_models_for_regions(ctx, snapshot)
    except (
        InvalidRegionRequest,
        InvalidIdentityReference,
        ValueError,
        TypeError,
    ) as exc:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_redraw_request",
            str(exc),
            close_connection=True,
        )

    if not ctx.plane.region_redraw_gate.acquire(blocking=False):
        return error_response(
            HTTPStatus.CONFLICT,
            "redraw_busy",
            "another region redraw is already running",
            close_connection=True,
        )
    try:
        runner = ctx.plane.region_redrawer
        if runner is not None:
            result = runner(
                snapshot,
                img,
                specs,
                source_prompt=source_prompt,
                installed_models=installed,
            )
        else:
            result = redraw_regions(
                snapshot,
                img,
                specs,
                source_prompt=source_prompt,
                installed_models=installed,
            )
        pil_out = image_ops.tensor_to_pil(result.image)
        buf = io.BytesIO()
        pil_out.save(buf, format="PNG", compress_level=1)
        png_bytes = buf.getvalue()
        applied_json = tuple(item.as_json() for item in result.regions_applied)
        rounds = (*earlier_rounds, applied_json)
        cached = ctx.plane.region_previews.put(
            png_bytes,
            width=result.width,
            height=result.height,
            source_image_id=source_image_id,
            source_prompt=source_prompt,
            rounds=rounds,
        )
        saved_image = None
        if save_to_gallery:
            saved_image = _save_redraw_to_gallery(
                ctx,
                result.image,
                source_image_id=source_image_id,
                source_prompt=source_prompt,
                rounds=rounds,
                extension=save_format,
                quality=save_quality,
            )
    except InvalidRegionRequest as exc:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_redraw_request",
            str(exc),
            close_connection=True,
        )
    except MemoryAdmissionError as exc:
        return error_response(
            HTTPStatus.SERVICE_UNAVAILABLE,
            "insufficient_vram",
            str(exc),
            close_connection=True,
        )
    except Exception:
        return server_error_response(
            "redraw_failed",
            "Region redraw failed while rendering the selected mask",
            "region redraw failed",
            close_connection=True,
        )
    finally:
        ctx.plane.region_redraw_gate.release()

    body: dict[str, Any] = {
        "preview_id": cached.preview_id,
        "preview_url": f"/v1/regions/previews/{cached.preview_id}",
        "width": result.width,
        "height": result.height,
        "total_ms": round(result.total_ms, 1),
        "regions_applied": list(applied_json),
    }
    if saved_image is not None:
        body["image"] = saved_image
    return json_response(ctx, HTTPStatus.OK, body)


def post_regions_save(ctx: ApiContext) -> Response:
    payload = ctx.body
    try:
        if not isinstance(payload, dict):
            raise InvalidRedrawRequest("request body must be a JSON object")
        preview_id = payload.get("preview_id")
        extension = image_output.resolve_output_format(
            payload.get("format"),
            error_type=InvalidRedrawRequest,
            label="format",
        )
        quality = int(payload.get("quality", 95))
        if isinstance(preview_id, str) and preview_id.strip():
            cached = ctx.plane.region_previews.get(preview_id.strip())
            if cached is None:
                raise ImageNotFoundError(
                    f"redraw preview not found or expired: {preview_id}"
                )
            image = image_ops.pil_to_tensor(_open_rgb(cached.png_bytes))
            source_image_id = cached.source_image_id
            source_prompt = cached.source_prompt
            rounds = cached.rounds
        elif (
            isinstance(payload.get("image_data_url"), str)
            and payload["image_data_url"].strip()
        ):
            img, _ = decode_image_data_url(payload["image_data_url"])
            image = image_ops.pil_to_tensor(img)
            raw_src = payload.get("source_image_id")
            source_image_id = (
                str(raw_src).strip()
                if isinstance(raw_src, str) and raw_src.strip()
                else None
            )
            source_prompt = str(payload.get("source_prompt") or "")
            rounds = ()
        else:
            raise InvalidRedrawRequest(
                "provide preview_id or image_data_url to save"
            )
        saved_image = _save_redraw_to_gallery(
            ctx,
            image,
            source_image_id=source_image_id,
            source_prompt=source_prompt,
            rounds=rounds,
            extension=extension,
            quality=quality,
        )
    except ImageNotFoundError as exc:
        return error_response(
            HTTPStatus.NOT_FOUND,
            "image_not_found",
            str(exc),
            close_connection=True,
        )
    except (InvalidRegionRequest, ValueError, TypeError) as exc:
        return error_response(
            HTTPStatus.BAD_REQUEST,
            "invalid_redraw_request",
            str(exc),
            close_connection=True,
        )
    except Exception:
        return server_error_response(
            "redraw_save_failed",
            "Could not save the redrawn image to the gallery",
            "saving redrawn image failed",
            close_connection=True,
        )
    return json_response(ctx, HTTPStatus.CREATED, {"image": saved_image})


ROUTES: tuple[ApiRoute, ...] = (
    ApiRoute(
        method="GET",
        openapi_path="/v1/regions/capabilities",
        matches=lambda path, _q, _p: path == "/v1/regions/capabilities",
        handler=get_regions_capabilities,
        summary="Inspect region detection, segmentation, and redraw capabilities",
        tag="regions",
        response_model=RegionsCapabilitiesResponse,
    ),
    ApiRoute(
        method="GET",
        openapi_path="/v1/regions/previews/{preview_id}",
        matches=lambda _path, _q, parts: len(parts) == 4 and parts[:3] == ["v1", "regions", "previews"],
        handler=get_region_preview,
        summary="Fetch a transient region redraw PNG preview",
        tag="regions",
        response_media_type="image/png",
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/regions/detect",
        matches=lambda path, _q, _p: path == "/v1/regions/detect",
        handler=post_regions_detect,
        summary="Detect semantic regions and refine masks in an image",
        tag="regions",
        requires=("job_config",),
        body_kind="json",
        max_bytes=MAX_REGION_REQUEST_BYTES,
        request_model=RegionsDetectRequest,
        response_model=RegionsDetectResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/regions/segment",
        matches=lambda path, _q, _p: path == "/v1/regions/segment",
        handler=post_regions_segment,
        summary="Run interactive point/box SAM 2.1 segmentation",
        tag="regions",
        requires=("job_config",),
        body_kind="json",
        max_bytes=MAX_REGION_REQUEST_BYTES,
        request_model=RegionsSegmentRequest,
        response_model=RegionsSegmentResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/regions/redraw",
        matches=lambda path, _q, _p: path == "/v1/regions/redraw",
        handler=post_regions_redraw,
        summary="Redraw masked regions and return a preview or saved image",
        tag="regions",
        requires=("job_config",),
        body_kind="json",
        max_bytes=MAX_REGION_REQUEST_BYTES,
        request_model=RegionsRedrawRequest,
        response_model=RegionsRedrawResponse,
    ),
    ApiRoute(
        method="POST",
        openapi_path="/v1/regions/save",
        matches=lambda path, _q, _p: path == "/v1/regions/save",
        handler=post_regions_save,
        summary="Persist a redraw preview or data URL to the gallery",
        tag="regions",
        requires=("job_config",),
        body_kind="json",
        max_bytes=MAX_REGION_REQUEST_BYTES,
        request_model=RegionsSaveRequest,
        response_model=ImageEnvelope,
        response_status=int(HTTPStatus.CREATED),
    ),
)
