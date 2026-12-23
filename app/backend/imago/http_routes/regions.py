"""HTTP API routes for region detection, SAM 2.1 segmentation, and targeted redraw."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, replace
from http import HTTPStatus
import io
import re
import secrets
import threading
import time
from typing import Any

from PIL import Image, ImageOps

from .. import image_ops, image_output
from ..http_api import ImageNotFoundError, InvalidImageRequest, logger
from ..identity_references import InvalidIdentityReference
from ..region_detection import (
    DEFAULT_DETECT_LABELS,
    InvalidRegionRequest,
    detect_regions,
    region_models_status,
    segment_region,
)
from ..region_redraw import (
    InvalidRedrawRequest,
    decode_image_data_url,
    parse_region_redraw_payload,
    redraw_capabilities,
    redraw_regions,
)
from ..residency import MemoryAdmissionError

PREVIEW_ID_PATTERN = re.compile(r"^[0-9a-f]{16,32}$")
MAX_PREVIEW_ENTRIES = 16
MAX_REGION_REQUEST_BYTES = 40 * 1024 * 1024


@dataclass(frozen=True)
class CachedRedrawPreview:
    preview_id: str
    png_bytes: bytes
    width: int
    height: int
    source_image_id: str | None
    source_prompt: str
    regions_applied: tuple[dict[str, Any], ...]


class RedrawPreviewStore:
    """Bounded in-memory LRU cache for iterative interactive redraw previews."""

    def __init__(self, max_entries: int = MAX_PREVIEW_ENTRIES) -> None:
        self._max_entries = max(1, int(max_entries))
        self._lock = threading.Lock()
        self._entries: OrderedDict[str, CachedRedrawPreview] = OrderedDict()

    def put(
        self,
        png_bytes: bytes,
        *,
        width: int,
        height: int,
        source_image_id: str | None = None,
        source_prompt: str = "",
        regions_applied: tuple[dict[str, Any], ...] = (),
    ) -> CachedRedrawPreview:
        preview_id = secrets.token_hex(12)
        entry = CachedRedrawPreview(
            preview_id=preview_id,
            png_bytes=png_bytes,
            width=width,
            height=height,
            source_image_id=source_image_id,
            source_prompt=source_prompt,
            regions_applied=regions_applied,
        )
        with self._lock:
            self._entries[preview_id] = entry
            self._entries.move_to_end(preview_id)
            while len(self._entries) > self._max_entries:
                self._entries.popitem(last=False)
        return entry

    def get(self, preview_id: str) -> CachedRedrawPreview | None:
        with self._lock:
            entry = self._entries.get(preview_id)
            if entry is not None:
                self._entries.move_to_end(preview_id)
            return entry


class RegionRoutes:
    """Interactive and automatic face/hand/region detection, segmentation, and redraw."""

    def _region_config_snapshot(self):
        if self.job_config is None:
            raise InvalidRedrawRequest("region endpoints require a configured generation service")
        with self.api._defaults_lock:
            return replace(self.job_config, loras=list(self.job_config.loras))

    def _installed_models_for_regions(self, snapshot: Any) -> list[str]:
        options = self.api._composer_options_for(snapshot)
        return list(options.get("models") or ())

    def _resolve_region_source(
        self,
        payload: dict[str, Any],
    ) -> tuple[Image.Image, str, str | None, str]:
        """Resolve an input image from ``preview_id``, ``image_id``, ``reference_id``, or ``image_data_url``.

        Returns ``(pil_rgb, cache_key, source_image_id, source_prompt)``.
        """
        if not isinstance(payload, dict):
            raise InvalidRegionRequest("request body must be a JSON object")

        preview_id = payload.get("preview_id")
        if isinstance(preview_id, str) and preview_id.strip():
            pid = preview_id.strip()
            cached = self.api._region_previews.get(pid)
            if cached is None:
                raise ImageNotFoundError(f"redraw preview not found or expired: {pid}")
            with Image.open(io.BytesIO(cached.png_bytes)) as opened:
                img = opened.convert("RGB")
            return img, f"preview:{pid}", cached.source_image_id, cached.source_prompt

        image_id = payload.get("image_id")
        if isinstance(image_id, str) and image_id.strip():
            iid = image_id.strip()
            record = self.catalog.get(iid)
            with Image.open(record.path) as opened:
                img = ImageOps.exif_transpose(opened).convert("RGB")
            source_prompt = ""
            try:
                gen = self.catalog.generation_data(iid, expected_revision=record.revision)
                prompt_block = gen.get("prompt") if isinstance(gen, dict) else None
                if isinstance(prompt_block, dict):
                    raw_prompt = prompt_block.get("positive") or prompt_block.get("user") or ""
                    if isinstance(raw_prompt, str):
                        source_prompt = raw_prompt
            except Exception:
                pass
            return img, f"image:{record.image_id}:{record.revision}", record.image_id, source_prompt

        ref_id = payload.get("reference_id")
        if isinstance(ref_id, str) and ref_id.strip():
            if self.identity_references is None:
                raise InvalidRegionRequest("reference store is unavailable")
            rid = ref_id.strip()
            ref_path = self.identity_references.resolve(rid)
            with Image.open(ref_path) as opened:
                img = ImageOps.exif_transpose(opened).convert("RGB")
            return img, f"ref:{rid}", None, ""

        data_url = payload.get("image_data_url")
        if isinstance(data_url, str) and data_url.strip():
            img, digest = decode_image_data_url(data_url)
            src_id = payload.get("source_image_id")
            return (
                img,
                digest,
                str(src_id).strip() if isinstance(src_id, str) and src_id.strip() else None,
                "",
            )

        raise InvalidRegionRequest(
            "provide one of image_id, preview_id, reference_id, or image_data_url"
        )

    def _load_region_reference(
        self,
        reference_id: str | None,
        reference_image_id: str | None,
    ):
        if reference_id:
            if self.identity_references is None:
                raise InvalidRedrawRequest("reference store is unavailable")
            try:
                path = self.identity_references.resolve(reference_id)
            except InvalidIdentityReference as exc:
                raise InvalidRedrawRequest(str(exc)) from exc
            with Image.open(path) as opened:
                rgb = ImageOps.exif_transpose(opened).convert("RGB")
            return image_ops.pil_to_tensor(rgb), f"ref:{reference_id}"
        if reference_image_id:
            try:
                record = self.catalog.get(reference_image_id)
            except ImageNotFoundError as exc:
                raise InvalidRedrawRequest(f"reference image not found: {reference_image_id}") from exc
            with Image.open(record.path) as opened:
                rgb = ImageOps.exif_transpose(opened).convert("RGB")
            return image_ops.pil_to_tensor(rgb), f"img:{record.image_id}:{record.revision}"
        return None, None

    def _save_redraw_to_gallery(
        self,
        png_bytes: bytes,
        *,
        source_image_id: str | None,
        source_prompt: str,
        regions_applied: tuple[dict[str, Any], ...],
        extension: str = "png",
        quality: int = 95,
    ) -> dict[str, Any]:
        snapshot = self._region_config_snapshot()
        with Image.open(io.BytesIO(png_bytes)) as opened:
            tensor = image_ops.pil_to_tensor(opened.convert("RGB"))
        ext = str(extension or "png").strip().lower()
        if ext == "jpeg":
            ext = "jpg"
        if ext not in ("png", "jpg", "webp"):
            raise InvalidRedrawRequest("format must be png, jpg, or webp")
        qual = max(1, min(100, int(quality)))

        manifest: dict[str, Any] = {
            "kind": "region_redraw",
            "source_image_id": source_image_id,
            "prompt": {"positive": source_prompt} if source_prompt else {},
            "regions_applied": list(regions_applied),
        }
        param_lines: list[str] = []
        if source_prompt:
            param_lines.append(source_prompt)
        summary_parts = [
            f"{item.get('label', 'custom')}:{item.get('mode', 'refine')}({item.get('model', '')})"
            for item in regions_applied
        ]
        param_lines.append(
            f"Steps: 1, Region redraw: {', '.join(summary_parts) if summary_parts else 'custom'}"
        )
        saved_paths = image_output.save_image_batch(
            tensor,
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
        self.catalog.register_output_paths(saved_paths)
        record = self.catalog.resolve_output_path(saved_paths[0])
        self.events.publish(
            "images",
            {"outputs": saved_paths, "count": len(saved_paths)},
        )
        return record.as_json(favorite=self.favorites.contains(record.image_id))

    def _get_regions_capabilities(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest("regions/capabilities does not accept query parameters")
        snapshot = self._region_config_snapshot()
        installed = self._installed_models_for_regions(snapshot)
        payload = {
            **region_models_status(snapshot.model_root),
            **redraw_capabilities(
                snapshot.model_root,
                installed,
                default_model=snapshot.dit_model_name,
            ),
        }
        self._json(HTTPStatus.OK, payload)

    def _get_region_preview(self, target: Any, parts: list[str]) -> None:
        if target.query:
            raise InvalidImageRequest("region preview does not accept query parameters")
        preview_id = parts[3]
        if not PREVIEW_ID_PATTERN.fullmatch(preview_id):
            raise ImageNotFoundError(f"invalid redraw preview id: {preview_id}")
        cached = self.api._region_previews.get(preview_id)
        if cached is None:
            raise ImageNotFoundError(f"redraw preview not found: {preview_id}")
        self._headers(
            HTTPStatus.OK,
            "image/png",
            len(cached.png_bytes),
            cache_control="private, max-age=3600",
        )
        if self.command != "HEAD":
            self.wfile.write(cached.png_bytes)

    def _post_regions_detect(self, payload: Any) -> None:
        try:
            snapshot = self._region_config_snapshot()
            img, cache_key, _, _ = self._resolve_region_source(payload)
            labels = payload.get("labels", DEFAULT_DETECT_LABELS)
            if not isinstance(labels, list):
                raise InvalidRegionRequest("labels must be an array of strings")
            threshold = float(payload.get("threshold", 0.45))
            max_regions = int(payload.get("max_regions", 16))
            refine_masks = bool(payload.get("refine_masks", True))
        except ImageNotFoundError as exc:
            self._error(HTTPStatus.NOT_FOUND, "image_not_found", str(exc))
            return
        except (InvalidRegionRequest, InvalidIdentityReference, ValueError, TypeError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_region_request", str(exc))
            return

        t0 = time.perf_counter()
        try:
            with self.api._region_analysis_lock:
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
            self._error(HTTPStatus.SERVICE_UNAVAILABLE, "region_models_unavailable", str(exc))
            return
        except InvalidRegionRequest as exc:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_region_request", str(exc))
            return
        except Exception:
            logger.exception("region detection failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "region_detection_failed",
                "Region detection could not process this image",
            )
            return

        self._json(
            HTTPStatus.OK,
            {
                "image": {"width": img.width, "height": img.height},
                "regions": [r.as_json() for r in regions],
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            },
        )

    def _post_regions_segment(self, payload: Any) -> None:
        try:
            snapshot = self._region_config_snapshot()
            img, cache_key, _, _ = self._resolve_region_source(payload)
            raw_points = payload.get("points") or []
            if not isinstance(raw_points, list):
                raise InvalidRegionRequest("points must be an array")
            points: list[tuple[float, float]] = []
            point_labels: list[int] = []
            for pt in raw_points:
                if not isinstance(pt, dict) or "x" not in pt or "y" not in pt:
                    raise InvalidRegionRequest("each point must contain numeric x and y")
                points.append((float(pt["x"]), float(pt["y"])))
                point_labels.append(1 if int(pt.get("label", 1)) > 0 else 0)
            raw_box = payload.get("box")
            box = None
            if raw_box is not None:
                if not isinstance(raw_box, list) or len(raw_box) != 4:
                    raise InvalidRegionRequest("box must be a 4-element numeric array [x0, y0, x1, y1]")
                box = [float(v) for v in raw_box]
        except ImageNotFoundError as exc:
            self._error(HTTPStatus.NOT_FOUND, "image_not_found", str(exc))
            return
        except (InvalidRegionRequest, InvalidIdentityReference, ValueError, TypeError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_region_request", str(exc))
            return

        t0 = time.perf_counter()
        try:
            with self.api._region_analysis_lock:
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
            self._error(HTTPStatus.SERVICE_UNAVAILABLE, "region_models_unavailable", str(exc))
            return
        except InvalidRegionRequest as exc:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_region_request", str(exc))
            return
        except Exception:
            logger.exception("region segmentation failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "region_segmentation_failed",
                "Interactive segmentation could not process this image",
            )
            return

        self._json(
            HTTPStatus.OK,
            {
                "image": {"width": img.width, "height": img.height},
                **seg.as_json(),
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            },
        )

    def _post_regions_redraw(self, payload: Any) -> None:
        try:
            snapshot = self._region_config_snapshot()
            img, _, source_image_id, source_prompt = self._resolve_region_source(payload)
            raw_regions = payload.get("regions")
            if not isinstance(raw_regions, list) or not raw_regions:
                raise InvalidRedrawRequest("regions must be a non-empty list")
            specs = [
                parse_region_redraw_payload(
                    item,
                    image_size=(img.width, img.height),
                    load_reference=self._load_region_reference,
                )
                for item in raw_regions
            ]
            save_to_gallery = bool(payload.get("save_to_gallery", False))
            save_format = str(payload.get("format") or "png")
            save_quality = int(payload.get("quality", 95))
            installed = self._installed_models_for_regions(snapshot)
        except ImageNotFoundError as exc:
            self._error(HTTPStatus.NOT_FOUND, "image_not_found", str(exc))
            return
        except (InvalidRegionRequest, InvalidIdentityReference, ValueError, TypeError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_redraw_request", str(exc))
            return

        if not self.api._region_redraw_gate.acquire(blocking=False):
            self._error(
                HTTPStatus.CONFLICT,
                "redraw_busy",
                "another region redraw is already running",
            )
            return
        try:
            runner = self.api.region_redrawer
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
            pil_out.save(buf, format="PNG")
            png_bytes = buf.getvalue()
            applied_json = tuple(item.as_json() for item in result.regions_applied)
            cached = self.api._region_previews.put(
                png_bytes,
                width=result.width,
                height=result.height,
                source_image_id=source_image_id,
                source_prompt=source_prompt,
                regions_applied=applied_json,
            )
            saved_image = None
            if save_to_gallery:
                saved_image = self._save_redraw_to_gallery(
                    png_bytes,
                    source_image_id=source_image_id,
                    source_prompt=source_prompt,
                    regions_applied=applied_json,
                    extension=save_format,
                    quality=save_quality,
                )
        except InvalidRegionRequest as exc:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_redraw_request", str(exc))
            return
        except MemoryAdmissionError as exc:
            self._error(HTTPStatus.SERVICE_UNAVAILABLE, "insufficient_vram", str(exc))
            return
        except Exception:
            logger.exception("region redraw failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "redraw_failed",
                "Region redraw failed while rendering the selected mask",
            )
            return
        finally:
            self.api._region_redraw_gate.release()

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
        self._json(HTTPStatus.OK, body)

    def _post_regions_save(self, payload: Any) -> None:
        try:
            if not isinstance(payload, dict):
                raise InvalidRedrawRequest("request body must be a JSON object")
            preview_id = payload.get("preview_id")
            extension = str(payload.get("format") or "png")
            quality = int(payload.get("quality", 95))
            if isinstance(preview_id, str) and preview_id.strip():
                cached = self.api._region_previews.get(preview_id.strip())
                if cached is None:
                    raise ImageNotFoundError(f"redraw preview not found or expired: {preview_id}")
                png_bytes = cached.png_bytes
                source_image_id = cached.source_image_id
                source_prompt = cached.source_prompt
                regions_applied = cached.regions_applied
            elif isinstance(payload.get("image_data_url"), str) and payload["image_data_url"].strip():
                img, _ = decode_image_data_url(payload["image_data_url"])
                buf = io.BytesIO()
                img.save(buf, format="PNG")
                png_bytes = buf.getvalue()
                raw_src = payload.get("source_image_id")
                source_image_id = (
                    str(raw_src).strip() if isinstance(raw_src, str) and raw_src.strip() else None
                )
                source_prompt = str(payload.get("source_prompt") or "")
                regions_applied = ()
            else:
                raise InvalidRedrawRequest("provide preview_id or image_data_url to save")
            saved_image = self._save_redraw_to_gallery(
                png_bytes,
                source_image_id=source_image_id,
                source_prompt=source_prompt,
                regions_applied=regions_applied,
                extension=extension,
                quality=quality,
            )
        except ImageNotFoundError as exc:
            self._error(HTTPStatus.NOT_FOUND, "image_not_found", str(exc))
            return
        except (InvalidRegionRequest, ValueError, TypeError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_redraw_request", str(exc))
            return
        except Exception:
            logger.exception("saving redrawn image failed")
            self._error(
                HTTPStatus.INTERNAL_SERVER_ERROR,
                "redraw_save_failed",
                "Could not save the redrawn image to the gallery",
            )
            return
        self._json(HTTPStatus.CREATED, {"image": saved_image})
