"""HTTP API routes for region detection, SAM 2.1 segmentation, and targeted redraw."""

from __future__ import annotations

from dataclasses import dataclass
from http import HTTPStatus
import io
import re
import secrets
import time
from typing import Any

from PIL import Image, ImageOps
from torch import Tensor

from .. import image_ops, image_output, metadata
from ..image_description import open_image
from ..lru import LruCache
from ..image_catalog import (
    GenerationDataNotFoundError,
    ImageNotFoundError,
    InvalidGenerationDataError,
    InvalidImageRequest,
)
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
from ..workflow import _OUTPUT_LOCK as OUTPUT_LOCK

PREVIEW_ID_PATTERN = re.compile(r"^[0-9a-f]{16,32}$")
MAX_PREVIEW_ENTRIES = 16
#: Previews are full-resolution PNGs; past this many bytes the oldest go.
MAX_PREVIEW_BYTES = 512 * 1024**2

#: Redraw rounds, oldest first; each holds the regions that round redrew.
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
            max(1, int(max_entries)), max_bytes=MAX_PREVIEW_BYTES, size_of=lambda entry: len(entry.png_bytes),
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
    """A trusted local image (a file or preview bytes), upright, as RGB."""
    with open_image(source) as opened:
        return ImageOps.exif_transpose(opened).convert("RGB")


class RegionRoutes:
    """Interactive and automatic face/hand/region detection, segmentation, and redraw."""

    def _region_config_snapshot(self):
        if self.job_config is None:
            raise InvalidRedrawRequest("region endpoints require a configured generation service")
        return self.api.defaults_service.config_snapshot()

    def _installed_models_for_regions(self, snapshot: Any) -> list[str]:
        options = self.api.defaults_service.composer_options(snapshot)
        return list(options.get("models") or ())

    def _resolve_region_source(
        self,
        payload: dict[str, Any],
    ) -> tuple[Image.Image, str, str | None, str, RedrawRounds]:
        """Resolve an input image from ``preview_id``, ``image_id``, ``reference_id``, or ``image_data_url``.

        Returns ``(pil_rgb, cache_key, source_image_id, source_prompt,
        rounds)``, where ``rounds`` are the redraws a preview already holds.
        """
        if not isinstance(payload, dict):
            raise InvalidRegionRequest("request body must be a JSON object")

        preview_id = payload.get("preview_id")
        if isinstance(preview_id, str) and preview_id.strip():
            pid = preview_id.strip()
            cached = self.api.control_plane.region_previews.get(pid)
            if cached is None:
                raise ImageNotFoundError(f"redraw preview not found or expired: {pid}")
            img = _open_rgb(cached.png_bytes)
            return img, f"preview:{pid}", cached.source_image_id, cached.source_prompt, cached.rounds

        image_id = payload.get("image_id")
        if isinstance(image_id, str) and image_id.strip():
            iid = image_id.strip()
            record = self.catalog.get(iid)
            img = _open_rgb(record.path)
            source_prompt = ""
            try:
                gen = self.catalog.generation_data(iid, expected_revision=record.revision)
                prompt_block = gen.get("prompt") if isinstance(gen, dict) else None
                if isinstance(gen, dict) and gen.get("kind") == "region_redraw":
                    # A saved redraw's prompt holds the region prompts; the
                    # prompt of the photo it redrew carries on.
                    if isinstance(gen.get("source_prompt"), str):
                        source_prompt = gen["source_prompt"]
                elif isinstance(prompt_block, dict):
                    raw_prompt = prompt_block.get("positive") or prompt_block.get("user") or ""
                    if isinstance(raw_prompt, str):
                        source_prompt = raw_prompt
            except (GenerationDataNotFoundError, InvalidGenerationDataError, ImageNotFoundError):
                pass  # An image without readable generation data has no source prompt.
            return img, f"image:{record.image_id}:{record.revision}", record.image_id, source_prompt, ()

        ref_id = payload.get("reference_id")
        if isinstance(ref_id, str) and ref_id.strip():
            if self.identity_references is None:
                raise InvalidRegionRequest("reference store is unavailable")
            rid = ref_id.strip()
            img = _open_rgb(self.identity_references.resolve(rid))
            return img, f"ref:{rid}", None, "", ()

        data_url = payload.get("image_data_url")
        if isinstance(data_url, str) and data_url.strip():
            img, digest = decode_image_data_url(data_url)
            src_id = payload.get("source_image_id")
            return (
                img,
                digest,
                str(src_id).strip() if isinstance(src_id, str) and src_id.strip() else None,
                "",
                (),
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
            return image_ops.pil_to_tensor(_open_rgb(path)), f"ref:{reference_id}"
        if reference_image_id:
            try:
                record = self.catalog.get(reference_image_id)
            except ImageNotFoundError as exc:
                raise InvalidRedrawRequest(f"reference image not found: {reference_image_id}") from exc
            return image_ops.pil_to_tensor(_open_rgb(record.path)), f"img:{record.image_id}:{record.revision}"
        return None, None

    def _save_redraw_to_gallery(
        self,
        image: Tensor,
        *,
        source_image_id: str | None,
        source_prompt: str,
        rounds: RedrawRounds,
        extension: str | None = None,
        quality: int = 95,
    ) -> dict[str, Any]:
        snapshot = self._region_config_snapshot()
        ext = image_output.resolve_output_format(
            extension,
            error_type=InvalidRedrawRequest,
            label="format",
        )
        qual = max(1, min(100, int(quality)))

        manifest = metadata.region_redraw_manifest(source_image_id, source_prompt, rounds)
        param_lines: list[str] = []
        if manifest["prompt"].get("positive"):
            param_lines.append(manifest["prompt"]["positive"])
        summary_parts = [
            f"{item.get('label', 'custom')}:{item.get('mode', 'refine')}"
            f"({item.get('model', '')}, seed {item.get('seed', '')})"
            for round_regions in rounds
            for item in round_regions
        ]
        param_lines.append(f"Region redraw: {', '.join(summary_parts) if summary_parts else 'custom'}")
        # Names are allocated under the lock every other save takes.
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
        cached = self.api.control_plane.region_previews.get(preview_id)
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
            img, cache_key, *_ = self._resolve_region_source(payload)
            labels = payload.get("labels", DEFAULT_DETECT_LABELS)
            if not isinstance(labels, list):
                raise InvalidRegionRequest("labels must be an array of strings")
            threshold = float(payload.get("threshold", 0.45))
            max_regions = int(payload.get("max_regions", 16))
            refine_masks = bool(payload.get("refine_masks", True))
        except (InvalidRegionRequest, InvalidIdentityReference, ValueError, TypeError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_region_request", str(exc))
            return

        t0 = time.perf_counter()
        try:
            with self.api.control_plane.region_analysis_lock:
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
            self._server_error(
                "region_detection_failed",
                "Region detection could not process this image",
                "region detection failed",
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
            img, cache_key, *_ = self._resolve_region_source(payload)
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
        except (InvalidRegionRequest, InvalidIdentityReference, ValueError, TypeError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_region_request", str(exc))
            return

        t0 = time.perf_counter()
        try:
            with self.api.control_plane.region_analysis_lock:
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
            self._server_error(
                "region_segmentation_failed",
                "Interactive segmentation could not process this image",
                "region segmentation failed",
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
            img, _, source_image_id, source_prompt, earlier_rounds = self._resolve_region_source(payload)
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
            save_format = image_output.resolve_output_format(
                payload.get("format"),
                error_type=InvalidRedrawRequest,
                label="format",
            )
            save_quality = int(payload.get("quality", 95))
            installed = self._installed_models_for_regions(snapshot)
        except (InvalidRegionRequest, InvalidIdentityReference, ValueError, TypeError) as exc:
            self._error(HTTPStatus.BAD_REQUEST, "invalid_redraw_request", str(exc))
            return

        if not self.api.control_plane.region_redraw_gate.acquire(blocking=False):
            self._error(
                HTTPStatus.CONFLICT,
                "redraw_busy",
                "another region redraw is already running",
            )
            return
        try:
            runner = self.api.control_plane.region_redrawer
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
            # Previews are transient; fast compression, as saved PNGs use.
            pil_out.save(buf, format="PNG", compress_level=1)
            png_bytes = buf.getvalue()
            applied_json = tuple(item.as_json() for item in result.regions_applied)
            rounds = (*earlier_rounds, applied_json)
            cached = self.api.control_plane.region_previews.put(
                png_bytes,
                width=result.width,
                height=result.height,
                source_image_id=source_image_id,
                source_prompt=source_prompt,
                rounds=rounds,
            )
            saved_image = None
            if save_to_gallery:
                saved_image = self._save_redraw_to_gallery(
                    result.image,
                    source_image_id=source_image_id,
                    source_prompt=source_prompt,
                    rounds=rounds,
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
            self._server_error(
                "redraw_failed",
                "Region redraw failed while rendering the selected mask",
                "region redraw failed",
            )
            return
        finally:
            self.api.control_plane.region_redraw_gate.release()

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
            extension = image_output.resolve_output_format(
                payload.get("format"),
                error_type=InvalidRedrawRequest,
                label="format",
            )
            quality = int(payload.get("quality", 95))
            if isinstance(preview_id, str) and preview_id.strip():
                cached = self.api.control_plane.region_previews.get(preview_id.strip())
                if cached is None:
                    raise ImageNotFoundError(f"redraw preview not found or expired: {preview_id}")
                image = image_ops.pil_to_tensor(_open_rgb(cached.png_bytes))
                source_image_id = cached.source_image_id
                source_prompt = cached.source_prompt
                rounds = cached.rounds
            elif isinstance(payload.get("image_data_url"), str) and payload["image_data_url"].strip():
                img, _ = decode_image_data_url(payload["image_data_url"])
                image = image_ops.pil_to_tensor(img)
                raw_src = payload.get("source_image_id")
                source_image_id = (
                    str(raw_src).strip() if isinstance(raw_src, str) and raw_src.strip() else None
                )
                source_prompt = str(payload.get("source_prompt") or "")
                rounds = ()
            else:
                raise InvalidRedrawRequest("provide preview_id or image_data_url to save")
            saved_image = self._save_redraw_to_gallery(
                image,
                source_image_id=source_image_id,
                source_prompt=source_prompt,
                rounds=rounds,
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
            self._server_error(
                "redraw_save_failed",
                "Could not save the redrawn image to the gallery",
                "saving redrawn image failed",
            )
            return
        self._json(HTTPStatus.CREATED, {"image": saved_image})
