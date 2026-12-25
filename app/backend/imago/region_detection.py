"""Face, hand, and object detection plus interactive SAM 2.1 segmentation.

Managed as shared auxiliary components under :data:`COMPONENTS`, mirroring
:mod:`imago.depth_estimation`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
import math
import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import torch

from . import loaders
from .image_ops import data_url_bytes, png_data_url, to_uint8
from .image_description import MAX_IMAGE_PIXELS, open_image
from .components import COMPONENTS, Component
from .lru import LruCache

logger = logging.getLogger(__name__)

DEFAULT_DETECTOR_NAME = "face-hand-person-detector-small__d1b138eb"
DEFAULT_SEGMENTER_NAME = "sam2.1-hiera-base-plus__b7320756"

DETECTOR_OWNER = "aux:region_detector"
SEGMENTER_OWNER = "aux:region_segmenter"

DETECTOR_MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "preprocessor_config.json",
)
SEGMENTER_MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "preprocessor_config.json",
    "processor_config.json",
)

DETECTOR_LABELS = ("face", "hand", "person")
DEFAULT_DETECT_LABELS = ("face", "hand")
MAX_DETECT_REGIONS = 24
MAX_SEGMENT_POINTS = 64

#: Image embeddings of the last few images segmented, by image and model.
_EMBEDDING_CACHE: LruCache[tuple[str, str, str], tuple[Any, list[list[int]]]] = LruCache(3)


class InvalidRegionRequest(ValueError):
    """Raised when region detection or segmentation inputs are invalid."""


@dataclass(frozen=True)
class DetectedRegion:
    region_id: str
    label: str
    score: float
    bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1) inclusive-exclusive pixel coords
    area_ratio: float
    mask_png: str  # data:image/png;base64,...

    def as_json(self) -> dict[str, Any]:
        return {
            "id": self.region_id,
            "label": self.label,
            "score": round(float(self.score), 4),
            "bbox": list(self.bbox),
            "area_ratio": round(float(self.area_ratio), 6),
            "mask_png": self.mask_png,
        }


@dataclass(frozen=True)
class SegmentedRegion:
    score: float
    bbox: tuple[int, int, int, int]
    area_ratio: float
    mask_png: str

    def as_json(self) -> dict[str, Any]:
        return {
            "score": round(float(self.score), 4),
            "bbox": list(self.bbox),
            "area_ratio": round(float(self.area_ratio), 6),
            "mask_png": self.mask_png,
        }


def detector_model_path(model_root: str, name: str = DEFAULT_DETECTOR_NAME) -> Path:
    """Resolve the local Hugging Face directory for the region detector."""
    return Path(loaders.resolve_model("detection", name, model_root))


def segmenter_model_path(model_root: str, name: str = DEFAULT_SEGMENTER_NAME) -> Path:
    """Resolve the local Hugging Face directory for the SAM 2.1 segmenter."""
    return Path(loaders.resolve_model("segmentation", name, model_root))


def _validate_snapshot_dir(path: Path, files: Sequence[str], label: str) -> Path:
    if not path.is_dir():
        raise FileNotFoundError(f"{label} model directory not found: {path}")
    for filename in files:
        candidate = path / filename
        if not candidate.is_file():
            raise FileNotFoundError(f"{label} model file not found: {candidate}")
        if not os.access(candidate, os.R_OK):
            raise PermissionError(f"{label} model file is not readable: {candidate}")
    return path


def validate_detector_model(
    model_root: str,
    name: str = DEFAULT_DETECTOR_NAME,
) -> Path:
    return _validate_snapshot_dir(
        detector_model_path(model_root, name),
        DETECTOR_MODEL_FILES,
        "Region detector",
    )


def validate_segmenter_model(
    model_root: str,
    name: str = DEFAULT_SEGMENTER_NAME,
) -> Path:
    return _validate_snapshot_dir(
        segmenter_model_path(model_root, name),
        SEGMENTER_MODEL_FILES,
        "SAM 2.1 segmenter",
    )


def region_models_status(
    model_root: str,
    *,
    detector_name: str = DEFAULT_DETECTOR_NAME,
    segmenter_name: str = DEFAULT_SEGMENTER_NAME,
) -> dict[str, Any]:
    """Report installed availability of region detection and segmentation models."""
    detector_ok = False
    segmenter_ok = False
    try:
        validate_detector_model(model_root, detector_name)
        detector_ok = True
    except (FileNotFoundError, PermissionError, OSError):
        pass
    try:
        validate_segmenter_model(model_root, segmenter_name)
        segmenter_ok = True
    except (FileNotFoundError, PermissionError, OSError):
        pass
    return {
        "detector_available": detector_ok,
        "segmenter_available": segmenter_ok,
        "detector_name": detector_name,
        "segmenter_name": segmenter_name,
        "supported_labels": list(DETECTOR_LABELS),
    }


def _detector_component(model_path: Path, device: str):
    def load():
        from transformers import AutoImageProcessor, DFineForObjectDetection

        processor = AutoImageProcessor.from_pretrained(
            model_path,
            local_files_only=True,
        )
        model = DFineForObjectDetection.from_pretrained(
            model_path,
            local_files_only=True,
        ).to(device)
        model.eval().requires_grad_(False)
        return processor, model

    return COMPONENTS.get(
        Component(DETECTOR_OWNER, "model", (model_path,), (), device),
        load,
    )


def _segmenter_component(model_path: Path, device: str):
    def load():
        from transformers import Sam2Model, Sam2Processor

        processor = Sam2Processor.from_pretrained(
            model_path,
            local_files_only=True,
        )
        is_cuda = torch.device(device).type == "cuda"
        dtype = torch.bfloat16 if is_cuda else torch.float32
        model = Sam2Model.from_pretrained(
            model_path,
            local_files_only=True,
            dtype=dtype,
        ).to(device)
        model.eval().requires_grad_(False)
        return processor, model

    return COMPONENTS.get(
        Component(SEGMENTER_OWNER, "model", (model_path,), (), device),
        load,
    )


def _sam2_image_embeddings(
    image: Image.Image,
    model_path: Path,
    device: str,
    image_key: str,
) -> tuple[Any, Any, Any, list[list[int]]]:
    """SAM 2.1's embeddings of ``image``, cached under ``image_key``, which
    must name these exact pixels (a catalog revision, a preview, a digest)."""
    processor, model = _segmenter_component(model_path, device)
    cache_id = (image_key, str(model_path), str(device))
    cached = _EMBEDDING_CACHE.get(cache_id)
    if cached is not None:
        embeds, original_sizes = cached
        return processor, model, embeds, original_sizes

    inputs = processor(images=image, return_tensors="pt").to(device)
    model_dtype = next(model.parameters()).dtype
    pixel_values = inputs["pixel_values"].to(dtype=model_dtype)
    embeds = model.get_image_embeddings(pixel_values)
    original_sizes = inputs["original_sizes"].cpu().tolist()

    _EMBEDDING_CACHE.put(cache_id, (embeds, original_sizes))
    return processor, model, embeds, original_sizes


def mask_array_to_data_url(mask_arr: np.ndarray) -> str:
    """Encode an HxW mask (bool, float [0,1], or uint8) as a PNG data URL."""
    arr = np.asarray(mask_arr)
    if arr.dtype == np.bool_:
        mask_u8 = arr.astype(np.uint8) * 255
    elif np.issubdtype(arr.dtype, np.floating):
        mask_u8 = to_uint8(arr)
    else:
        mask_u8 = arr.astype(np.uint8)
    return png_data_url(Image.fromarray(mask_u8, mode="L"), optimize=True)


#: How many times the pixels of the image it covers a mask may hold. The
#: editor paints at display size or smaller, and a mask is resized to the
#: image, so a much larger one is refused before it is decoded.
MAX_MASK_PIXEL_RATIO = 4


def decode_mask_data_url(mask_png: str, expected_size: tuple[int, int] | None = None) -> np.ndarray:
    """Decode a base64 PNG (raw or data URL) into an HxW float32 array in ``[0, 1]``."""
    payload = data_url_bytes(mask_png, "mask_png", InvalidRegionRequest)
    try:
        with open_image(payload) as opened:
            width, height = opened.size
            limit = MAX_IMAGE_PIXELS
            if expected_size is not None:
                limit = min(limit, MAX_MASK_PIXEL_RATIO * max(1, expected_size[0] * expected_size[1]))
            if width < 1 or height < 1 or width * height > limit:
                raise InvalidRegionRequest(
                    f"mask_png is {width}x{height}, too large for the image it masks"
                )
            if "A" in opened.getbands() or "transparency" in opened.info:
                # Support transparent overlay masks as well as white-on-black
                # masks, in any mode that carries transparency.
                rgba = np.asarray(opened.convert("RGBA"), dtype=np.float32) / 255.0
                rgb_max = rgba[..., :3].max(axis=-1)
                alpha = rgba[..., 3]
                gray = rgb_max * alpha
                mask_img = Image.fromarray(to_uint8(gray), mode="L")
            else:
                mask_img = opened.convert("L")
            if expected_size is not None and mask_img.size != expected_size:
                mask_img = mask_img.resize(expected_size, Image.Resampling.BILINEAR)
            arr = np.asarray(mask_img, dtype=np.float32) / 255.0
    except InvalidRegionRequest:
        raise
    except Exception as exc:
        raise InvalidRegionRequest("mask_png could not be decoded as an image") from exc
    return np.clip(arr, 0.0, 1.0)


def ellipse_mask_for_bbox(
    width: int,
    height: int,
    bbox: tuple[int, int, int, int],
) -> np.ndarray:
    """Build a smooth filled ellipse mask inside ``bbox`` as an HxW uint8 array."""
    canvas = Image.new("L", (width, height), 0)
    draw = ImageDraw.Draw(canvas)
    x0, y0, x1, y1 = bbox
    draw.ellipse([x0, y0, max(x0 + 1, x1), max(y0 + 1, y1)], fill=255)
    return np.asarray(canvas, dtype=np.uint8)


def mask_bbox(mask: np.ndarray, threshold: float = 0) -> tuple[int, int, int, int] | None:
    """Tight ``(x0, y0, x1, y1)`` bounding box of the pixels above
    ``threshold`` in an HxW mask, or None when there are none."""
    ys, xs = np.nonzero(mask > threshold)
    if ys.size == 0:
        return None
    return (int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1)


def clamp_bbox(
    box: Sequence[float],
    width: int,
    height: int,
) -> tuple[int, int, int, int]:
    """``box`` rounded and clamped to a non-empty box inside the image.
    Raises InvalidRegionRequest for a non-numeric or non-finite coordinate."""
    try:
        values = [float(value) for value in box]
    except (TypeError, ValueError) as exc:
        raise InvalidRegionRequest("box coordinates must be numbers") from exc
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        raise InvalidRegionRequest("box must contain 4 finite numbers [x0, y0, x1, y1]")
    box = values
    x0 = max(0, min(width - 1, int(round(float(box[0])))))
    y0 = max(0, min(height - 1, int(round(float(box[1])))))
    x1 = max(x0 + 1, min(width, int(round(float(box[2])))))
    y1 = max(y0 + 1, min(height, int(round(float(box[3])))))
    return (x0, y0, x1, y1)


def _segment_boxes(
    rgb: Image.Image,
    boxes: Sequence[tuple[int, int, int, int]],
    model_root: str,
    device: str,
    image_key: str,
    segmenter_name: str,
) -> list[np.ndarray] | None:
    """SAM 2.1's mask for each box (its ellipse where SAM finds nothing), or
    None when the SAM weights are not installed."""
    width, height = rgb.size
    try:
        seg_path = validate_segmenter_model(model_root, segmenter_name)
        seg_proc, seg_model, embeds, original_sizes = _sam2_image_embeddings(
            rgb,
            seg_path,
            device,
            image_key=image_key,
        )
    except (FileNotFoundError, PermissionError):
        logger.info("SAM 2.1 weights absent; using elliptical box masks for detection")
        return None
    prompt_inputs = seg_proc(
        original_sizes=original_sizes,
        input_boxes=[[[float(v) for v in bbox] for bbox in boxes]],
        return_tensors="pt",
    ).to(device)
    seg_out = seg_model(
        image_embeddings=embeds,
        input_boxes=prompt_inputs["input_boxes"],
        multimask_output=False,
    )
    post_masks = seg_proc.post_process_masks(
        seg_out.pred_masks.detach().cpu(),
        original_sizes,
    )[0]  # shape: (num_boxes, 1, H, W)
    masks = []
    for index, bbox in enumerate(boxes):
        binary = (post_masks[index, 0].numpy() > 0).astype(np.uint8) * 255
        masks.append(binary if binary.sum() else ellipse_mask_for_bbox(width, height, bbox))
    return masks


@torch.inference_mode()
def detect_regions(
    image: Image.Image,
    model_root: str,
    device: str,
    *,
    labels: Sequence[str] = DEFAULT_DETECT_LABELS,
    threshold: float = 0.45,
    max_regions: int = 16,
    refine_masks: bool = True,
    image_key: str,
    detector_name: str = DEFAULT_DETECTOR_NAME,
    segmenter_name: str = DEFAULT_SEGMENTER_NAME,
) -> list[DetectedRegion]:
    """Detect faces, hands, and/or people and optionally refine each box with SAM 2.1."""
    if not labels:
        labels = DEFAULT_DETECT_LABELS
    requested = tuple(dict.fromkeys(str(item).strip().lower() for item in labels if str(item).strip()))
    unsupported = [item for item in requested if item not in DETECTOR_LABELS]
    if unsupported:
        raise InvalidRegionRequest(
            f"unsupported region labels: {', '.join(unsupported)} "
            f"(choose from {', '.join(DETECTOR_LABELS)})"
        )
    if not (0.05 <= float(threshold) <= 0.99):
        raise InvalidRegionRequest("threshold must be between 0.05 and 0.99")
    limit = max(1, min(int(max_regions), MAX_DETECT_REGIONS))

    rgb = image.convert("RGB")
    width, height = rgb.size
    det_path = validate_detector_model(model_root, detector_name)
    processor, model = _detector_component(det_path, device)

    inputs = processor(images=rgb, return_tensors="pt").to(device)
    outputs = model(**inputs)
    target_sizes = torch.tensor([(height, width)], device=device)
    results = processor.post_process_object_detection(
        outputs,
        target_sizes=target_sizes,
        threshold=float(threshold),
    )[0]

    id2label = {int(k): str(v).lower() for k, v in model.config.id2label.items()}
    candidates: list[tuple[str, float, tuple[int, int, int, int]]] = []
    for score_val, label_id, box_vals in zip(
        results["scores"].detach().cpu().tolist(),
        results["labels"].detach().cpu().tolist(),
        results["boxes"].detach().cpu().tolist(),
    ):
        label_name = id2label.get(int(label_id), str(label_id)).lower()
        if label_name not in requested:
            continue
        bbox = clamp_bbox(box_vals, width, height)
        if (bbox[2] - bbox[0]) < 8 or (bbox[3] - bbox[1]) < 8:
            continue
        candidates.append((label_name, float(score_val), bbox))

    # Prioritize faces before hands before people, then largest area first.
    label_order = {name: idx for idx, name in enumerate(DETECTOR_LABELS)}
    candidates.sort(
        key=lambda item: (
            label_order.get(item[0], 99),
            -((item[2][2] - item[2][0]) * (item[2][3] - item[2][1])),
            -item[1],
        )
    )
    candidates = candidates[:limit]
    if not candidates:
        return []

    boxes = [bbox for _, _, bbox in candidates]
    refined_masks = (
        _segment_boxes(rgb, boxes, model_root, device, image_key, segmenter_name)
        if refine_masks
        else None
    )
    if refined_masks is None:
        refined_masks = [ellipse_mask_for_bbox(width, height, bbox) for bbox in boxes]

    total_pixels = float(max(1, width * height))
    counts: dict[str, int] = {}
    regions: list[DetectedRegion] = []
    for (label_name, score_val, bbox), mask_u8 in zip(candidates, refined_masks):
        counts[label_name] = counts.get(label_name, 0) + 1
        tight = mask_bbox(mask_u8) or bbox
        area_ratio = float((mask_u8 > 0).sum()) / total_pixels
        regions.append(
            DetectedRegion(
                region_id=f"{label_name}-{counts[label_name]}",
                label=label_name,
                score=score_val,
                bbox=tight,
                area_ratio=area_ratio,
                mask_png=mask_array_to_data_url(mask_u8),
            )
        )
    return regions


@torch.inference_mode()
def segment_region(
    image: Image.Image,
    model_root: str,
    device: str,
    *,
    points: Sequence[tuple[float, float]] = (),
    point_labels: Sequence[int] = (),
    box: Sequence[float] | None = None,
    image_key: str,
    segmenter_name: str = DEFAULT_SEGMENTER_NAME,
) -> SegmentedRegion:
    """Segment one interactive region with SAM 2.1 from points and/or a box prompt."""
    if not points and box is None:
        raise InvalidRegionRequest("segment requires at least one point or a box")
    if len(points) != len(point_labels):
        raise InvalidRegionRequest("points and point_labels must have equal length")
    if len(points) > MAX_SEGMENT_POINTS:
        raise InvalidRegionRequest(f"at most {MAX_SEGMENT_POINTS} prompt points are allowed")

    rgb = image.convert("RGB")
    width, height = rgb.size
    seg_path = validate_segmenter_model(model_root, segmenter_name)
    seg_proc, seg_model, embeds, original_sizes = _sam2_image_embeddings(
        rgb,
        seg_path,
        device,
        image_key=image_key,
    )

    proc_kwargs: dict[str, Any] = {
        "original_sizes": original_sizes,
        "return_tensors": "pt",
    }
    if points:
        clamped_pts = [
            [
                max(0.0, min(float(width - 1), float(px))),
                max(0.0, min(float(height - 1), float(py))),
            ]
            for px, py in points
        ]
        clamped_labels = [1 if int(lbl) > 0 else 0 for lbl in point_labels]
        proc_kwargs["input_points"] = [[clamped_pts]]
        proc_kwargs["input_labels"] = [[clamped_labels]]
    if box is not None:
        if len(box) != 4:
            raise InvalidRegionRequest("box must contain 4 numbers [x0, y0, x1, y1]")
        clamped = clamp_bbox(box, width, height)
        proc_kwargs["input_boxes"] = [[[float(v) for v in clamped]]]

    prompt_inputs = seg_proc(**proc_kwargs).to(device)
    model_kwargs: dict[str, Any] = {
        "image_embeddings": embeds,
        "multimask_output": len(points) == 1 and box is None,
    }
    if "input_points" in prompt_inputs:
        model_kwargs["input_points"] = prompt_inputs["input_points"]
    if "input_labels" in prompt_inputs:
        model_kwargs["input_labels"] = prompt_inputs["input_labels"]
    if "input_boxes" in prompt_inputs:
        model_kwargs["input_boxes"] = prompt_inputs["input_boxes"]

    seg_out = seg_model(**model_kwargs)
    iou_scores = seg_out.iou_scores[0, 0].detach().float().cpu().tolist()
    best_idx = int(np.argmax(iou_scores))
    best_score = float(iou_scores[best_idx])

    post_masks = seg_proc.post_process_masks(
        seg_out.pred_masks.detach().cpu(),
        original_sizes,
    )[0]  # shape: (1, num_masks, H, W)
    mask_u8 = (post_masks[0, best_idx].numpy() > 0).astype(np.uint8) * 255
    tight = mask_bbox(mask_u8)
    if tight is None:
        if box is not None:
            tight = clamp_bbox(box, width, height)
        else:
            cx, cy = int(round(points[0][0])), int(round(points[0][1]))
            tight = clamp_bbox((cx - 16, cy - 16, cx + 16, cy + 16), width, height)
        mask_u8 = ellipse_mask_for_bbox(width, height, tight)

    area_ratio = float((mask_u8 > 0).sum()) / float(max(1, width * height))
    return SegmentedRegion(
        score=best_score,
        bbox=tight,
        area_ratio=area_ratio,
        mask_png=mask_array_to_data_url(mask_u8),
    )
