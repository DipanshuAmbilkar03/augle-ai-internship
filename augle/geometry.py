"""OpenCV geometry primitives shared by the data pipeline and the trainer.

All boxes use the ``xyxy`` convention unless a function name explicitly says
otherwise.  COCO annotations use ``xywh``; conversion helpers are provided at
the bottom of the module.

The important invariant in this module is that images, bounding boxes and
optional masks are always transformed by the *same* affine matrix.  Keeping
that logic in one place makes the dataset code easier to audit and lets the
geometry be unit-tested independently of PyTorch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Sequence

import cv2
import numpy as np

EPS = 1e-9
Boxes = np.ndarray
Masks = np.ndarray


# ---------------------------------------------------------------------------
# Basic conversions
# ---------------------------------------------------------------------------
def as_boxes(boxes: Iterable[Sequence[float]] | None) -> np.ndarray:
    """Return a float32 ``(N, 4)`` array, accepting ``None``/empty input."""
    if boxes is None:
        return np.zeros((0, 4), dtype=np.float32)
    array = np.asarray(boxes, dtype=np.float32)
    if array.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    return array.reshape(-1, 4).copy()


def as_masks(masks: np.ndarray | None, height: int, width: int) -> np.ndarray:
    """Return a ``(N, H, W)`` uint8 mask array."""
    if masks is None:
        return np.zeros((0, height, width), dtype=np.uint8)
    array = np.asarray(masks, dtype=np.uint8)
    if array.size == 0:
        return np.zeros((0, height, width), dtype=np.uint8)
    if array.ndim == 2:
        array = array[None, ...]
    return array


def clip_boxes(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    """Clip boxes to image bounds and remove degenerate boxes."""
    boxes = as_boxes(boxes)
    if len(boxes) == 0:
        return boxes
    boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, width)
    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, height)
    widths = boxes[:, 2] - boxes[:, 0]
    heights = boxes[:, 3] - boxes[:, 1]
    keep = (widths > 1.0) & (heights > 1.0)
    return boxes[keep]


def box_area(boxes: np.ndarray) -> np.ndarray:
    """Area of ``xyxy`` boxes, shape ``(N,)``."""
    boxes = as_boxes(boxes)
    return np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(
        0.0, boxes[:, 3] - boxes[:, 1]
    )


def xyxy_to_cxcywh(boxes: np.ndarray) -> np.ndarray:
    """Convert ``xyxy`` boxes to normalised ``cxcywh`` boxes."""
    boxes = as_boxes(boxes)
    if len(boxes) == 0:
        return boxes
    out = np.empty_like(boxes)
    out[:, 0] = (boxes[:, 0] + boxes[:, 2]) / 2.0
    out[:, 1] = (boxes[:, 1] + boxes[:, 3]) / 2.0
    out[:, 2] = boxes[:, 2] - boxes[:, 0]
    out[:, 3] = boxes[:, 3] - boxes[:, 1]
    return out


def cxcywh_to_xyxy(boxes: np.ndarray) -> np.ndarray:
    """Convert ``cxcywh`` boxes to ``xyxy`` boxes."""
    boxes = as_boxes(boxes)
    if len(boxes) == 0:
        return boxes
    out = np.empty_like(boxes)
    half_w = boxes[:, 2] / 2.0
    half_h = boxes[:, 3] / 2.0
    out[:, 0] = boxes[:, 0] - half_w
    out[:, 1] = boxes[:, 1] - half_h
    out[:, 2] = boxes[:, 0] + half_w
    out[:, 3] = boxes[:, 1] + half_h
    return out


def coco_bbox_to_xyxy(bbox: Sequence[float]) -> np.ndarray:
    """Convert a single COCO ``[x, y, w, h]`` box to ``[x1, y1, x2, y2]``."""
    x, y, w, h = (float(value) for value in bbox)
    return np.array([x, y, x + w, y + h], dtype=np.float32)


def xyxy_to_coco_bbox(box: Sequence[float]) -> list[float]:
    """Convert a single ``[x1, y1, x2, y2]`` box to COCO ``[x, y, w, h]``."""
    x1, y1, x2, y2 = (float(value) for value in box)
    return [x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)]


def box_iou(box: Sequence[float], other: np.ndarray) -> np.ndarray:
    """IoU between one ``xyxy`` box and an ``(N, 4)`` array."""
    other = as_boxes(other)
    if len(other) == 0:
        return np.zeros((0,), dtype=np.float32)
    x1 = np.maximum(box[0], other[:, 0])
    y1 = np.maximum(box[1], other[:, 1])
    x2 = np.minimum(box[2], other[:, 2])
    y2 = np.minimum(box[3], other[:, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    union = (
        max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1]) + box_area(other) - inter
    )
    return np.divide(inter, np.maximum(union, EPS), dtype=np.float32)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy non-maximum suppression returning kept indices."""
    boxes = as_boxes(boxes)
    scores = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    order = scores.argsort()[::-1]
    keep: list[int] = []
    while order.size:
        index = int(order[0])
        keep.append(index)
        if order.size == 1:
            break
        ious = box_iou(boxes[index], boxes[order[1:]])
        order = order[1:][ious <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


# ---------------------------------------------------------------------------
# Masks and polygons
# ---------------------------------------------------------------------------
def polygons_to_mask(
    segmentation: Sequence[Sequence[float]] | Sequence[float],
    height: int,
    width: int,
) -> np.ndarray:
    """Rasterise COCO polygon segmentation into a binary mask.

    COCO stores either a flat list for a single polygon or a list of lists for
    a multi-part object.  Both forms are accepted.
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    if not segmentation:
        return mask

    polygons: list[Sequence[float]]
    first = segmentation[0]
    if isinstance(first, (int, float)):
        polygons = [segmentation]  # type: ignore[list-item]
    else:
        polygons = list(segmentation)  # type: ignore[arg-type]

    for polygon in polygons:
        points = np.asarray(polygon, dtype=np.float32).reshape(-1, 2)
        if len(points) < 3:
            continue
        cv2.fillPoly(mask, [np.round(points).astype(np.int32)], 1)
    return mask


def mask_to_bbox(mask: np.ndarray) -> np.ndarray:
    """Return the tight ``xyxy`` bounding box of a binary mask."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return np.zeros((4,), dtype=np.float32)
    return np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], dtype=np.float32)


def masks_to_boxes(masks: np.ndarray) -> np.ndarray:
    """Convert ``(N, H, W)`` masks to ``(N, 4)`` xyxy boxes."""
    masks = (
        as_masks(masks, masks.shape[-2], masks.shape[-1]) if masks is not None else None
    )
    if masks is None or len(masks) == 0:
        return np.zeros((0, 4), dtype=np.float32)
    return np.stack([mask_to_bbox(mask) for mask in masks], axis=0)


# ---------------------------------------------------------------------------
# Letterbox resize
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ResizeMeta:
    """Mapping between original and letterboxed coordinates."""

    scale: float
    pad_x: int
    pad_y: int
    original_width: int
    original_height: int

    def boxes_to_original(self, boxes: np.ndarray) -> np.ndarray:
        """Map letterboxed ``xyxy`` boxes back to the original image."""
        boxes = as_boxes(boxes).copy()
        if len(boxes) == 0:
            return boxes
        boxes[:, 0::2] = (boxes[:, 0::2] - self.pad_x) / self.scale
        boxes[:, 1::2] = (boxes[:, 1::2] - self.pad_y) / self.scale
        return clip_boxes(boxes, self.original_width, self.original_height)


def letterbox(
    image: np.ndarray,
    boxes: np.ndarray | None,
    masks: np.ndarray | None,
    size: tuple[int, int] = (256, 256),
    pad_value: int = 114,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, ResizeMeta]:
    """Resize with preserved aspect ratio and symmetric padding.

    Parameters
    ----------
    image:
        HWC BGR image.
    boxes:
        Optional ``(N, 4)`` xyxy boxes in original pixel coordinates.
    masks:
        Optional ``(N, H, W)`` binary masks in original coordinates.
    size:
        Target ``(width, height)``.

    Returns
    -------
    image, boxes, masks, meta
    """
    if image is None or image.size == 0:
        raise ValueError("letterbox received an empty image")
    target_width, target_height = int(size[0]), int(size[1])
    height, width = image.shape[:2]
    boxes = as_boxes(boxes)
    masks = as_masks(masks, height, width)

    scale = min(target_width / width, target_height / height)
    resized_width = max(1, int(round(width * scale)))
    resized_height = max(1, int(round(height * scale)))
    pad_x = (target_width - resized_width) // 2
    pad_y = (target_height - resized_height) // 2

    resized = cv2.resize(
        image, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR
    )
    canvas = np.full(
        (target_height, target_width, image.shape[2]), pad_value, dtype=image.dtype
    )
    canvas[pad_y : pad_y + resized_height, pad_x : pad_x + resized_width] = resized

    if len(boxes):
        boxes = boxes.copy()
        boxes[:, 0::2] = boxes[:, 0::2] * scale + pad_x
        boxes[:, 1::2] = boxes[:, 1::2] * scale + pad_y
        boxes = clip_boxes(boxes, target_width, target_height)

    if len(masks):
        resized_masks = np.zeros(
            (len(masks), target_height, target_width), dtype=np.uint8
        )
        for index, mask in enumerate(masks):
            small = cv2.resize(
                mask, (resized_width, resized_height), interpolation=cv2.INTER_NEAREST
            )
            resized_masks[
                index, pad_y : pad_y + resized_height, pad_x : pad_x + resized_width
            ] = small
        masks = resized_masks

    meta = ResizeMeta(
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        original_width=width,
        original_height=height,
    )
    return canvas, boxes, masks, meta


# ---------------------------------------------------------------------------
# Affine augmentation
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class AffineParams:
    """Parameters of a 2-D affine transformation around the image centre."""

    angle: float = 0.0
    scale: float = 1.0
    translate_x: float = 0.0
    translate_y: float = 0.0
    shear: float = 0.0

    def matrix(self, width: int, height: int) -> np.ndarray:
        """Build the 2x3 OpenCV matrix used for both image and boxes."""
        centre = ((width - 1) / 2.0, (height - 1) / 2.0)
        rotation = cv2.getRotationMatrix2D(centre, self.angle, self.scale)

        shear_x = math.tan(math.radians(self.shear))
        shear_matrix = np.array(
            [[1.0, shear_x, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        rotation_3x3 = np.vstack([rotation, [0.0, 0.0, 1.0]]).astype(np.float32)
        translation = np.array(
            [
                [1.0, 0.0, self.translate_x],
                [0.0, 1.0, self.translate_y],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float32,
        )
        composed = translation @ shear_matrix @ rotation_3x3
        return composed[:2].astype(np.float32)


@dataclass
class AffineMeta:
    """Metadata describing how many objects survived an affine transform."""

    valid_indices: np.ndarray = field(
        default_factory=lambda: np.zeros((0,), dtype=np.int64)
    )
    dropped: int = 0


def apply_affine(
    image: np.ndarray,
    boxes: np.ndarray | None,
    masks: np.ndarray | None,
    params: AffineParams,
    border_value: int = 114,
    min_box_size: float = 2.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, AffineMeta]:
    """Apply one affine transform to image, boxes and masks.

    Boxes are transformed through their four corners and re-axis-aligned.  This
    is exact for the box geometry but, as with any rotation, the resulting
    axis-aligned box is the tight hull of the rotated rectangle.  Masks are
    warped with nearest-neighbour interpolation and then re-derived if needed.
    """
    if image is None or image.size == 0:
        raise ValueError("apply_affine received an empty image")
    height, width = image.shape[:2]
    boxes = as_boxes(boxes)
    masks = as_masks(masks, height, width)
    matrix = params.matrix(width, height)

    transformed_image = cv2.warpAffine(
        image,
        matrix,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(border_value, border_value, border_value),
    )

    transformed_boxes = np.zeros((0, 4), dtype=np.float32)
    valid = np.zeros((0,), dtype=np.int64)
    if len(boxes):
        corners = np.stack(
            [
                boxes[:, [0, 1]],
                boxes[:, [2, 1]],
                boxes[:, [2, 3]],
                boxes[:, [0, 3]],
            ],
            axis=1,
        )  # (N, 4, 2)
        ones = np.ones((*corners.shape[:2], 1), dtype=np.float32)
        homogeneous = np.concatenate([corners, ones], axis=2)
        transformed = homogeneous @ matrix.T  # (N, 4, 2)
        new_boxes = np.stack(
            [
                transformed[:, :, 0].min(axis=1),
                transformed[:, :, 1].min(axis=1),
                transformed[:, :, 0].max(axis=1),
                transformed[:, :, 1].max(axis=1),
            ],
            axis=1,
        ).astype(np.float32)
        new_boxes = clip_boxes(new_boxes, width, height)
        widths = new_boxes[:, 2] - new_boxes[:, 0]
        heights = new_boxes[:, 3] - new_boxes[:, 1]
        # ``clip_boxes`` already drops degenerate boxes; this second check
        # enforces a minimum size after clipping.
        keep = (widths >= min_box_size) & (heights >= min_box_size)
        transformed_boxes = new_boxes[keep]
        valid = np.nonzero(keep)[0].astype(np.int64)

    transformed_masks = np.zeros((0, height, width), dtype=np.uint8)
    if len(masks):
        warped = np.stack(
            [
                cv2.warpAffine(
                    mask,
                    matrix,
                    (width, height),
                    flags=cv2.INTER_NEAREST,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0,
                )
                for mask in masks
            ],
            axis=0,
        )
        if len(valid):
            transformed_masks = warped[valid]
        else:
            transformed_masks = warped[:0]

    meta = AffineMeta(valid_indices=valid, dropped=int(len(boxes) - len(valid)))
    return transformed_image, transformed_boxes, transformed_masks, meta


def random_affine(
    image: np.ndarray,
    boxes: np.ndarray | None,
    masks: np.ndarray | None,
    rng: np.random.Generator,
    max_rotation: float = 10.0,
    scale_range: tuple[float, float] = (0.9, 1.1),
    max_translation: float = 0.05,
    max_shear: float = 5.0,
    border_value: int = 114,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, AffineMeta]:
    """Sample a mild geometric augmentation suitable for detection."""
    height, width = image.shape[:2]
    params = AffineParams(
        angle=float(rng.uniform(-max_rotation, max_rotation)),
        scale=float(rng.uniform(*scale_range)),
        translate_x=float(rng.uniform(-max_translation, max_translation) * width),
        translate_y=float(rng.uniform(-max_translation, max_translation) * height),
        shear=float(rng.uniform(-max_shear, max_shear)),
    )
    return apply_affine(
        image,
        boxes,
        masks,
        params,
        border_value=border_value,
    )


def horizontal_flip(
    image: np.ndarray,
    boxes: np.ndarray | None,
    masks: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mirror an image and keep boxes/masks aligned."""
    height, width = image.shape[:2]
    boxes = as_boxes(boxes)
    masks = as_masks(masks, height, width)
    flipped = cv2.flip(image, 1)
    if len(boxes):
        boxes = boxes.copy()
        x1 = width - boxes[:, 2]
        x2 = width - boxes[:, 0]
        boxes[:, 0] = x1
        boxes[:, 2] = x2
    if len(masks):
        masks = masks[:, :, ::-1].copy()
    return flipped, boxes, masks


def color_jitter(
    image: np.ndarray,
    rng: np.random.Generator,
    brightness: float = 0.15,
    contrast: float = 0.15,
    saturation: float = 0.15,
) -> np.ndarray:
    """Photometric augmentation that leaves geometry untouched."""
    output = image.astype(np.float32)
    alpha = 1.0 + float(rng.uniform(-contrast, contrast))
    beta = float(rng.uniform(-brightness, brightness)) * 255.0
    output = np.clip(output * alpha + beta, 0, 255)

    if saturation > 0:
        hsv = cv2.cvtColor(output.astype(np.uint8), cv2.COLOR_BGR2HSV)
        factor = 1.0 + float(rng.uniform(-saturation, saturation))
        hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.float32) * factor, 0, 255)
        output = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)
    return output.astype(np.uint8)


def normalize_image(
    image_bgr: np.ndarray,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> np.ndarray:
    """Convert BGR uint8 HWC to normalised RGB float32 CHW."""
    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    rgb = (rgb - np.asarray(mean, dtype=np.float32)) / np.asarray(std, dtype=np.float32)
    return np.ascontiguousarray(np.transpose(rgb, (2, 0, 1)))


def draw_boxes(
    image_bgr: np.ndarray,
    boxes: np.ndarray,
    labels: Sequence[str] | None = None,
    scores: Sequence[float] | None = None,
    colour: tuple[int, int, int] = (0, 200, 0),
    thickness: int = 2,
) -> np.ndarray:
    """Draw boxes for previews; returns a copy."""
    canvas = image_bgr.copy()
    for index, box in enumerate(as_boxes(boxes)):
        x1, y1, x2, y2 = (int(round(value)) for value in box)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), colour, thickness)
        text_parts: list[str] = []
        if labels is not None and index < len(labels):
            text_parts.append(str(labels[index]))
        if scores is not None and index < len(scores):
            text_parts.append(f"{float(scores[index]):.2f}")
        if text_parts:
            text = " ".join(text_parts)
            cv2.putText(
                canvas,
                text,
                (x1, max(12, y1 - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                colour,
                1,
                cv2.LINE_AA,
            )
    return canvas
