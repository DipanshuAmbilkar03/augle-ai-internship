"""Geometry regression tests for letterbox, affine and mask handling."""

from __future__ import annotations

import numpy as np

from augle.geometry import (
    AffineParams,
    apply_affine,
    box_iou,
    coco_bbox_to_xyxy,
    horizontal_flip,
    letterbox,
    mask_to_bbox,
    polygons_to_mask,
    xyxy_to_coco_bbox,
)


def _mask_from_box(box: np.ndarray, height: int, width: int) -> np.ndarray:
    mask = np.zeros((height, width), dtype=np.uint8)
    x1, y1, x2, y2 = (int(round(value)) for value in box)
    mask[y1:y2, x1:x2] = 1
    return mask


def test_coco_bbox_roundtrip() -> None:
    bbox = [10.0, 20.0, 30.0, 40.0]
    xyxy = coco_bbox_to_xyxy(bbox)
    assert np.allclose(xyxy, [10, 20, 40, 60])
    assert np.allclose(xyxy_to_coco_bbox(xyxy), bbox)


def test_letterbox_keeps_box_and_mask_aligned() -> None:
    image = np.zeros((480, 640, 3), dtype=np.uint8)
    box = np.array([[100.0, 80.0, 400.0, 360.0]], dtype=np.float32)
    mask = _mask_from_box(box[0], 480, 640)[None, ...]

    resized, boxes, masks, meta = letterbox(image, box, mask, (256, 256))
    assert resized.shape == (256, 256, 3)
    assert len(boxes) == 1
    assert len(masks) == 1

    mask_box = mask_to_bbox(masks[0])
    iou = box_iou(boxes[0], mask_box[None, :])[0]
    assert iou > 0.95

    restored = meta.boxes_to_original(boxes)
    assert np.allclose(restored[0], box[0], atol=2.0)


def test_affine_keeps_box_and_mask_aligned() -> None:
    image = np.zeros((256, 256, 3), dtype=np.uint8)
    box = np.array([[80.0, 80.0, 176.0, 176.0]], dtype=np.float32)
    mask = _mask_from_box(box[0], 256, 256)[None, ...]
    params = AffineParams(
        angle=12.0,
        scale=0.92,
        translate_x=8.0,
        translate_y=-5.0,
        shear=3.0,
    )

    transformed, boxes, masks, meta = apply_affine(image, box, mask, params)
    assert transformed.shape == (256, 256, 3)
    assert len(boxes) == 1
    assert len(masks) == 1
    assert meta.dropped == 0

    mask_box = mask_to_bbox(masks[0])
    iou = box_iou(boxes[0], mask_box[None, :])[0]
    assert iou > 0.85


def test_affine_drops_out_of_frame_objects_consistently() -> None:
    image = np.zeros((128, 128, 3), dtype=np.uint8)
    boxes = np.array(
        [[10.0, 10.0, 40.0, 40.0], [100.0, 100.0, 125.0, 125.0]],
        dtype=np.float32,
    )
    masks = np.stack([_mask_from_box(box, 128, 128) for box in boxes], axis=0)
    params = AffineParams(translate_x=120.0, translate_y=120.0)
    _, transformed_boxes, transformed_masks, meta = apply_affine(
        image, boxes, masks, params
    )
    assert len(transformed_boxes) == len(transformed_masks)
    assert len(transformed_boxes) == len(meta.valid_indices)


def test_horizontal_flip_keeps_alignment() -> None:
    image = np.zeros((100, 200, 3), dtype=np.uint8)
    box = np.array([[20.0, 10.0, 80.0, 60.0]], dtype=np.float32)
    mask = _mask_from_box(box[0], 100, 200)[None, ...]
    flipped, flipped_boxes, flipped_masks = horizontal_flip(image, box, mask)
    assert flipped.shape == image.shape
    assert np.allclose(flipped_boxes[0], [120, 10, 180, 60])
    assert np.allclose(mask_to_bbox(flipped_masks[0]), flipped_boxes[0])


def test_polygon_rasterisation() -> None:
    polygon = [10, 10, 50, 10, 50, 50, 10, 50]
    mask = polygons_to_mask([polygon], 64, 64)
    assert mask.sum() == 41 * 41
    assert np.allclose(mask_to_bbox(mask), [10, 10, 51, 51])
