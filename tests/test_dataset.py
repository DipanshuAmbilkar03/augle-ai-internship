"""Tests for the COCO PyTorch dataset, collation and target encoding."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from dataset import COCODataset, collate_fn, decode_predictions, encode_targets


def _write_fixture(root: Path) -> tuple[Path, Path]:
    images_dir = root / "images"
    images_dir.mkdir(parents=True)
    rng = np.random.default_rng(0)
    for index in range(1, 4):
        image = rng.integers(0, 255, (120, 160, 3), dtype=np.uint8)
        cv2.imwrite(str(images_dir / f"{index}.jpg"), image)

    annotations = {
        "info": {"description": "fixture"},
        "licenses": [],
        "categories": [{"id": 1, "name": "robotic arm"}],
        "images": [
            {
                "id": index,
                "file_name": f"{index}.jpg",
                "width": 160,
                "height": 120,
            }
            for index in range(1, 4)
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [20.0, 20.0, 60.0, 50.0],
                "area": 3000.0,
                "iscrowd": 0,
                "segmentation": [[20, 20, 80, 20, 80, 70, 20, 70]],
            },
            {
                "id": 2,
                "image_id": 2,
                "category_id": 1,
                "bbox": [90.0, 50.0, 40.0, 30.0],
                "area": 1200.0,
                "iscrowd": 0,
                "segmentation": [],
            },
        ],
    }
    annotations_path = root / "annotations.json"
    annotations_path.write_text(json.dumps(annotations), encoding="utf-8")
    return annotations_path, images_dir


def test_dataset_item_shapes(tmp_path: Path) -> None:
    annotations_path, images_dir = _write_fixture(tmp_path)
    dataset = COCODataset(
        annotations_path,
        images_dir,
        input_size=(64, 64),
        train=False,
        load_masks=True,
    )
    assert len(dataset) == 3
    item = dataset[0]
    assert item["image"].shape == (3, 64, 64)
    assert item["image"].dtype == torch.float32
    assert item["boxes"].shape == (1, 4)
    assert item["masks"].shape == (1, 64, 64)
    assert item["image_id"] == 1
    assert torch.all(item["boxes"][:, 2] <= 64)
    assert torch.all(item["boxes"][:, 3] <= 64)


def test_collate_flattens_annotations(tmp_path: Path) -> None:
    annotations_path, images_dir = _write_fixture(tmp_path)
    dataset = COCODataset(
        annotations_path, images_dir, input_size=(64, 64), train=False
    )
    batch = collate_fn([dataset[0], dataset[1]])
    assert batch["images"].shape == (2, 3, 64, 64)
    assert batch["boxes"].shape == (2, 4)
    assert batch["batch_idx"].tolist() == [0, 1]
    assert batch["image_ids"].tolist() == [1, 2]


def test_encode_targets_assigns_center_cell() -> None:
    boxes = torch.tensor([[6.4, 6.4, 32.0, 32.0]], dtype=torch.float32)
    batch_idx = torch.tensor([0], dtype=torch.long)
    objectness, box_targets, positive = encode_targets(
        boxes, batch_idx, batch_size=1, grid_size=8, image_size=64
    )
    assert objectness.shape == (1, 8, 8)
    assert box_targets.shape == (1, 8, 8, 4)
    assert int(positive.sum()) == 1
    # centre is 19.2/64 = 0.3 -> cell 2; offset inside that cell is 0.4
    assert bool(positive[0, 2, 2])
    assert torch.allclose(
        box_targets[0, 2, 2, :2],
        torch.tensor([0.4, 0.4]),
        atol=1e-5,
    )


def test_encode_targets_handles_empty_boxes() -> None:
    objectness, box_targets, positive = encode_targets(
        torch.zeros((0, 4)), torch.zeros((0,), dtype=torch.long), 1, 8, 64
    )
    assert objectness.sum() == 0
    assert box_targets.sum() == 0
    assert positive.sum() == 0


def test_decode_predictions_shapes() -> None:
    objectness = torch.zeros((2, 8, 8))
    boxes = torch.zeros((2, 8, 8, 4))
    decoded_boxes, scores = decode_predictions(objectness, boxes, 8)
    assert decoded_boxes.shape == (2, 64, 4)
    assert scores.shape == (2, 64)
    assert torch.all(decoded_boxes >= 0)
    assert torch.all(decoded_boxes <= 1)


def test_encode_decode_round_trip() -> None:
    """A positive cell must be able to reproduce its assigned box exactly."""
    boxes = torch.tensor([[6.4, 12.8, 35.2, 48.0]], dtype=torch.float32)
    _, targets, positive = encode_targets(
        boxes, torch.tensor([0]), batch_size=1, grid_size=8, image_size=64
    )
    cell_y, cell_x = positive[0].nonzero()[0].tolist()
    target_cxcywh = targets[0, cell_y, cell_x]

    objectness_logits = torch.full((1, 8, 8), -10.0)
    objectness_logits[0, cell_y, cell_x] = 10.0
    box_predictions = torch.full((1, 8, 8, 4), -10.0)
    box_predictions[0, cell_y, cell_x] = torch.logit(
        target_cxcywh.clamp(1e-6, 1.0 - 1e-6)
    )

    decoded, scores = decode_predictions(objectness_logits, box_predictions, 8)
    index = cell_y * 8 + cell_x
    expected = torch.tensor([[0.1, 0.2, 0.55, 0.75]])
    assert torch.allclose(decoded[0, index], expected, atol=1e-4)
    assert scores[0, index] > 0.99


def test_training_augmentation_is_finite(tmp_path: Path) -> None:
    annotations_path, images_dir = _write_fixture(tmp_path)
    dataset = COCODataset(
        annotations_path,
        images_dir,
        input_size=(64, 64),
        train=True,
        seed=11,
    )
    for _ in range(5):
        item = dataset[0]
        assert torch.isfinite(item["image"]).all()
        assert item["boxes"].shape[1] == 4
