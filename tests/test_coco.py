"""Tests for COCO schema validation and deterministic splitting."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from augle.coco_utils import (
    dataset_stats,
    split_annotations,
    validate_coco,
)


def _synthetic_coco() -> dict:
    return {
        "info": {"description": "test"},
        "licenses": [{"name": "CC0"}],
        "categories": [{"id": 1, "name": "robotic arm", "supercategory": "robot"}],
        "images": [
            {
                "id": 1,
                "file_name": "one.jpg",
                "width": 640,
                "height": 480,
                "license": "CC0",
            },
            {
                "id": 2,
                "file_name": "two.jpg",
                "width": 800,
                "height": 600,
                "license": "CC0",
            },
        ],
        "annotations": [
            {
                "id": 1,
                "image_id": 1,
                "category_id": 1,
                "bbox": [100.0, 80.0, 200.0, 150.0],
                "area": 30000.0,
                "iscrowd": 0,
                "segmentation": [],
            },
            {
                "id": 2,
                "image_id": 1,
                "category_id": 1,
                "bbox": [400.0, 300.0, 80.0, 60.0],
                "area": 4800.0,
                "iscrowd": 0,
                "segmentation": [],
            },
            {
                "id": 3,
                "image_id": 2,
                "category_id": 1,
                "bbox": [50.0, 50.0, 400.0, 300.0],
                "area": 120000.0,
                "iscrowd": 0,
                "segmentation": [],
            },
        ],
    }


def test_valid_coco_passes() -> None:
    report = validate_coco(_synthetic_coco(), images_dir=None, min_images=2)
    assert report["valid"] is True
    assert report["errors"] == []
    assert report["stats"]["num_images"] == 2
    assert report["stats"]["num_annotations"] == 3


def test_out_of_bounds_box_fails() -> None:
    coco = _synthetic_coco()
    coco["annotations"][0]["bbox"] = [600.0, 80.0, 200.0, 150.0]
    report = validate_coco(coco, images_dir=None, min_images=2)
    assert report["valid"] is False
    assert any("exceeds image width" in error for error in report["errors"])


def test_unknown_references_fail() -> None:
    coco = _synthetic_coco()
    coco["annotations"][0]["image_id"] = 999
    coco["annotations"][1]["category_id"] = 999
    report = validate_coco(coco, images_dir=None, min_images=2)
    assert report["valid"] is False
    assert any("unknown image" in error for error in report["errors"])
    assert any("unknown category" in error for error in report["errors"])


def test_split_is_deterministic_and_disjoint() -> None:
    coco = _synthetic_coco()
    coco["images"] = [
        {"id": index, "file_name": f"{index}.jpg", "width": 100, "height": 100}
        for index in range(1, 101)
    ]
    first = split_annotations(coco, seed=7)
    second = split_annotations(deepcopy(coco), seed=7)
    assert first == second
    assert set(first["train"]).isdisjoint(first["val"])
    assert set(first["train"]).isdisjoint(first["test"])
    assert set(first["val"]).isdisjoint(first["test"])
    assert sum(len(value) for value in first.values()) == 100


def test_dataset_stats_are_consistent() -> None:
    stats = dataset_stats(_synthetic_coco())
    assert stats["num_images"] == 2
    assert stats["num_annotations"] == 3
    assert stats["class_counts"] == {"robotic arm": 3}
    assert stats["annotations_per_image"]["max"] == 2.0
    assert np.isclose(stats["box_area_relative"]["max"], 120000 / (800 * 600))
