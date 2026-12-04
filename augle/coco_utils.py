"""COCO dataset construction, validation and statistics.

The assignment requires COCO JSON to be the single source of truth for the
whole pipeline.  This module deliberately avoids ``pycocotools`` so that the
data contract is explicit and the validation can report actionable errors
instead of raising opaque assertions.
"""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from PIL import Image

COCO_REQUIRED_TOP_LEVEL = ("images", "annotations", "categories")


def load_json(path: str | Path) -> dict[str, Any]:
    """Load a JSON document from disk."""
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def save_json(data: dict[str, Any] | list[Any], path: str | Path) -> None:
    """Write JSON with stable formatting and UTF-8 support."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, ensure_ascii=False)
        handle.write("\n")


def annotations_by_image(
    annotations: dict[str, Any],
) -> dict[int, list[dict[str, Any]]]:
    """Group annotations by image id."""
    grouped: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for annotation in annotations.get("annotations", []):
        grouped[int(annotation["image_id"])].append(annotation)
    return dict(grouped)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def validate_coco(
    annotations: dict[str, Any],
    images_dir: str | Path | None = None,
    min_images: int = 1,
    check_images: bool = True,
) -> dict[str, Any]:
    """Validate COCO schema, referential integrity and geometry.

    Returns a machine-readable report instead of raising on the first error so
    that a failed run can still be inspected.
    """
    errors: list[str] = []
    warnings: list[str] = []

    for key in COCO_REQUIRED_TOP_LEVEL:
        if key not in annotations:
            errors.append(f"Missing top-level key: {key}")
    if errors:
        return {
            "valid": False,
            "errors": errors,
            "warnings": warnings,
            "stats": {},
        }

    images = annotations["images"]
    annotation_list = annotations["annotations"]
    categories = annotations["categories"]

    if not isinstance(images, list) or not isinstance(annotation_list, list):
        errors.append("'images' and 'annotations' must be lists")
        return {"valid": False, "errors": errors, "warnings": warnings, "stats": {}}

    if not isinstance(categories, list) or not categories:
        errors.append("'categories' must be a non-empty list")
        return {"valid": False, "errors": errors, "warnings": warnings, "stats": {}}

    if len(images) < min_images:
        errors.append(f"Expected at least {min_images} images, found {len(images)}")

    image_by_id: dict[int, dict[str, Any]] = {}
    file_names: Counter[str] = Counter()
    for image in images:
        if not isinstance(image, dict):
            errors.append("Image entry is not an object")
            continue
        image_id = image.get("id")
        if not isinstance(image_id, int):
            errors.append(f"Image id is not an integer: {image_id!r}")
            continue
        if image_id in image_by_id:
            errors.append(f"Duplicate image id: {image_id}")
        image_by_id[image_id] = image

        file_name = image.get("file_name")
        if not isinstance(file_name, str) or not file_name:
            errors.append(f"Image {image_id} has no valid file_name")
        else:
            file_names[file_name] += 1

        for dimension in ("width", "height"):
            value = image.get(dimension)
            if not isinstance(value, int) or value <= 0:
                errors.append(f"Image {image_id} has invalid {dimension}: {value!r}")

        if check_images and images_dir is not None and isinstance(file_name, str):
            path = Path(images_dir) / file_name
            if not path.exists():
                errors.append(f"Image {image_id} file not found: {path}")
            else:
                try:
                    with Image.open(path) as handle:
                        actual = handle.size
                    expected = (image.get("width"), image.get("height"))
                    if actual != expected:
                        errors.append(
                            f"Image {image_id} dimensions {actual} do not match "
                            f"COCO metadata {expected}"
                        )
                except Exception as exc:  # pragma: no cover - corrupt file path
                    errors.append(f"Image {image_id} could not be opened: {exc}")

    for file_name, count in file_names.items():
        if count > 1:
            warnings.append(
                f"file_name appears {count} times (duplicate downloads?): {file_name}"
            )

    category_ids = set()
    category_names: dict[int, str] = {}
    for category in categories:
        if not isinstance(category, dict):
            errors.append("Category entry is not an object")
            continue
        category_id = category.get("id")
        if not isinstance(category_id, int):
            errors.append(f"Category id is not an integer: {category_id!r}")
            continue
        if category_id in category_ids:
            errors.append(f"Duplicate category id: {category_id}")
        category_ids.add(category_id)
        category_names[category_id] = str(category.get("name", category_id))

    annotation_ids: set[int] = set()
    per_image_count: Counter[int] = Counter()
    per_category_count: Counter[int] = Counter()
    box_areas: list[float] = []
    aspect_ratios: list[float] = []

    for annotation in annotation_list:
        if not isinstance(annotation, dict):
            errors.append("Annotation entry is not an object")
            continue
        annotation_id = annotation.get("id")
        if not isinstance(annotation_id, int):
            errors.append(f"Annotation id is not an integer: {annotation_id!r}")
        elif annotation_id in annotation_ids:
            errors.append(f"Duplicate annotation id: {annotation_id}")
        else:
            annotation_ids.add(annotation_id)

        image_id = annotation.get("image_id")
        if image_id not in image_by_id:
            errors.append(
                f"Annotation {annotation_id} references unknown image {image_id!r}"
            )
            continue
        image = image_by_id[image_id]
        per_image_count[int(image_id)] += 1

        category_id = annotation.get("category_id")
        if category_id not in category_ids:
            errors.append(
                f"Annotation {annotation_id} references unknown category "
                f"{category_id!r}"
            )
        else:
            per_category_count[int(category_id)] += 1

        bbox = annotation.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            errors.append(f"Annotation {annotation_id} has invalid bbox: {bbox!r}")
            continue
        if not all(_is_number(value) and math.isfinite(float(value)) for value in bbox):
            errors.append(f"Annotation {annotation_id} bbox has non-finite values")
            continue

        x, y, width, height = (float(value) for value in bbox)
        if width <= 0 or height <= 0:
            errors.append(
                f"Annotation {annotation_id} has non-positive box size: {bbox!r}"
            )
            continue
        image_width = float(image.get("width", 0))
        image_height = float(image.get("height", 0))
        tolerance_x = max(1.0, image_width * 1e-3)
        tolerance_y = max(1.0, image_height * 1e-3)
        if x < -tolerance_x or y < -tolerance_y:
            errors.append(f"Annotation {annotation_id} has negative origin: {bbox!r}")
        if x + width > image_width + tolerance_x:
            errors.append(
                f"Annotation {annotation_id} exceeds image width: {bbox!r} "
                f"vs {image_width}"
            )
        if y + height > image_height + tolerance_y:
            errors.append(
                f"Annotation {annotation_id} exceeds image height: {bbox!r} "
                f"vs {image_height}"
            )

        area = annotation.get("area")
        if not _is_number(area) or float(area) <= 0:
            errors.append(f"Annotation {annotation_id} has invalid area: {area!r}")
        else:
            expected = width * height
            if abs(float(area) - expected) > max(1.0, expected * 0.01):
                warnings.append(
                    f"Annotation {annotation_id} area {area:.2f} differs from "
                    f"bbox area {expected:.2f}"
                )
        if not isinstance(annotation.get("iscrowd", 0), int):
            errors.append(f"Annotation {annotation_id} iscrowd must be an integer")

        box_areas.append(width * height)
        aspect_ratios.append(max(width / height, height / width))

    for image_id in image_by_id:
        if per_image_count[image_id] == 0:
            warnings.append(f"Image {image_id} has no annotations")

    stats = {
        "num_images": len(images),
        "num_annotations": len(annotation_list),
        "num_categories": len(categories),
        "annotations_per_image_mean": (
            float(np.mean(list(per_image_count.values()))) if per_image_count else 0.0
        ),
        "annotations_per_image_max": (
            int(max(per_image_count.values())) if per_image_count else 0
        ),
        "images_without_annotations": sum(
            1 for image_id in image_by_id if per_image_count[image_id] == 0
        ),
        "class_counts": {
            category_names.get(category_id, str(category_id)): count
            for category_id, count in sorted(per_category_count.items())
        },
        "box_area_quantiles": (
            {
                "min": float(np.min(box_areas)),
                "p05": float(np.percentile(box_areas, 5)),
                "p50": float(np.percentile(box_areas, 50)),
                "p95": float(np.percentile(box_areas, 95)),
                "max": float(np.max(box_areas)),
            }
            if box_areas
            else {}
        ),
        "aspect_ratio_max": float(max(aspect_ratios)) if aspect_ratios else 0.0,
    }

    return {
        "valid": not errors,
        "errors": errors,
        "warnings": warnings,
        "stats": stats,
    }


def split_annotations(
    annotations: dict[str, Any],
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[int]]:
    """Create a reproducible image-level train/val/test split.

    Splitting by image (not annotation) prevents leakage from multiple boxes
    of the same source image into different splits.
    """
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be between 0 and 1")
    if not 0 <= val_ratio < 1:
        raise ValueError("val_ratio must be between 0 and 1")
    if train_ratio + val_ratio >= 1:
        raise ValueError("train_ratio + val_ratio must be less than 1")

    image_ids = sorted(int(image["id"]) for image in annotations["images"])
    rng = random.Random(seed)
    rng.shuffle(image_ids)

    count = len(image_ids)
    if count <= 1:
        return {"train": sorted(image_ids), "val": [], "test": []}

    # Keep at least one image in validation and test whenever the dataset is
    # large enough; a three-image smoke run should still exercise all loaders.
    val_count = max(1, int(round(count * val_ratio))) if count >= 3 else 1
    test_count = (
        max(1, int(round(count * (1.0 - train_ratio - val_ratio)))) if count >= 3 else 0
    )
    while count - val_count - test_count < 1:
        if test_count > 1:
            test_count -= 1
        elif val_count > 1:
            val_count -= 1
        else:
            break
    train_count = max(1, count - val_count - test_count)

    train_ids = sorted(image_ids[:train_count])
    val_ids = sorted(image_ids[train_count : train_count + val_count])
    test_ids = sorted(image_ids[train_count + val_count :])
    return {"train": train_ids, "val": val_ids, "test": test_ids}


def dataset_stats(annotations: dict[str, Any]) -> dict[str, Any]:
    """Compute statistical-health metrics used by the RAG auditor."""
    images = annotations.get("images", [])
    annotation_list = annotations.get("annotations", [])
    categories = {
        int(category["id"]): str(category.get("name", category["id"]))
        for category in annotations.get("categories", [])
    }
    grouped = annotations_by_image(annotations)

    areas: list[float] = []
    relative_areas: list[float] = []
    aspects: list[float] = []
    widths: list[float] = []
    heights: list[float] = []
    image_by_id = {int(image["id"]): image for image in images}

    for annotation in annotation_list:
        x, y, width, height = (float(value) for value in annotation["bbox"])
        area = width * height
        areas.append(area)
        image = image_by_id.get(int(annotation["image_id"]))
        if image:
            relative_areas.append(area / max(1.0, image["width"] * image["height"]))
        aspects.append(max(width / max(height, 1e-6), height / max(width, 1e-6)))
        widths.append(width)
        heights.append(height)

    per_category = Counter(int(a["category_id"]) for a in annotation_list)
    counts = [len(grouped.get(int(image["id"]), [])) for image in images]
    class_counts = {
        categories.get(category_id, str(category_id)): count
        for category_id, count in sorted(per_category.items())
    }
    max_class = max(per_category.values()) if per_category else 0
    min_class = min(per_category.values()) if per_category else 0

    def _quantiles(values: list[float]) -> dict[str, float]:
        if not values:
            return {}
        array = np.asarray(values, dtype=np.float64)
        return {
            "min": float(array.min()),
            "p05": float(np.percentile(array, 5)),
            "p25": float(np.percentile(array, 25)),
            "p50": float(np.percentile(array, 50)),
            "p75": float(np.percentile(array, 75)),
            "p95": float(np.percentile(array, 95)),
            "max": float(array.max()),
            "mean": float(array.mean()),
            "std": float(array.std()),
        }

    return {
        "num_images": len(images),
        "num_annotations": len(annotation_list),
        "num_categories": len(categories),
        "images_without_annotations": int(sum(1 for count in counts if count == 0)),
        "annotations_per_image": _quantiles([float(count) for count in counts]),
        "class_counts": class_counts,
        "class_imbalance_ratio": (
            float(max_class / min_class) if min_class > 0 else None
        ),
        "box_area_pixels": _quantiles(areas),
        "box_area_relative": _quantiles(relative_areas),
        "aspect_ratio": _quantiles(aspects),
        "box_width": _quantiles(widths),
        "box_height": _quantiles(heights),
        "tiny_boxes_relative_lt_0_005": int(
            sum(1 for value in relative_areas if value < 0.005)
        ),
        "extreme_aspect_ratio_gt_10": int(sum(1 for value in aspects if value > 10)),
    }


def summarize_annotations(
    annotations: dict[str, Any],
) -> Iterable[str]:
    """Yield human-readable summary lines for logs and the auditor index."""
    stats = dataset_stats(annotations)
    yield f"Images: {stats['num_images']}"
    yield f"Annotations: {stats['num_annotations']}"
    yield f"Categories: {stats['class_counts']}"
    yield (
        "Box area (relative to image): "
        f"p05={stats['box_area_relative'].get('p05', 0):.5f}, "
        f"p50={stats['box_area_relative'].get('p50', 0):.5f}, "
        f"p95={stats['box_area_relative'].get('p95', 0):.5f}"
    )
