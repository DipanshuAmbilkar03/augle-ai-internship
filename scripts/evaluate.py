#!/usr/bin/env python3
"""Evaluate a trained checkpoint on the held-out test split.

The script reloads ``best.pt``, rebuilds the deterministic test split, reports
AP@0.5 plus precision/recall at the training threshold and at a stricter
operating point, and renders a grid of ground-truth vs predicted boxes.

Run:
    python scripts/evaluate.py
    python scripts/evaluate.py --checkpoint runs/<run>/best.pt
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from augle.coco_utils import load_json, save_json  # noqa: E402
from augle.geometry import draw_boxes  # noqa: E402
from dataset import COCODataset, collate_fn, decode_predictions  # noqa: E402
from train import (  # noqa: E402
    DetectionLoss,
    RoboticArmDetector,
    evaluate,
    nms_torch,
    resolve_device,
    set_seed,
)


def latest_checkpoint(root: Path) -> Path:
    """Return the most recently modified ``best.pt`` under ``root``."""
    candidates = sorted(root.glob("*/best.pt"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(f"No best.pt found under {root}")
    return candidates[-1]


def denormalise(
    image: torch.Tensor,
    mean: Sequence[float],
    std: Sequence[float],
) -> np.ndarray:
    """Convert a normalised CHW tensor into a BGR uint8 image."""
    array = image.detach().cpu().numpy().transpose(1, 2, 0)
    array = array * np.asarray(std) + np.asarray(mean)
    array = np.clip(array * 255.0, 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(array, cv2.COLOR_RGB2BGR)


@torch.no_grad()
def prediction_grid(
    model: RoboticArmDetector,
    loader: DataLoader,
    dataset: COCODataset,
    device: torch.device,
    image_size: int,
    score_threshold: float,
    nms_threshold: float,
    max_detections: int,
    max_images: int,
    top_k: int = 5,
    columns: int = 4,
) -> tuple[np.ndarray, int]:
    """Render ground-truth (green) and top-k predicted (red) boxes."""
    model.eval()
    tiles: list[np.ndarray] = []
    for batch in loader:
        images = batch["images"].to(device)
        objectness_logits, box_predictions = model(images)
        boxes, scores = decode_predictions(
            objectness_logits, box_predictions, image_size // 8
        )
        boxes = boxes.cpu()
        scores = scores.cpu()
        for item_index, image_id in enumerate(batch["image_ids"].tolist()):
            image_scores = scores[item_index]
            keep = image_scores >= score_threshold
            image_boxes = boxes[item_index][keep]
            image_scores = image_scores[keep]
            if len(image_boxes):
                keep_indices = nms_torch(image_boxes, image_scores, nms_threshold)
                keep_indices = keep_indices[: min(top_k, max_detections)]
                image_boxes = image_boxes[keep_indices]
                image_scores = image_scores[keep_indices]

            canvas = denormalise(images[item_index], dataset.mean, dataset.std)
            ground_truth = batch["boxes"][batch["batch_idx"] == item_index].float()
            canvas = draw_boxes(
                canvas,
                ground_truth.numpy(),
                colour=(0, 200, 0),
                thickness=1,
            )
            predicted_pixels = image_boxes.numpy() * float(image_size)
            canvas = draw_boxes(
                canvas,
                predicted_pixels,
                scores=image_scores.tolist(),
                colour=(0, 0, 220),
                thickness=2,
            )
            cv2.putText(
                canvas,
                f"#{int(image_id)}  GT {len(ground_truth)}  top-{len(image_boxes)}",
                (6, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            tiles.append(canvas)
            if len(tiles) >= max_images:
                break
        if len(tiles) >= max_images:
            break

    if not tiles:
        raise RuntimeError("No test images were rendered")

    rows: list[np.ndarray] = []
    blank = np.zeros_like(tiles[0])
    for start in range(0, len(tiles), columns):
        row = tiles[start : start + columns]
        row.extend([blank] * (columns - len(row)))
        rows.append(np.hstack(row))
    return np.vstack(rows), len(tiles)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate the trained detector on the COCO test split",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--annotations", type=Path, default=Path("data/coco/annotations.json")
    )
    parser.add_argument("--images", type=Path, default=Path("data/raw/images"))
    parser.add_argument("--splits", type=Path, default=None)
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=None,
        help="Override the checkpoint's score threshold",
    )
    parser.add_argument("--nms-threshold", type=float, default=0.5)
    parser.add_argument("--max-detections", type=int, default=100)
    parser.add_argument("--max-images", type=int, default=12)
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Predictions drawn per image in the qualitative grid",
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/test_evaluation.json")
    )
    parser.add_argument(
        "--preview", type=Path, default=Path("artifacts/test_predictions.jpg")
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    set_seed(args.seed)
    device = resolve_device(args.device)

    checkpoint_path = args.checkpoint or latest_checkpoint(Path("runs"))
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    config = checkpoint.get("config", {})
    image_size = int(config.get("image_size", 256))
    box_weight = float(config.get("box_weight", 5.0))
    threshold = (
        float(args.score_threshold)
        if args.score_threshold is not None
        else float(config.get("score_threshold", 0.05))
    )

    splits_path = args.splits or (args.annotations.parent / "splits.json")
    if not splits_path.exists():
        raise FileNotFoundError(
            f"Split file not found: {splits_path}. Run train.py first."
        )
    splits = load_json(splits_path)
    test_ids = splits[args.split]

    dataset = COCODataset(
        annotations_file=args.annotations,
        images_dir=args.images,
        split_ids=test_ids,
        input_size=(image_size, image_size),
        train=False,
        seed=args.seed + 2,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    model = RoboticArmDetector().to(device)
    model.load_state_dict(checkpoint["model_state"])
    criterion = DetectionLoss(box_weight=box_weight).to(device)

    metrics = evaluate(
        model,
        loader,
        criterion,
        device,
        image_size,
        score_threshold=threshold,
        nms_threshold=args.nms_threshold,
        max_detections=args.max_detections,
    )
    operating = evaluate(
        model,
        loader,
        criterion,
        device,
        image_size,
        score_threshold=0.25,
        nms_threshold=args.nms_threshold,
        max_detections=args.max_detections,
    )

    grid, rendered = prediction_grid(
        model,
        loader,
        dataset,
        device,
        image_size,
        score_threshold=threshold,
        nms_threshold=args.nms_threshold,
        max_detections=args.max_detections,
        max_images=args.max_images,
        top_k=args.top_k,
    )
    args.preview.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.preview), grid)

    report = {
        "checkpoint": str(checkpoint_path),
        "split": args.split,
        "split_images": len(test_ids),
        "image_size": image_size,
        "score_threshold": threshold,
        "nms_threshold": args.nms_threshold,
        "metrics": metrics,
        "operating_point_0.25": operating,
        "rendered_images": rendered,
        "preview": str(args.preview),
    }
    save_json(report, args.out)

    print(
        f"Test split: {len(test_ids)} images | "
        f"AP@0.5 {metrics['ap50']:.4f} | "
        f"precision@0.05 {metrics['precision']:.4f} | "
        f"recall@0.05 {metrics['recall']:.4f}"
    )
    print(
        f"Operating point 0.25: precision {operating['precision']:.4f} | "
        f"recall {operating['recall']:.4f} | "
        f"detections {operating['num_detections']}"
    )
    print(f"Wrote {args.out} and {args.preview} ({rendered} images)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
