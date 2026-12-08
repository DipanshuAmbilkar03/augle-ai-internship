"""Single-image inference for the robotic-arm detector.

The training and evaluation scripts operate on COCO batches.  The web
application needs the same preprocessing for one arbitrary image, plus a
mapping from the letterboxed 256x256 prediction space back to the original
pixels.  Keeping that logic here means the API, the tests and any future
service share one implementation.

Coordinate convention:
    ``decode_predictions`` returns xyxy boxes normalised to the letterboxed
    square.  We convert to pixels, apply NMS in that square, then invert the
    letterbox transform.  IoU is unaffected by the uniform scale and offset,
    so running NMS before or after the inverse transform is equivalent.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch

from augle.geometry import letterbox, normalize_image
from dataset import DEFAULT_MEAN, DEFAULT_STD, decode_predictions
from train import RoboticArmDetector, nms_torch, resolve_device


@dataclass(frozen=True)
class Detection:
    """One predicted box in original-image pixel coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float
    score: float

    def to_dict(self, width: int, height: int) -> dict[str, Any]:
        area = max(0.0, self.x2 - self.x1) * max(0.0, self.y2 - self.y1)
        return {
            "box": [
                round(self.x1, 2),
                round(self.y1, 2),
                round(self.x2, 2),
                round(self.y2, 2),
            ],
            "score": round(float(self.score), 6),
            "label": "robotic arm",
            "area_pct": round(100.0 * area / max(1.0, width * height), 4),
        }


@dataclass
class Prediction:
    """Detector output for one image."""

    detections: list[Detection]
    width: int
    height: int
    image_size: int
    inference_ms: float
    candidates: int
    score_threshold: float
    nms_iou: float
    grid_size: int = 32
    raw_candidates: int = 1024

    def to_dict(self) -> dict[str, Any]:
        return {
            "image": {"width": self.width, "height": self.height},
            "detections": [
                detection.to_dict(self.width, self.height)
                for detection in self.detections
            ],
            "count": len(self.detections),
            "candidates": self.candidates,
            "raw_candidates": self.raw_candidates,
            "grid_size": self.grid_size,
            "inference_ms": round(self.inference_ms, 2),
            "image_size": self.image_size,
            "score_threshold": self.score_threshold,
            "nms_iou": self.nms_iou,
        }


def latest_checkpoint(root: Path = Path("runs")) -> Path:
    """Return the most recent ``best.pt`` under ``root``."""
    candidates = sorted(root.glob("*/best.pt"), key=lambda path: path.stat().st_mtime)
    if not candidates:
        raise FileNotFoundError(
            f"No best.pt found under {root}. Train the detector first."
        )
    return candidates[-1]


class DetectorService:
    """Load one checkpoint once and serve predictions for arbitrary images."""

    def __init__(
        self,
        checkpoint_path: str | Path | None = None,
        device: str = "auto",
    ) -> None:
        self.device = resolve_device(device)
        self.checkpoint_path = (
            Path(checkpoint_path)
            if checkpoint_path is not None
            else latest_checkpoint(Path("runs"))
        )
        checkpoint = torch.load(
            self.checkpoint_path, map_location=self.device, weights_only=False
        )
        self.config: dict[str, Any] = dict(checkpoint.get("config", {}))
        self.image_size = int(self.config.get("image_size", 256))
        self.model = RoboticArmDetector(num_classes=1)
        self.model.load_state_dict(checkpoint["model_state"])
        self.model.to(self.device)
        self.model.eval()
        self.parameter_count = int(
            sum(parameter.numel() for parameter in self.model.parameters())
        )
        self.trained_epoch = int(checkpoint.get("epoch", -1))

    def model_info(self) -> dict[str, Any]:
        return {
            "checkpoint": str(self.checkpoint_path),
            "device": str(self.device),
            "image_size": self.image_size,
            "parameters": self.parameter_count,
            "trained_epoch": self.trained_epoch,
            "score_threshold": float(self.config.get("score_threshold", 0.05)),
        }

    @torch.no_grad()
    def predict(
        self,
        image_bgr: np.ndarray,
        score_threshold: float = 0.05,
        nms_iou: float = 0.5,
        max_detections: int = 100,
    ) -> Prediction:
        """Run the detector on one BGR uint8 image.

        Args:
            image_bgr: OpenCV-style HWC uint8 image.
            score_threshold: Minimum objectness score.
            nms_iou: IoU threshold for greedy non-maximum suppression.
            max_detections: Hard cap on returned boxes.
        """
        if image_bgr is None or image_bgr.size == 0:
            raise ValueError("Empty image")
        if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
            raise ValueError("Expected an HWC BGR image with three channels")

        height, width = image_bgr.shape[:2]
        started = time.perf_counter()

        letterboxed, _, _, meta = letterbox(
            image_bgr,
            boxes=None,
            masks=None,
            size=(self.image_size, self.image_size),
        )
        normalized = normalize_image(letterboxed, DEFAULT_MEAN, DEFAULT_STD)
        tensor = (
            torch.from_numpy(normalized)
            .unsqueeze(0)
            .to(self.device, dtype=torch.float32)
        )

        objectness_logits, box_predictions = self.model(tensor)
        grid_size = self.image_size // 8
        boxes, scores = decode_predictions(
            objectness_logits, box_predictions, grid_size
        )
        boxes = boxes[0].cpu()
        scores = scores[0].cpu()

        keep = scores >= float(score_threshold)
        candidates = int(keep.sum().item())
        boxes = boxes[keep]
        scores = scores[keep]

        if len(boxes):
            selected = nms_torch(boxes, scores, float(nms_iou))
            selected = selected[: int(max_detections)]
            boxes = boxes[selected]
            scores = scores[selected]

        # Letterbox pixels -> original pixels.
        pixel_boxes = boxes.numpy() * float(self.image_size)
        original = np.empty_like(pixel_boxes)
        original[:, 0] = (pixel_boxes[:, 0] - meta.pad_x) / meta.scale
        original[:, 1] = (pixel_boxes[:, 1] - meta.pad_y) / meta.scale
        original[:, 2] = (pixel_boxes[:, 2] - meta.pad_x) / meta.scale
        original[:, 3] = (pixel_boxes[:, 3] - meta.pad_y) / meta.scale
        original[:, 0::2] = np.clip(original[:, 0::2], 0.0, float(width))
        original[:, 1::2] = np.clip(original[:, 1::2], 0.0, float(height))

        detections = [
            Detection(
                x1=float(box[0]),
                y1=float(box[1]),
                x2=float(box[2]),
                y2=float(box[3]),
                score=float(score),
            )
            for box, score in zip(original, scores.numpy(), strict=False)
        ]
        elapsed_ms = (time.perf_counter() - started) * 1000.0
        return Prediction(
            detections=detections,
            width=width,
            height=height,
            image_size=self.image_size,
            inference_ms=elapsed_ms,
            candidates=candidates,
            score_threshold=float(score_threshold),
            nms_iou=float(nms_iou),
            grid_size=grid_size,
            raw_candidates=grid_size * grid_size,
        )

    def predict_bytes(
        self,
        payload: bytes,
        score_threshold: float = 0.05,
        nms_iou: float = 0.5,
        max_detections: int = 100,
    ) -> Prediction:
        """Decode an image buffer and predict."""
        array = np.frombuffer(payload, dtype=np.uint8)
        image = cv2.imdecode(array, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Could not decode image; use JPEG, PNG or WebP")
        return self.predict(
            image,
            score_threshold=score_threshold,
            nms_iou=nms_iou,
            max_detections=max_detections,
        )
