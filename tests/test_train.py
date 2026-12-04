"""Tests for the custom detector, loss and single-class mAP."""

from __future__ import annotations

import torch

from dataset import encode_targets
from train import DetectionLoss, RoboticArmDetector, average_precision


def test_detector_forward_shapes() -> None:
    model = RoboticArmDetector().eval()
    with torch.no_grad():
        objectness, boxes = model(torch.randn(2, 3, 256, 256))
    assert objectness.shape == (2, 32, 32)
    assert boxes.shape == (2, 32, 32, 4)
    assert torch.isfinite(objectness).all()
    assert torch.isfinite(boxes).all()


def test_detection_loss_is_finite() -> None:
    objectness_target, box_target, positive = encode_targets(
        torch.tensor([[6.4, 12.8, 35.2, 48.0]]),
        torch.tensor([0]),
        batch_size=1,
        grid_size=8,
        image_size=64,
    )
    loss = DetectionLoss()(
        torch.zeros((1, 8, 8)),
        torch.zeros((1, 8, 8, 4)),
        objectness_target,
        box_target,
        positive,
    )
    assert torch.isfinite(loss["total"])
    assert loss["num_positives"].item() == 1
    assert loss["box"] > 0


def test_detection_loss_handles_no_positives() -> None:
    zeros = torch.zeros((1, 8, 8))
    loss = DetectionLoss()(
        zeros,
        torch.zeros((1, 8, 8, 4)),
        zeros,
        torch.zeros((1, 8, 8, 4)),
        zeros.bool(),
    )
    assert torch.isfinite(loss["total"])
    assert loss["box"] == 0


def test_average_precision_perfect_prediction() -> None:
    targets = {1: torch.tensor([[0.1, 0.1, 0.5, 0.5]])}
    predictions = [(1, targets[1].clone(), torch.tensor([0.9]))]
    metrics = average_precision(predictions, targets)
    assert metrics["ap50"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0


def test_average_precision_wrong_box_is_zero() -> None:
    targets = {1: torch.tensor([[0.1, 0.1, 0.3, 0.3]])}
    predictions = [(1, torch.tensor([[0.6, 0.6, 0.9, 0.9]]), torch.tensor([0.9]))]
    metrics = average_precision(predictions, targets)
    assert metrics["ap50"] == 0.0
