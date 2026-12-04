#!/usr/bin/env python3
"""Plot the JSONL metrics produced by ``train.py`` for the README/demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_metrics(path: Path) -> list[dict]:
    entries = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                entries.append(json.loads(line))
    return entries


def plot(metrics: list[dict], output: Path) -> None:
    epochs = [entry["epoch"] + 1 for entry in metrics]
    figure, axes = plt.subplots(1, 3, figsize=(15, 4.2))

    axes[0].plot(epochs, [entry["train_loss"] for entry in metrics], label="train")
    axes[0].plot(epochs, [entry["val_loss"] for entry in metrics], label="val")
    axes[0].set_title("Detection loss")
    axes[0].set_xlabel("epoch")
    axes[0].set_ylabel("loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(
        epochs, [entry.get("val_map50", 0.0) for entry in metrics], color="tab:green"
    )
    axes[1].set_title("Validation mAP@0.5")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylabel("mAP")
    axes[1].set_ylim(bottom=0)
    axes[1].grid(alpha=0.25)

    axes[2].plot(
        epochs, [entry["learning_rate"] for entry in metrics], color="tab:orange"
    )
    axes[2].set_title("Learning rate")
    axes[2].set_xlabel("epoch")
    axes[2].set_ylabel("lr")
    axes[2].grid(alpha=0.25)

    figure.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output, dpi=160, bbox_inches="tight")
    print(f"Wrote {output}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--metrics",
        type=Path,
        default=Path("runs/robotic_arm_detector/metrics.jsonl"),
    )
    parser.add_argument(
        "--out", type=Path, default=Path("artifacts/training_curves.png")
    )
    args = parser.parse_args()
    plot(load_metrics(args.metrics), args.out)


if __name__ == "__main__":
    main()
