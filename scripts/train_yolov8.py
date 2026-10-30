#!/usr/bin/env python3
"""
Training script for fine-tuning YOLOv8 on pothole datasets.
Academic Final-Year Engineering Project:
"AI-Driven Vision-Based Pothole Detection for Improved Road Safety"
"""

from __future__ import annotations

import argparse
import logging
import os
import matplotlib

# Prevent GUI/GTK errors in headless or remote environments
matplotlib.use("Agg")
os.environ["QT_QPA_PLATFORM"] = "offscreen"

from pathlib import Path
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune YOLOv8 for Pothole Detection")
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="Base YOLOv8 model (e.g., yolov8n.pt, yolov8s.pt)")
    parser.add_argument("--data", type=str, default="Data/data.yaml", help="Path to dataset YAML configuration file")
    parser.add_argument("--epochs", type=int, default=50, help="Number of training epochs")
    parser.add_argument("--imgsz", type=int, default=640, help="Image size")
    parser.add_argument("--batch", type=int, default=16, help="Batch size")
    parser.add_argument("--device", type=str, default="auto", help="Device to use (auto, cpu, 0, 0,1)")
    parser.add_argument("--project", type=str, default="runs/train", help="Project save directory")
    parser.add_argument("--name", type=str, default="pothole_yolov8", help="Experiment name")

    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        logger.warning(f"Dataset configuration not found at {data_path}. Please ensure your dataset YAML exists.")

    logger.info(f"Loading base model: {args.model}")
    model = YOLO(args.model)

    logger.info(f"Starting training for {args.epochs} epochs using dataset: {args.data}")
    results = model.train(
        data=str(data_path),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device if args.device != "auto" else "",
        project=args.project,
        name=args.name,
        plots=False,  # Disable GUI plotting to prevent GLib/GTK schema errors
    )

    logger.info(f"Training completed successfully. Results saved to {args.project}/{args.name}")

    best_weights = Path(args.project) / args.name / "weights" / "best.pt"
    if best_weights.exists():
        logger.info(f"Best weights available at: {best_weights}")
        logger.info("Copy best weights to models/best.pt to use them in the Streamlit app.")


if __name__ == "__main__":
    main()
