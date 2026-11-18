"""
Model benchmarking script for comparing YOLOv8 and Deformable DETR.
Academic Final-Year Engineering Project:
"AI-Driven Vision-Based Pothole Detection for Improved Road Safety"
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from pathlib import Path
import cv2
import numpy as np
import torch

from src.detection.detector_factory import create_detector

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def benchmark_model(backend: str, weights_path: str, test_img_path: str, iterations: int = 50) -> dict:
    logger.info(f"Benchmarking backend: {backend} with weights: {weights_path}")

    t_load_start = time.perf_counter()
    detector = create_detector(backend=backend, weights_path=weights_path, device="auto")
    detector.load()
    load_time_ms = (time.perf_counter() - t_load_start) * 1000

    # Load test image
    if Path(test_img_path).exists():
        img = cv2.imread(test_img_path)
    else:
        # Create dummy image if test image doesn't exist
        img = np.zeros((640, 640, 3), dtype=np.uint8)

    # Warm-up iterations
    for _ in range(5):
        _ = detector.detect(img, confidence_threshold=0.25, iou_threshold=0.45, image_size=640)

    latencies = []
    for _ in range(iterations):
        t0 = time.perf_counter()
        _ = detector.detect(img, confidence_threshold=0.25, iou_threshold=0.45, image_size=640)
        latencies.append((time.perf_counter() - t0) * 1000)

    avg_latency = float(np.mean(latencies))
    median_latency = float(np.median(latencies))
    p95_latency = float(np.percentile(latencies, 95))
    fps = float(1000.0 / avg_latency) if avg_latency > 0 else 0.0

    # Get model parameters and file size
    w_path = Path(weights_path)
    file_size_mb = w_path.stat().st_size / (1024 * 1024) if w_path.exists() else 0.0

    metrics = {
        "model": backend,
        "load_time_ms": round(load_time_ms, 2),
        "average_latency_ms": round(avg_latency, 2),
        "median_latency_ms": round(median_latency, 2),
        "p95_latency_ms": round(p95_latency, 2),
        "fps": round(fps, 2),
        "model_file_size_mb": round(file_size_mb, 2),
    }

    return metrics


def main():
    parser = argparse.ArgumentParser(description="Benchmark YOLOv8 and Deformable DETR models")
    parser.add_argument("--yolo_weights", type=str, default="yolov8n.pt", help="Path to YOLOv8 weights")
    parser.add_argument("--detr_weights", type=str, default="runs/deformable_detr_pothole", help="Path to Deformable DETR weights")
    parser.add_argument("--test_image", type=str, default="Data/test/images", help="Test image or directory")
    parser.add_argument("--iterations", type=int, default=30, help="Benchmark iterations")

    args = parser.parse_args()

    # Find a sample test image
    test_img = "Data/test/images"
    test_img_path = ""
    p = Path(test_img)
    if p.exists() and p.is_dir():
        imgs = list(p.glob("*.jpg")) + list(p.glob("*.png"))
        if imgs:
            test_img_path = str(imgs[0])

    results = []

    # Benchmark YOLOv8
    try:
        yolo_metrics = benchmark_model("yolov8", args.yolo_weights, test_img_path, args.iterations)
        results.append(yolo_metrics)
    except Exception as e:
        logger.error(f"Failed to benchmark YOLOv8: {e}")

    # Benchmark Deformable DETR
    try:
        detr_metrics = benchmark_model("deformable_detr", args.detr_weights, test_img_path, args.iterations)
        results.append(detr_metrics)
    except Exception as e:
        logger.error(f"Failed to benchmark Deformable DETR: {e}")

    # Save results to CSV and JSON
    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)

    json_path = out_dir / "performance_comparison.json"
    with open(json_path, "w") as f:
        json.dump(results, f, indent=4)
    logger.info(f"Performance comparison saved to {json_path}")

    csv_path = out_dir / "performance_comparison.csv"
    if results:
        keys = results[0].keys()
        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            for r in results:
                writer.writerow(r)
        logger.info(f"Performance comparison CSV saved to {csv_path}")


if __name__ == "__main__":
    main()
