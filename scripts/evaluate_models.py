"""
Comparative evaluation script for YOLOv8 and Deformable DETR.
Academic Final-Year Engineering Project:
"AI-Driven Vision-Based Pothole Detection for Improved Road Safety"
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src.detection.detector_factory import create_detector
from src.evaluation.evaluator import ModelEvaluator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def main():
    parser = argparse.ArgumentParser(description="Evaluate YOLOv8 and Deformable DETR on test set")
    parser.add_argument("--yolo_weights", type=str, default="yolov8n.pt", help="YOLOv8 weights")
    parser.add_argument("--detr_weights", type=str, default="runs/deformable_detr_pothole", help="Deformable DETR weights")
    parser.add_argument("--test_images", type=str, default="Data/test/images", help="Test images directory")
    parser.add_argument("--test_labels", type=str, default="Data/test/labels", help="Test labels directory")
    parser.add_argument("--max_images", type=int, default=50, help="Max test images to evaluate")

    args = parser.parse_args()

    results = []

    # Evaluate YOLOv8
    try:
        logger.info("Evaluating YOLOv8...")
        yolo_detector = create_detector("yolov8", args.yolo_weights)
        yolo_evaluator = ModelEvaluator(yolo_detector, args.test_images, args.test_labels)
        yolo_metrics = yolo_evaluator.evaluate(max_images=args.max_images)
        results.append(yolo_metrics)
    except Exception as e:
        logger.error(f"YOLOv8 evaluation failed: {e}")

    # Evaluate Deformable DETR
    try:
        logger.info("Evaluating Deformable DETR...")
        detr_detector = create_detector("deformable_detr", args.detr_weights)
        detr_evaluator = ModelEvaluator(detr_detector, args.test_images, args.test_labels)
        detr_metrics = detr_evaluator.evaluate(max_images=args.max_images)
        results.append(detr_metrics)
    except Exception as e:
        logger.error(f"Deformable DETR evaluation failed: {e}")

    out_dir = Path("results")
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "evaluation_summary.json"
    with open(summary_path, "w") as f:
        json.dump(results, f, indent=4)
    logger.info(f"Evaluation summary saved to {summary_path}")

    # Generate comparison charts
    if len(results) >= 2:
        models = [r["model_name"] for r in results]
        mAPs = [r["map_50"] for r in results]
        precisions = [r["precision"] for r in results]
        recalls = [r["recall"] for r in results]
        f1s = [r["f1_score"] for r in results]

        plt.figure(figsize=(10, 6))
        sns.set_theme(style="whitegrid")
        x = range(len(models))
        width = 0.2

        plt.bar([i - width for i in x], precisions, width, label="Precision", color="#1f77b4")
        plt.bar([i for i in x], recalls, width, label="Recall", color="#ff7f0e")
        plt.bar([i + width for i in x], f1s, width, label="F1-Score", color="#2ca02c")

        plt.xlabel("Model Architecture")
        plt.ylabel("Score")
        plt.title("Comparative Performance: Precision, Recall, F1-Score")
        plt.xticks(list(x), models)
        plt.ylim(0, 1.05)
        plt.legend()
        plt.tight_layout()

        chart_path = Path("results/graphs/model_comparison.png")
        chart_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(chart_path, dpi=300)
        plt.close()
        logger.info(f"Model comparison chart saved to {chart_path}")


if __name__ == "__main__":
    main()
