"""
Dataset validation and statistics script for Pothole Detection project.
Validates train, val, and test splits (images and labels), computes statistics,
saves results/dataset_statistics.json, and generates visualization charts.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def validate_split(images_dir: Path, labels_dir: Path) -> dict:
    stats = {
        "total_images": 0,
        "total_labels": 0,
        "missing_labels": 0,
        "empty_labels": 0,
        "invalid_boxes": 0,
        "pothole_instances": 0,
        "image_widths": [],
        "image_heights": [],
        "box_areas": [],
    }

    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    if not images_dir.exists():
        logger.warning(f"Images directory not found: {images_dir}")
        return stats

    image_files = [f for f in images_dir.iterdir() if f.suffix.lower() in image_extensions]
    stats["total_images"] = len(image_files)

    for img_path in image_files:
        # Read image to get dimensions
        img = cv2.imread(str(img_path))
        if img is None:
            logger.warning(f"Could not read image: {img_path}")
            continue
        h, w = img.shape[:2]
        stats["image_widths"].append(w)
        stats["image_heights"].append(h)

        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            stats["missing_labels"] += 1
            continue

        stats["total_labels"] += 1
        with open(label_path, "r") as f:
            lines = f.readlines()

        if len(lines) == 0:
            stats["empty_labels"] += 1
            continue

        for line in lines:
            parts = line.strip().split()
            if len(parts) < 5:
                stats["invalid_boxes"] += 1
                continue
            try:
                cls_id = int(parts[0])
                x_center, y_center, box_w, box_h = map(float, parts[1:5])
                if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 0 < box_w <= 1 and 0 < box_h <= 1):
                    stats["invalid_boxes"] += 1
                area = box_w * box_h
                stats["box_areas"].append(area)
                stats["pothole_instances"] += 1
            except ValueError:
                stats["invalid_boxes"] += 1

    return stats


def main():
    data_root = Path("Data")
    splits = ["train", "valid", "test"]
    overall_stats = {}

    total_images_all = 0
    total_instances_all = 0
    all_box_areas = []

    for split in splits:
        img_dir = data_root / split / "images"
        lbl_dir = data_root / split / "labels"
        logger.info(f"Validating split: {split}")
        split_stats = validate_split(img_dir, lbl_dir)
        overall_stats[split] = split_stats
        total_images_all += split_stats["total_images"]
        total_instances_all += split_stats["pothole_instances"]
        all_box_areas.extend(split_stats["box_areas"])

    summary = {
        "total_images": total_images_all,
        "total_pothole_instances": total_instances_all,
        "splits": overall_stats,
    }

    # Size categorization (Small, Medium, Large)
    small_count = sum(1 for a in all_box_areas if a < 0.01)
    medium_count = sum(1 for a in all_box_areas if 0.01 <= a < 0.04)
    large_count = sum(1 for a in all_box_areas if a >= 0.04)

    summary["size_distribution"] = {
        "small (<0.01)": small_count,
        "medium (0.01-0.04)": medium_count,
        "large (>=0.04)": large_count,
    }

    out_path = Path("results/dataset_statistics.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=4)
    logger.info(f"Dataset statistics saved to {out_path}")

    # Generate dataset distribution chart
    plt.figure(figsize=(8, 6))
    sns.set_theme(style="whitegrid")
    split_names = ["Train", "Validation", "Test"]
    img_counts = [overall_stats[s]["total_images"] for s in splits]
    inst_counts = [overall_stats[s]["pothole_instances"] for s in splits]

    x = np.arange(len(split_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 6))
    rects1 = ax.bar(x - width/2, img_counts, width, label='Images', color='#1f77b4')
    rects2 = ax.bar(x + width/2, inst_counts, width, label='Pothole Instances', color='#ff7f0e')

    ax.set_ylabel('Count')
    ax.set_title('Dataset Split Distribution (Images vs Pothole Instances)')
    ax.set_xticks(x)
    ax.set_xticklabels(split_names)
    ax.legend()

    plt.tight_layout()
    chart_path = Path("results/graphs/dataset_distribution.png")
    chart_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(chart_path, dpi=300)
    plt.close()
    logger.info(f"Dataset distribution chart saved to {chart_path}")


if __name__ == "__main__":
    main()
