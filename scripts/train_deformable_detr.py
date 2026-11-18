"""
Training / Fine-tuning script for Deformable DETR on pothole datasets.
Academic Final-Year Engineering Project:
"AI-Driven Vision-Based Pothole Detection for Improved Road Safety"
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import (
    DeformableDetrForObjectDetection,
    DeformableDetrImageProcessor,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


class PotholeDetrDataset(Dataset):
    """Custom PyTorch Dataset for loading YOLO format dataset for Deformable DETR."""

    def __init__(self, images_dir: Path, labels_dir: Path, processor: DeformableDetrImageProcessor) -> None:
        self.images_dir = Path(images_dir)
        self.labels_dir = Path(labels_dir)
        self.processor = processor
        self.image_files = sorted([
            f for f in self.images_dir.iterdir()
            if f.suffix.lower() in (".jpg", ".jpeg", ".png")
        ])

    def __len__(self) -> int:
        return len(self.image_files)

    def __getitem__(self, idx: int) -> dict:
        img_path = self.image_files[idx]
        image = Image.open(img_path).convert("RGB")
        w, h = image.size

        label_path = self.labels_dir / f"{img_path.stem}.txt"
        boxes = []
        labels = []

        if label_path.exists():
            with open(label_path, "r") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 5:
                        cls_id = int(parts[0])
                        cx, cy, bw, bh = map(float, parts[1:5])
                        # Convert YOLO format (cx, cy, w, h normalized) to [x1, y1, x2, y2] normalized
                        x1 = max(0.0, cx - bw / 2.0)
                        y1 = max(0.0, cy - bh / 2.0)
                        x2 = min(1.0, cx + bw / 2.0)
                        y2 = min(1.0, cy + bh / 2.0)
                        if x2 > x1 and y2 > y1:
                            boxes.append([x1, y1, x2, y2])
                            labels.append(cls_id)

        if not boxes:
            # Add dummy background box if no boxes (DETR training requires at least one target or handles empty)
            boxes = [[0.0, 0.0, 0.01, 0.01]]
            labels = [0]

        target = {
            "image_id": torch.tensor([idx]),
            "boxes": torch.tensor(boxes, dtype=torch.float32),
            "class_labels": torch.tensor(labels, dtype=torch.long),
        }

        encoding = self.processor(images=image, annotations=target, return_tensors="pt")
        pixel_values = encoding["pixel_values"].squeeze(0)
        pixel_mask = encoding["pixel_mask"].squeeze(0) if "pixel_mask" in encoding else None
        target_processed = encoding["labels"][0] if "labels" in encoding else target

        return {
            "pixel_values": pixel_values,
            "pixel_mask": pixel_mask,
            "labels": target_processed,
        }


def collate_fn(batch):
    pixel_values = [item["pixel_values"] for item in batch]
    pixel_mask = [item["pixel_mask"] for item in batch if item["pixel_mask"] is not None]
    labels = [item["labels"] for item in batch]

    pixel_values = torch.stack(pixel_values, dim=0)
    pixel_mask = torch.stack(pixel_mask, dim=0) if pixel_mask else None

    return {
        "pixel_values": pixel_values,
        "pixel_mask": pixel_mask,
        "labels": labels,
    }


def main():
    parser = argparse.ArgumentParser(description="Fine-tune Deformable DETR for Pothole Detection")
    parser.add_argument("--data_dir", type=str, default="Data", help="Dataset root directory")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate")
    parser.add_argument("--output_dir", type=str, default="runs/deformable_detr_pothole", help="Output directory")
    parser.add_argument("--device", type=str, default="auto", help="Device (auto, cpu, cuda)")
    parser.add_argument("--smoke_test", action="store_true", help="Run quick smoke test with 2 batches")

    args = parser.parse_args()

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    logger.info("Initializing Deformable DETR model and processor...")
    processor = DeformableDetrImageProcessor.from_pretrained("SenseTime/deformable-detr")
    model = DeformableDetrForObjectDetection.from_pretrained(
        "SenseTime/deformable-detr",
        num_labels=1,
        id2label={0: "pothole"},
        label2id={"pothole": 0},
        ignore_mismatched_sizes=True,
    )
    model.to(device)

    train_images = Path(args.data_dir) / "train" / "images"
    train_labels = Path(args.data_dir) / "train" / "labels"

    if not train_images.exists():
        logger.error(f"Training images directory not found: {train_images}")
        return

    train_dataset = PotholeDetrDataset(train_images, train_labels, processor)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    logger.info(f"Starting Deformable DETR training for {args.epochs} epochs on device {device}...")
    model.train()

    output_path = Path(args.output_dir) / "weights"
    output_path.mkdir(parents=True, exist_ok=True)

    training_logs = []

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        batch_count = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}")
        for batch_idx, batch in enumerate(pbar):
            if args.smoke_test and batch_idx >= 2:
                break

            pixel_values = batch["pixel_values"].to(device)
            pixel_mask = batch["pixel_mask"].to(device) if batch["pixel_mask"] is not None else None
            labels = [{k: v.to(device) for k, v in t.items()} for t in batch["labels"]]

            optimizer.zero_grad()
            outputs = model(pixel_values=pixel_values, pixel_mask=pixel_mask, labels=labels)
            loss = outputs.loss

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()
            batch_count += 1
            pbar.set_postfix({"loss": f"{loss.item():.4f}"})

        avg_loss = epoch_loss / max(1, batch_count)
        logger.info(f"Epoch {epoch+1} finished. Average Loss: {avg_loss:.4f}")
        training_logs.append({"epoch": epoch + 1, "loss": avg_loss})

    # Save model weights and config
    best_weights_dir = Path(args.output_dir)
    model.save_pretrained(best_weights_dir)
    processor.save_pretrained(best_weights_dir)

    # Save logs
    logs_path = Path(args.output_dir) / "training_log.json"
    with open(logs_path, "w") as f:
        json.dump(training_logs, f, indent=4)

    logger.info(f"Deformable DETR training completed. Model saved to {best_weights_dir}")


if __name__ == "__main__":
    main()
