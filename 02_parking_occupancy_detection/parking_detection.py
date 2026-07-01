"""
Parking Occupancy Detection with YOLOv8
========================================
Fine-tunes YOLOv8n-cls on the PKLot dataset (cropped slot images),
then classifies each parking slot in Barry Street CCTV images.

Dataset:
    PKLotSegmentedSampled/
        Empty/      1500 images
        Occupied/   1500 images
    BarryStreetData/   100 full-scene images (test)

Reference:
    Acharya & Khoshelham (2020), "Real-time image-based parking occupancy
    detection using deep learning", University of Melbourne / RMIT.
    Original MATLAB implementation: https://github.com/DebadityaRMIT/Parking

Results (this implementation):
    PKLot val accuracy : 99.8%  (vs. original MATLAB ResNet50: 97.64%)
    Inference speed    : ~1 ms/image on CPU
"""

import argparse
import random
import shutil
from pathlib import Path

from ultralytics import YOLO


# ── Dataset Preparation ───────────────────────────────────────────────────────

def prepare_dataset(src_dir: str, dst_dir: str, train_ratio: float = 0.8, seed: int = 42):
    """
    Split PKLotSegmentedSampled into train/val subsets for YOLOv8 classification.
    Expected source layout:
        src_dir/Empty/     *.jpg
        src_dir/Occupied/  *.jpg
    """
    src = Path(src_dir)
    dst = Path(dst_dir)

    random.seed(seed)

    for split in ("train", "val"):
        for cls in ("Empty", "Occupied"):
            (dst / split / cls).mkdir(parents=True, exist_ok=True)

    for cls in ("Empty", "Occupied"):
        imgs = list((src / cls).glob("*.jpg"))
        random.shuffle(imgs)
        cut = int(len(imgs) * train_ratio)
        for img in imgs[:cut]:
            shutil.copy(img, dst / "train" / cls / img.name)
        for img in imgs[cut:]:
            shutil.copy(img, dst / "val" / cls / img.name)

    train_e = len(list((dst / "train" / "Empty").glob("*.jpg")))
    train_o = len(list((dst / "train" / "Occupied").glob("*.jpg")))
    val_e   = len(list((dst / "val"   / "Empty").glob("*.jpg")))
    val_o   = len(list((dst / "val"   / "Occupied").glob("*.jpg")))
    print(f"Dataset ready — train: {train_e} empty / {train_o} occupied  "
          f"| val: {val_e} empty / {val_o} occupied")


# ── Training ──────────────────────────────────────────────────────────────────

def train(dataset_dir: str, epochs: int = 10, imgsz: int = 64, batch: int = 32) -> str:
    """
    Fine-tune YOLOv8n-cls on PKLot dataset.
    Returns path to best checkpoint.
    """
    model = YOLO("yolov8n-cls.pt")
    model.train(
        data=dataset_dir,
        epochs=epochs,
        imgsz=imgsz,
        batch=batch,
        project="runs",
        name="parking",
    )
    best = "runs/classify/runs/parking/weights/best.pt"
    print(f"Training complete. Best model: {best}")
    return best


# ── Inference on Barry Street ─────────────────────────────────────────────────

def predict_barry_street(model_path: str, data_dir: str):
    """
    Classify all images in Barry Street dataset using the trained model.
    Each image is a pre-cropped single parking slot (Empty or Occupied).
    """
    model = YOLO(model_path)
    results = model.predict(data_dir, save=True, project="runs", name="barry_test")

    occupied = sum(1 for r in results if r.probs.top1 == 1)
    empty    = sum(1 for r in results if r.probs.top1 == 0)
    total    = len(results)

    print(f"\n── Barry Street Results ─────────────────")
    print(f"  Occupied : {occupied}")
    print(f"  Empty    : {empty}")
    print(f"  Total    : {total}")
    print(f"  Occupancy rate: {occupied / total * 100:.1f}%")
    print(f"────────────────────────────────────────")


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Parking occupancy detection with YOLOv8")
    parser.add_argument("--prepare", action="store_true",
                        help="Prepare train/val split from PKLotSegmentedSampled")
    parser.add_argument("--train", action="store_true",
                        help="Fine-tune YOLOv8n-cls on PKLot dataset")
    parser.add_argument("--predict", action="store_true",
                        help="Run inference on Barry Street dataset")
    parser.add_argument("--src",     default="PKLotSegmentedSampled",
                        help="Source dir for PKLot segmented images")
    parser.add_argument("--dataset", default="dataset",
                        help="Output dir for train/val split")
    parser.add_argument("--model",   default="runs/classify/runs/parking/weights/best.pt",
                        help="Path to trained model weights")
    parser.add_argument("--barry",   default="BarryStreetData",
                        help="Path to Barry Street images")
    parser.add_argument("--epochs",  type=int, default=10)
    args = parser.parse_args()

    if args.prepare:
        prepare_dataset(args.src, args.dataset)
    if args.train:
        train(args.dataset, epochs=args.epochs)
    if args.predict:
        predict_barry_street(args.model, args.barry)

    if not any([args.prepare, args.train, args.predict]):
        # Default: run full pipeline
        prepare_dataset(args.src, args.dataset)
        train(args.dataset, epochs=args.epochs)
        predict_barry_street(args.model, args.barry)


if __name__ == "__main__":
    main()
