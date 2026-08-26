"""Evaluate a trained classifier checkpoint against a held-out labeled set.

Usage:
    python scripts/evaluate_classifier.py --data-dir data/processed/test_catalog

The checkpoint's category head was trained with class indices assigned
by sorting whichever subfolders existed under --train-dir at training
time (see `ClothingDataset.from_folder`). This rebuilds that exact same
class_to_idx from --train-dir's subfolder names rather than deriving it
independently from --data-dir -- the held-out set may not contain every
category (or could contain them in a different sorted order if any are
missing), which would silently misalign predicted indices with labels
if class_to_idx were rebuilt from --data-dir alone.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from wearnex.config import MODELS_DIR, PROCESSED_DIR
from wearnex.data.dataset import ClothingDataset
from wearnex.data.io import list_image_paths
from wearnex.data.preprocess import ClothingPreprocessor
from wearnex.models.classifier import ClothingClassifier
from wearnex.training.utils import get_device


def _class_to_idx(train_dir: Path) -> dict[str, int]:
    names = sorted(p.name for p in train_dir.iterdir() if p.is_dir())
    return {name: idx for idx, name in enumerate(names)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True, help="Held-out <category>/<image>.jpg directory to evaluate on")
    parser.add_argument(
        "--train-dir", type=Path, default=PROCESSED_DIR / "catalog",
        help="Directory the checkpoint was trained on, used only to reconstruct its class_to_idx",
    )
    parser.add_argument("--checkpoint", type=Path, default=MODELS_DIR / "classifier.pt")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--confusion-matrix", action="store_true", help="Print a full true-vs-predicted category breakdown")
    args = parser.parse_args()

    class_to_idx = _class_to_idx(args.train_dir)
    idx_to_class = {idx: name for name, idx in class_to_idx.items()}

    samples = []
    for name, idx in class_to_idx.items():
        class_dir = args.data_dir / name
        if class_dir.is_dir():
            samples += [(path, idx) for path in list_image_paths(class_dir, recursive=True)]

    dataset = ClothingDataset(samples, class_to_idx, preprocessor=ClothingPreprocessor(mode="eval"))
    if dataset.skipped:
        print(f"Skipped {len(dataset.skipped)} unreadable/missing files")
    if len(dataset) == 0:
        raise SystemExit(f"No evaluable images found under {args.data_dir} for classes {list(class_to_idx)}")

    device = get_device()
    model = ClothingClassifier.load(args.checkpoint, map_location=str(device)).to(device)
    model.eval()

    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)

    correct = 0
    per_class_correct: Counter = Counter()
    per_class_total: Counter = Counter()
    num_classes = len(class_to_idx)
    confusion = np.zeros((num_classes, num_classes), dtype=int)  # rows = true, columns = predicted

    with torch.no_grad():
        for images, labels in tqdm(loader, desc="evaluate"):
            images, labels = images.to(device), labels.to(device)
            preds = model(images)["category_logits"].argmax(dim=1)
            correct += (preds == labels).sum().item()
            for label, pred in zip(labels.tolist(), preds.tolist()):
                per_class_total[label] += 1
                confusion[label, pred] += 1
                if label == pred:
                    per_class_correct[label] += 1

    print(f"\nOverall accuracy: {correct / len(dataset):.4f} ({correct}/{len(dataset)})")
    print("\nPer-category accuracy:")
    for idx in sorted(per_class_total):
        total = per_class_total[idx]
        acc = per_class_correct[idx] / total
        print(f"  {idx_to_class[idx]:12s} {acc:.4f}  ({per_class_correct[idx]}/{total})")

    if args.confusion_matrix:
        names = [idx_to_class[i] for i in range(num_classes)]
        col_width = max(5, max(len(n) for n in names[:4]) + 1)  # short abbreviated columns
        print("\nConfusion matrix (rows = true category, columns = predicted; abbreviated to 4 chars):")
        header = " " * 12 + "".join(f"{n[:4]:>{col_width}}" for n in names)
        print(header)
        for i, name in enumerate(names):
            row = "".join(f"{confusion[i, j]:>{col_width}}" for j in range(num_classes))
            print(f"{name:12s}{row}")


if __name__ == "__main__":
    main()
