"""
Build a proper 4-class dataset from the original Brain Tumor MRI source.

Expected raw folder names (any of these work):
  glioma / glioma_tumor
  meningioma / meningioma_tumor
  pituitary / pituitary_tumor
  notumor / no_tumor

Expected top-level layout (either style):
  Dataset/Training/glioma/...
  Dataset/Testing/glioma/...

  Dataset/glioma/...   (script will auto split 80/20 train/test)
"""

import os
import shutil
from pathlib import Path
from typing import Optional

from config import SOURCE_DATASET, DATASET_DIR

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

# Raw folder name -> output class folder
CLASS_ALIASES = {
    "glioma": "GLIOMA",
    "glioma_tumor": "GLIOMA",
    "meningioma": "MENINGIOMA",
    "meningioma_tumor": "MENINGIOMA",
    "pituitary": "PITUITARY",
    "pituitary_tumor": "PITUITARY",
    "notumor": "NORMAL",
    "no_tumor": "NORMAL",
}

SPLIT_ALIASES = {
    "train": "Train",
    "training": "Train",
    "test": "Test",
    "testing": "Test",
}


def is_image(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def normalize_split(name: str) -> Optional[str]:
    return SPLIT_ALIASES.get(name.lower())


def normalize_class(name: str) -> Optional[str]:
    return CLASS_ALIASES.get(name.lower())


def find_class_folders(root: Path) -> list[tuple[str, str, Path]]:
    """
    Return list of (split, class_name, folder_path).
    Supports:
      root/Training/glioma
      root/Testing/meningioma
      root/glioma   (no split -> handled later)
    """
    found = []

    if not root.exists():
        return found

    for child in root.iterdir():
        if not child.is_dir():
            continue

        split = normalize_split(child.name)
        if split:
            for class_dir in child.iterdir():
                if not class_dir.is_dir():
                    continue
                class_name = normalize_class(class_dir.name)
                if class_name:
                    found.append((split, class_name, class_dir))
            continue

        class_name = normalize_class(child.name)
        if class_name:
            found.append(("UNSPLIT", class_name, child))

    return found


def copy_images(src_dir: Path, dst_dir: Path) -> int:
    dst_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for img in src_dir.iterdir():
        if img.is_file() and is_image(img):
            shutil.copy2(img, dst_dir / img.name)
            count += 1
    return count


def auto_split_unsplit_entries(entries: list[tuple[str, str, Path]], train_ratio=0.8):
    """If source has no Train/Test folders, split each class 80/20."""
    import random

    random.seed(42)
    result = []

    for _, class_name, folder in entries:
        images = [p for p in folder.iterdir() if p.is_file() and is_image(p)]
        images.sort(key=lambda p: p.name)
        random.shuffle(images)

        split_idx = int(len(images) * train_ratio)
        train_imgs = images[:split_idx]
        test_imgs = images[split_idx:]

        train_dir = Path(DATASET_DIR) / "Train" / class_name
        test_dir = Path(DATASET_DIR) / "Test" / class_name
        train_dir.mkdir(parents=True, exist_ok=True)
        test_dir.mkdir(parents=True, exist_ok=True)

        for img in train_imgs:
            shutil.copy2(img, train_dir / img.name)
        for img in test_imgs:
            shutil.copy2(img, test_dir / img.name)

        result.append(("Train", class_name, len(train_imgs)))
        result.append(("Test", class_name, len(test_imgs)))

    return result


def build_dataset():
    source = Path(SOURCE_DATASET)
    target = Path(DATASET_DIR)

    print("=" * 70)
    print("BUILDING 4-CLASS DATASET")
    print("=" * 70)
    print(f"Source: {source}")
    print(f"Target: {target}")

    if not source.exists():
        raise FileNotFoundError(
            f"Source dataset not found at:\n  {source}\n\n"
            "Download the Brain Tumor MRI dataset and extract it to the Dataset/ folder.\n"
            "See SETUP_GUIDE.md Step 1."
        )

    entries = find_class_folders(source)
    if not entries:
        raise ValueError(
            f"No valid class folders found under {source}.\n"
            "Expected folders like glioma, meningioma, pituitary, notumor."
        )

    if target.exists():
        shutil.rmtree(target)

    summary = []

    if any(split == "UNSPLIT" for split, _, _ in entries):
        print("\nNo Train/Test folders detected — using 80/20 auto split.")
        summary = auto_split_unsplit_entries(entries)
    else:
        for split, class_name, folder in entries:
            dst = target / split / class_name
            count = copy_images(folder, dst)
            summary.append((split, class_name, count))

    print("\nDataset summary:")
    print("-" * 70)
    for split, class_name, count in summary:
        print(f"  {split:5s} / {class_name:12s}: {count:4d} images")

    print("\n" + "=" * 70)
    print("DATASET READY")
    print("=" * 70)
    print(f"\nNext step:\n  python train_hybrid_4class.py")


if __name__ == "__main__":
    build_dataset()
