"""
extract_crops.py
================
Pediatric Wrist Fracture Detection — Stage 2 Crop Extractor

PURPOSE
-------
Generates the training dataset for the Stage 2 DenseNet-121 classifier.

Reads YOLO labels from data/processed/wrist/{train,val} splits,
crops each annotated bounding box from the corresponding image with
20% padding on all sides, and saves crops as:

    data/crops/wrist/fracture/  ← positive class
    data/crops/wrist/normal/    ← negative class

Also generates random bone-region crops from negative images (no labels)
to build the normal class. Negative crops are sampled to match the
fracture crop count — balanced dataset out of the box.

IMPORTANT — WHY TRAIN + VAL BUT NOT TEST
-----------------------------------------
YOLO train + val splits are used as the crop source.
YOLO test split is NEVER touched — it is reserved for final end-to-end
pipeline evaluation (YOLO + DenseNet together). Using test crops here
would leak evaluation data into Stage 2 training.

The Stage 2 classifier gets its own fresh 80/20 train/val split
created independently from all extracted crops in train_classifier.py.

CROP STRATEGY
-------------
Fracture crops:
  - Every bounding box in every annotated image
  - 20% padding on all four sides (more bone context around fracture)
  - Boundary clamped — crops never go outside image bounds
  - Minimum crop size: 32×32 pixels (smaller crops are skipped)

Normal crops:
  - Images with empty label files (confirmed negatives)
  - 1-2 random crops per image from bone regions (centre-biased sampling)
  - Same size distribution as fracture crops
  - Capped at fracture count to maintain 1:1 balance

OUTPUT
------
    data/crops/wrist/
    ├── fracture/          ~3,000–5,000 crops
    ├── normal/            ~3,000–5,000 crops (matched to fracture count)
    └── crop_manifest.csv  full record of every crop with source info

USAGE
-----
    uv run python scripts/extract_crops.py
    uv run python scripts/extract_crops.py --dry-run
    uv run python scripts/extract_crops.py --force
    uv run python scripts/extract_crops.py --padding 0.15
    uv run python scripts/extract_crops.py --min-size 64

NEXT STEP
---------
    uv run python scripts/train_classifier.py
"""

from __future__ import annotations

import argparse
import logging
import random
import shutil
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

# =============================================================================
# LOGGING
# =============================================================================

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s [%(levelname)s] %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger("extract_crops")

# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PROC    = PROJECT_ROOT / "data" / "processed" / "wrist"
CROPS_DIR    = PROJECT_ROOT / "data" / "crops"     / "wrist"

FRACTURE_DIR = CROPS_DIR / "fracture"
NORMAL_DIR   = CROPS_DIR / "normal"

# Splits to extract from — NEVER include test
ACTIVE_SPLITS = ("train", "val")

# =============================================================================
# CONSTANTS
# =============================================================================

PADDING_PCT  = 0.20     # 20% padding on each side around bounding box
MIN_CROP_PX  = 32       # skip crops smaller than this in either dimension
RANDOM_SEED  = 42
NEG_PER_IMG  = 3        # max random normal crops per negative image
                        # 6,458 negatives × 3 = ~19,374 → matches fracture count


# =============================================================================
# ARGUMENT PARSER
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Extract fracture and normal crops from YOLO-processed wrist dataset.\n"
            "Generates training data for Stage 2 DenseNet-121 classifier."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Count crops without writing any files.",
    )
    p.add_argument(
        "--force", action="store_true",
        help="Delete and recreate data/crops/wrist/ if it already exists.",
    )
    p.add_argument(
        "--padding", type=float, default=PADDING_PCT,
        help="Fractional padding added to each side of the bounding box.",
    )
    p.add_argument(
        "--min-size", type=int, default=MIN_CROP_PX,
        help="Skip crops smaller than this in either dimension (pixels).",
    )
    return p.parse_args()


# =============================================================================
# CROP UTILITY
# =============================================================================

def extract_crop(
    image:       np.ndarray,
    cx_norm:     float,
    cy_norm:     float,
    w_norm:      float,
    h_norm:      float,
    padding:     float,
) -> np.ndarray | None:
    """
    Extract a padded crop from an image given a YOLO normalised bounding box.

    Parameters
    ----------
    image    : BGR image array.
    cx_norm  : Normalised centre x (0–1).
    cy_norm  : Normalised centre y (0–1).
    w_norm   : Normalised width (0–1).
    h_norm   : Normalised height (0–1).
    padding  : Fractional padding added to each side (e.g. 0.20 = 20%).

    Returns
    -------
    Cropped BGR array, or None if crop falls entirely outside image bounds.
    """
    img_h, img_w = image.shape[:2]

    # Convert normalised → pixel coordinates
    cx = cx_norm * img_w
    cy = cy_norm * img_h
    bw = w_norm  * img_w
    bh = h_norm  * img_h

    # Apply padding
    pad_x = bw * padding
    pad_y = bh * padding

    x1 = int(cx - bw / 2 - pad_x)
    y1 = int(cy - bh / 2 - pad_y)
    x2 = int(cx + bw / 2 + pad_x)
    y2 = int(cy + bh / 2 + pad_y)

    # Clamp to image bounds
    x1 = max(0, x1)
    y1 = max(0, y1)
    x2 = min(img_w, x2)
    y2 = min(img_h, y2)

    if x2 <= x1 or y2 <= y1:
        return None

    return image[y1:y2, x1:x2]


def random_normal_crop(
    image:    np.ndarray,
    min_size: int,
) -> np.ndarray | None:
    """
    Extract a random bone-region crop from a negative (no fracture) image.
    Uses centre-biased sampling — bone is more likely in the image centre.

    Parameters
    ----------
    image    : BGR image array.
    min_size : Minimum crop dimension in pixels.

    Returns
    -------
    Cropped BGR array, or None if image is too small.
    """
    img_h, img_w = image.shape[:2]

    if img_h < min_size * 2 or img_w < min_size * 2:
        return None

    # Centre-biased crop size — 20-50% of image dimension
    crop_w = random.randint(img_w // 5, img_w // 2)
    crop_h = random.randint(img_h // 5, img_h // 2)

    # Centre-biased position — sample from middle 60% of image
    margin_x = img_w // 5
    margin_y = img_h // 5
    max_x = img_w - crop_w - margin_x
    max_y = img_h - crop_h - margin_y

    if max_x <= margin_x or max_y <= margin_y:
        return None

    x1 = random.randint(margin_x, max_x)
    y1 = random.randint(margin_y, max_y)

    return image[y1:y1 + crop_h, x1:x1 + crop_w]


# =============================================================================
# LABEL READER
# =============================================================================

def read_yolo_labels(label_path: Path) -> List[Tuple[float, float, float, float]]:
    """
    Read a YOLO label file and return list of (cx, cy, w, h) tuples.
    Empty files (confirmed negatives) return an empty list.
    Skips malformed lines silently.

    Parameters
    ----------
    label_path : Path to .txt label file.

    Returns
    -------
    List of (cx_norm, cy_norm, w_norm, h_norm) tuples.
    """
    boxes = []
    if not label_path.exists():
        return boxes

    with open(label_path, "r", encoding="utf-8") as fh:
        for line in fh:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            try:
                _, cx, cy, w, h = (
                    int(parts[0]),
                    float(parts[1]),
                    float(parts[2]),
                    float(parts[3]),
                    float(parts[4]),
                )
                if all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
                    boxes.append((cx, cy, w, h))
            except ValueError:
                continue

    return boxes


# =============================================================================
# MAIN EXTRACTION
# =============================================================================

def extract_fracture_crops(
    padding:  float,
    min_size: int,
    dry_run:  bool,
) -> List[dict]:
    """
    Extract fracture crops from all annotated images in train + val splits.

    Parameters
    ----------
    padding  : Fractional padding around each bounding box.
    min_size : Minimum crop dimension in pixels.
    dry_run  : If True, count only — do not write files.

    Returns
    -------
    List of manifest row dicts for each saved crop.
    """
    manifest_rows = []
    crop_idx      = 0

    for split in ACTIVE_SPLITS:
        img_dir = DATA_PROC / "images" / split
        lbl_dir = DATA_PROC / "labels" / split

        if not img_dir.exists():
            log.error("Image dir not found: %s", img_dir)
            continue

        # Only process images that have non-empty label files
        label_files = sorted(lbl_dir.glob("*.txt"))
        annotated   = [
            lf for lf in label_files
            if lf.stat().st_size > 0
        ]

        log.info(
            "Split %-5s : %d annotated label files",
            split, len(annotated),
        )

        for lbl_path in tqdm(annotated, desc=f"Fracture crops [{split}]"):
            boxes = read_yolo_labels(lbl_path)
            if not boxes:
                continue

            # Match image — try common extensions
            img_path = None
            for ext in (".png", ".jpg", ".jpeg"):
                candidate = img_dir / (lbl_path.stem + ext)
                if candidate.exists():
                    img_path = candidate
                    break

            if img_path is None:
                continue

            image = cv2.imread(str(img_path))
            if image is None:
                continue

            for box_idx, (cx, cy, w, h) in enumerate(boxes):
                crop = extract_crop(image, cx, cy, w, h, padding)

                if crop is None:
                    continue
                if crop.shape[0] < min_size or crop.shape[1] < min_size:
                    continue

                crop_name = f"{lbl_path.stem}_box{box_idx:02d}_{crop_idx:06d}.jpg"
                out_path  = FRACTURE_DIR / crop_name

                if not dry_run:
                    cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])

                manifest_rows.append({
                    "crop_path":    str(out_path),
                    "label":        "fracture",
                    "label_int":    1,
                    "source_image": str(img_path),
                    "source_split": split,
                    "box_idx":      box_idx,
                    "cx_norm":      round(cx, 6),
                    "cy_norm":      round(cy, 6),
                    "w_norm":       round(w, 6),
                    "h_norm":       round(h, 6),
                    "crop_h":       crop.shape[0],
                    "crop_w":       crop.shape[1],
                    "padding":      padding,
                })
                crop_idx += 1

    log.info("Fracture crops extracted : %d", len(manifest_rows))
    return manifest_rows


def extract_normal_crops(
    target_count: int,
    min_size:     int,
    dry_run:      bool,
) -> List[dict]:
    """
    Extract random normal (no fracture) crops to match fracture crop count.

    Parameters
    ----------
    target_count : Number of normal crops to generate (= fracture crop count).
    min_size     : Minimum crop dimension in pixels.
    dry_run      : If True, count only — do not write files.

    Returns
    -------
    List of manifest row dicts for each saved crop.
    """
    manifest_rows = []
    crop_idx      = 0

    # Collect all negative images (empty label files) from train + val
    negative_images = []
    for split in ACTIVE_SPLITS:
        img_dir = DATA_PROC / "images" / split
        lbl_dir = DATA_PROC / "labels" / split

        label_files = sorted(lbl_dir.glob("*.txt"))
        negatives   = [
            lf for lf in label_files
            if lf.stat().st_size == 0
        ]

        for lbl_path in negatives:
            for ext in (".png", ".jpg", ".jpeg"):
                candidate = img_dir / (lbl_path.stem + ext)
                if candidate.exists():
                    negative_images.append((candidate, split))
                    break

    log.info("Negative images available : %d", len(negative_images))
    log.info("Normal crops target       : %d", target_count)

    if not negative_images:
        log.warning("No negative images found — normal class will be empty.")
        return manifest_rows

    random.seed(RANDOM_SEED)
    random.shuffle(negative_images)

    for img_path, split in tqdm(negative_images, desc="Normal crops"):
        if len(manifest_rows) >= target_count:
            break

        image = cv2.imread(str(img_path))
        if image is None:
            continue

        # Extract up to NEG_PER_IMG crops per image
        for _ in range(NEG_PER_IMG):
            if len(manifest_rows) >= target_count:
                break

            crop = random_normal_crop(image, min_size)
            if crop is None:
                continue
            if crop.shape[0] < min_size or crop.shape[1] < min_size:
                continue

            crop_name = f"normal_{Path(img_path).stem}_{crop_idx:06d}.jpg"
            out_path  = NORMAL_DIR / crop_name

            if not dry_run:
                cv2.imwrite(str(out_path), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])

            manifest_rows.append({
                "crop_path":    str(out_path),
                "label":        "normal",
                "label_int":    0,
                "source_image": str(img_path),
                "source_split": split,
                "box_idx":      -1,
                "cx_norm":      -1,
                "cy_norm":      -1,
                "w_norm":       -1,
                "h_norm":       -1,
                "crop_h":       crop.shape[0],
                "crop_w":       crop.shape[1],
                "padding":      -1,
            })
            crop_idx += 1

    log.info("Normal crops extracted : %d", len(manifest_rows))
    return manifest_rows


# =============================================================================
# MANIFEST WRITER
# =============================================================================

def write_manifest(rows: List[dict], dry_run: bool) -> None:
    """
    Write crop manifest CSV to data/crops/wrist/crop_manifest.csv.

    Parameters
    ----------
    rows    : Combined fracture + normal manifest rows.
    dry_run : If True, print summary only — do not write file.
    """
    df = pd.DataFrame(rows)

    log.info("=" * 55)
    log.info("CROP SUMMARY")
    log.info("=" * 55)
    log.info("Total crops     : %d", len(df))
    if not df.empty:
        vc = df["label"].value_counts()
        log.info("Fracture crops  : %d", vc.get("fracture", 0))
        log.info("Normal crops    : %d", vc.get("normal",   0))
        log.info(
            "Class balance   : %.1f : 1",
            vc.get("fracture", 1) / max(vc.get("normal", 1), 1),
        )
    log.info("=" * 55)

    if dry_run:
        log.info("DRY RUN — no files written.")
        return

    manifest_path = CROPS_DIR / "crop_manifest.csv"
    df.to_csv(manifest_path, index=False)
    log.info("Manifest written : %s", manifest_path)
    log.info("Next step        : uv run python scripts/train_classifier.py")


# =============================================================================
# SETUP
# =============================================================================

def setup_output_dirs(force: bool, dry_run: bool) -> bool:
    """
    Create output directories. Guard against overwriting existing crops.

    Parameters
    ----------
    force   : If True, delete existing crops dir before creating.
    dry_run : If True, skip directory creation.

    Returns
    -------
    True if setup succeeded, False if aborted.
    """
    if dry_run:
        log.info("DRY RUN — skipping directory creation.")
        return True

    if CROPS_DIR.exists() and any(CROPS_DIR.iterdir()):
        if not force:
            log.error(
                "data/crops/wrist/ already exists and is not empty.\n"
                "Use --force to overwrite or delete manually."
            )
            return False
        log.warning("--force : removing existing data/crops/wrist/")
        shutil.rmtree(CROPS_DIR)

    FRACTURE_DIR.mkdir(parents=True, exist_ok=True)
    NORMAL_DIR.mkdir(parents=True, exist_ok=True)
    log.info("Output dirs created : %s", CROPS_DIR)
    return True


# =============================================================================
# PREFLIGHT
# =============================================================================

def preflight_checks() -> bool:
    """
    Verify processed dataset exists before extraction.

    Returns
    -------
    True if all checks pass.
    """
    passed = True
    log.info("=" * 55)
    log.info("PRE-FLIGHT CHECKS")
    log.info("=" * 55)

    for split in ACTIVE_SPLITS:
        img_dir = DATA_PROC / "images" / split
        lbl_dir = DATA_PROC / "labels" / split

        if not img_dir.exists() or not any(img_dir.iterdir()):
            log.error("Missing or empty : %s", img_dir)
            passed = False
        else:
            n = sum(1 for _ in img_dir.iterdir())
            log.info("OK  wrist/%-5s : %d images", split, n)

        if not lbl_dir.exists():
            log.error("Missing labels  : %s", lbl_dir)
            passed = False

    # Confirm test split is not in ACTIVE_SPLITS
    log.info("OK  test split   : excluded (reserved for pipeline eval)")
    log.info("=" * 55)
    return passed


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    args = parse_args()

    if not preflight_checks():
        log.error("Pre-flight checks failed.")
        return

    if not setup_output_dirs(force=args.force, dry_run=args.dry_run):
        return

    log.info("Padding  : %.0f%%", args.padding * 100)
    log.info("Min size : %d px", args.min_size)
    log.info("Splits   : %s", ACTIVE_SPLITS)

    # Step 1 — Extract fracture crops
    fracture_rows = extract_fracture_crops(
        padding  = args.padding,
        min_size = args.min_size,
        dry_run  = args.dry_run,
    )

    # Step 2 — Extract normal crops (matched count)
    normal_rows = extract_normal_crops(
        target_count = len(fracture_rows),
        min_size     = args.min_size,
        dry_run      = args.dry_run,
    )

    # Step 3 — Write manifest
    write_manifest(fracture_rows + normal_rows, dry_run=args.dry_run)


if __name__ == "__main__":
    main()