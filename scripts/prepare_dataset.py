"""
prepare_dataset.py
==================
Pediatric Fracture Detection System — Sprint 1: Data Foundation

PURPOSE
-------
Reads GRAZPEDWRI-DX, FracAtlas, and PediaSHF-DX raw datasets,
normalises all YOLO labels to a unified class schema, splits images
into train/val/test by fracture status, hard-links images and writes
label files into data/processed/, and writes manifest CSVs + YOLO
dataset.yaml files into data/splits/.

SPLIT STRATEGY
--------------
For each region (wrist, elbow) independently:
    1. Collect all fractured images  -> split 70/15/15
    2. Collect all negative images   -> split 70/15/15
    3. Merge both groups             -> balanced train / val / test

Image-level split. No patient-level grouping.

REGIONS
-------
WRIST : GRAZPEDWRI all 20,327 + FracAtlas hand 1,538
        Forearm merged into wrist — only 119 forearm fracture
        annotations in GRAZPEDWRI, insufficient for separate model.

ELBOW : PediaSHF 2,015 annotated + 8,310 hard negatives

FOREARM: DROPPED — insufficient data.

MODEL (locked)
--------------
Both regions use YOLOv11-Seg.
Wrist  : fine-tune from official YOLOv11-Seg COCO pretrained weights.
Elbow  : fine-tune from PediaSHF authors weights (0.96 precision baseline).

USAGE
-----
    uv run python scripts/prepare_dataset.py
    uv run python scripts/prepare_dataset.py --dry-run
    uv run python scripts/prepare_dataset.py --audit-only
    uv run python scripts/prepare_dataset.py --force
    uv run python scripts/prepare_dataset.py --no-hardlink

VERIFIED GROUND TRUTH (March 2026)
-----------------------------------
GRAZPEDWRI:
    CSV columns: filestem, patient_id, gender, age, fracture_visible
    fracture_visible is 1.0 or NaN — read as float then compare.
    Label class 8 = text -> strip, never train on it.

FracAtlas:
    CSV columns: image_id, hand, leg, hip, shoulder, fractured
    Images in images/Fractured/ and images/Non_fractured/
    hand == 1 -> wrist only.

PediaSHF:
    No CSV. Patient ID from filename stem (train_1000 -> 1000).
    01.train/ + 02.train_txt/ -> annotated elbow images
    03.validation/ -> unannotated elbow images (hard negatives)
    04.yolov11/ -> IGNORE

UNIFIED CLASS SCHEMA
--------------------
    0  fracture
    1  periosteal_reaction
    2  bone_anomaly
    3  soft_tissue
    4  foreign_body
    5  metal
    6  vascular
    7  no_finding
    STRIP: 8 text
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.progress import (
    Progress, SpinnerColumn, TextColumn, BarColumn, MofNCompleteColumn
)

# =============================================================================
# LOGGING
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("prepare_dataset")
console = Console()

# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT   = Path(__file__).resolve().parent.parent
DATA_RAW       = PROJECT_ROOT / "data" / "raw"
DATA_PROC      = PROJECT_ROOT / "data" / "processed"
DATA_SPLITS    = PROJECT_ROOT / "data" / "splits"

GRAZ_ROOT      = DATA_RAW / "grazpedwri" / "GRAZPEDWRI-DX"
FRACATLAS_ROOT = DATA_RAW / "fracatlas"  / "FracAtlas"
PEDIASHF_ROOT  = DATA_RAW / "pediashf"  / "PediaSHF-DX"

GRAZ_IMAGE_PARTS = [
    GRAZ_ROOT / "images_part1",
    GRAZ_ROOT / "images_part2",
    GRAZ_ROOT / "images_part3",
    GRAZ_ROOT / "images_part4",
]
GRAZ_LABELS_DIR      = GRAZ_ROOT / "folder_structure" / "yolov5" / "labels"
GRAZ_CSV             = GRAZ_ROOT / "dataset.csv"

FRACATLAS_IMAGES_DIR = FRACATLAS_ROOT / "images"
FRACATLAS_LABELS_DIR = FRACATLAS_ROOT / "Annotations" / "YOLO"
FRACATLAS_CSV        = FRACATLAS_ROOT / "dataset.csv"

PEDIASHF_TRAIN_IMGS  = PEDIASHF_ROOT / "01.train"
PEDIASHF_TRAIN_LBLS  = PEDIASHF_ROOT / "02.train_txt"
PEDIASHF_VAL_IMGS    = PEDIASHF_ROOT / "03.validation"

# =============================================================================
# UNIFIED CLASS SCHEMA
# =============================================================================

UNIFIED_CLASSES: Dict[int, str] = {
    0: "fracture",
    1: "periosteal_reaction",
    2: "bone_anomaly",
    3: "soft_tissue",
    4: "foreign_body",
    5: "metal",
    6: "vascular",
    7: "no_finding",
}
UNIFIED_CLASS_IDS: Dict[str, int] = {v: k for k, v in UNIFIED_CLASSES.items()}

GRAZ_CLASS_MAP: Dict[int, str] = {
    0: "fracture",
    1: "periosteal_reaction",
    2: "bone_anomaly",
    3: "soft_tissue",
    4: "foreign_body",
    5: "metal",
    6: "vascular",
    7: "no_finding",
    8: "text",      # stripped — never trained on
}
FRACATLAS_CLASS_MAP: Dict[int, str] = {0: "fracture"}
PEDIASHF_CLASS_MAP:  Dict[int, str] = {0: "fracture"}
STRIP_CLASSES:       set            = {"text"}

# =============================================================================
# SPLIT RATIOS
# =============================================================================

TRAIN_RATIO  = 0.70
VAL_RATIO    = 0.15
TEST_RATIO   = 0.15
RANDOM_SEED  = 42
ACTIVE_REGIONS = ["wrist", "elbow"]

# =============================================================================
# DATA CLASS
# =============================================================================

@dataclass
class ImageRecord:
    """
    One image in the unified dataset.

    Attributes
    ----------
    image_path     : Absolute path to source image.
    label_path     : Absolute path to YOLO label. None = hard negative.
    patient_id     : Dataset-prefixed identifier (informational only).
    age            : Patient age. None if unavailable.
    gender         : 'M' or 'F'. None if unavailable.
    body_part      : 'wrist' | 'elbow'
    fractured      : 1 if fracture annotation present, else 0.
    dataset_source : 'grazpedwri' | 'fracatlas' | 'pediashf'
    split          : 'train' | 'val' | 'test'. None until assigned.
    annotations    : List of [unified_class_id, cx, cy, w, h].
    """
    image_path:     Path
    label_path:     Optional[Path]
    patient_id:     str
    age:            Optional[float]
    gender:         Optional[str]
    body_part:      str
    fractured:      int
    dataset_source: str
    split:          Optional[str]     = None
    annotations:    List[List[float]] = field(default_factory=list)


# =============================================================================
# LABEL PARSER
# =============================================================================

def parse_label_file(
    label_path: Optional[Path],
    class_map:  Dict[int, str],
) -> Tuple[List[List[float]], bool]:
    """
    Parse a YOLO .txt label file and remap to unified class schema.

    Strips classes in STRIP_CLASSES (e.g. burned-in text annotations).
    Skips malformed lines silently.

    Parameters
    ----------
    label_path : Path to .txt file. None or missing -> empty result.
    class_map  : Raw class ID -> class name for this dataset.

    Returns
    -------
    annotations  : List of [unified_class_id, cx, cy, w, h].
    has_fracture : True if any annotation maps to 'fracture'.
    """
    annotations:  List[List[float]] = []
    has_fracture: bool = False

    if label_path is None or not label_path.exists():
        return annotations, has_fracture

    with open(label_path, "r", encoding="utf-8") as fh:
        for line_no, raw in enumerate(fh, start=1):
            line = raw.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 5:
                continue
            try:
                raw_id = int(parts[0])
                cx, cy, w, h = (
                    float(parts[1]), float(parts[2]),
                    float(parts[3]), float(parts[4])
                )
            except ValueError:
                continue
            if not all(0.0 <= v <= 1.0 for v in (cx, cy, w, h)):
                continue
            class_name = class_map.get(raw_id)
            if class_name is None or class_name in STRIP_CLASSES:
                continue
            unified_id = UNIFIED_CLASS_IDS.get(class_name)
            if unified_id is None:
                continue
            annotations.append([float(unified_id), cx, cy, w, h])
            if class_name == "fracture":
                has_fracture = True

    return annotations, has_fracture


# =============================================================================
# FILE INDEX BUILDER
# =============================================================================

def build_file_index(
    directories: List[Path],
    extensions:  Tuple[str, ...],
) -> Dict[str, Path]:
    """
    Build lowercase-stem -> Path lookup by scanning directories.
    First occurrence wins on duplicate stems.
    """
    index: Dict[str, Path] = {}
    for directory in directories:
        if not directory.exists():
            continue
        for p in directory.rglob("*"):
            if p.suffix.lower() in extensions:
                key = p.stem.lower()
                if key not in index:
                    index[key] = p
    return index


# =============================================================================
# GRAZPEDWRI PARSER
# =============================================================================

def parse_grazpedwri() -> List[ImageRecord]:
    """
    Parse all GRAZPEDWRI-DX images.

    All images -> body_part='wrist' (forearm merged in).
    fracture_visible column is read as float (1.0 = fractured, NaN = not).

    Returns
    -------
    List[ImageRecord] with split=None.
    """
    log.info("Parsing GRAZPEDWRI-DX ...")

    if not GRAZ_CSV.exists():
        log.error("GRAZPEDWRI dataset.csv not found: %s", GRAZ_CSV)
        sys.exit(1)

    df = pd.read_csv(GRAZ_CSV)
    required = {"filestem", "patient_id", "gender", "age", "fracture_visible"}
    missing  = required - set(df.columns)
    if missing:
        log.error("GRAZPEDWRI CSV missing columns: %s", missing)
        sys.exit(1)

    image_index = build_file_index(GRAZ_IMAGE_PARTS, (".png", ".jpg", ".jpeg"))
    label_index = build_file_index([GRAZ_LABELS_DIR], (".txt",))

    records:        List[ImageRecord] = []
    missing_images: int = 0
    missing_labels: int = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[cyan]GRAZPEDWRI[/cyan]"),
        BarColumn(), MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("", total=len(df))

        for _, row in df.iterrows():
            progress.advance(task)

            filestem = str(row["filestem"]).strip()
            stem_key = filestem.lower()

            img_path = image_index.get(stem_key)
            if img_path is None:
                missing_images += 1
                continue

            lbl_path = label_index.get(stem_key)
            if lbl_path is None:
                missing_labels += 1

            annotations, _ = parse_label_file(lbl_path, GRAZ_CLASS_MAP)

            # fracture_visible is float 1.0 or NaN
            try:
                fractured = 1 if int(float(row["fracture_visible"])) == 1 else 0
            except (ValueError, TypeError):
                fractured = 0

            try:
                age = float(row["age"])
            except (ValueError, TypeError):
                age = None

            gender = str(row.get("gender", "")).strip().upper() or None
            if gender not in ("M", "F"):
                gender = None

            records.append(ImageRecord(
                image_path     = img_path,
                label_path     = lbl_path,
                patient_id     = f"graz_{str(row['patient_id']).strip()}",
                age            = age,
                gender         = gender,
                body_part      = "wrist",
                fractured      = fractured,
                dataset_source = "grazpedwri",
                annotations    = annotations,
            ))

    log.info(
        "GRAZPEDWRI: %d records | %d missing images | %d missing labels",
        len(records), missing_images, missing_labels,
    )
    return records


# =============================================================================
# FRACATLAS PARSER
# =============================================================================

def parse_fracatlas() -> List[ImageRecord]:
    """
    Parse FracAtlas — hand/wrist images only.

    hand == 1 -> wrist.
    No patient ID -> split assigned during two-group split with other wrist images.

    Returns
    -------
    List[ImageRecord] with split=None.
    """
    log.info("Parsing FracAtlas ...")

    if not FRACATLAS_CSV.exists():
        log.error("FracAtlas dataset.csv not found: %s", FRACATLAS_CSV)
        sys.exit(1)

    df = pd.read_csv(FRACATLAS_CSV)
    required = {"image_id", "hand", "fractured"}
    missing  = required - set(df.columns)
    if missing:
        log.error("FracAtlas CSV missing columns: %s", missing)
        sys.exit(1)

    image_index = build_file_index(
        [
            FRACATLAS_IMAGES_DIR / "Fractured",
            FRACATLAS_IMAGES_DIR / "Non_fractured",
        ],
        (".jpg", ".jpeg", ".png"),
    )
    label_index = build_file_index([FRACATLAS_LABELS_DIR], (".txt",))

    records:          List[ImageRecord] = []
    missing_images:   int = 0
    skipped_non_hand: int = 0

    with Progress(
        SpinnerColumn(),
        TextColumn("[green]FracAtlas[/green]"),
        BarColumn(), MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("", total=len(df))

        for _, row in df.iterrows():
            progress.advance(task)

            if int(row.get("hand", 0)) != 1:
                skipped_non_hand += 1
                continue

            image_id = str(row["image_id"]).strip()
            stem_key = Path(image_id).stem.lower()

            img_path = image_index.get(stem_key)
            if img_path is None:
                missing_images += 1
                continue

            lbl_path       = label_index.get(stem_key)
            annotations, _ = parse_label_file(lbl_path, FRACATLAS_CLASS_MAP)
            fractured      = int(row.get("fractured", 0))

            records.append(ImageRecord(
                image_path     = img_path,
                label_path     = lbl_path,
                patient_id     = f"frac_{stem_key}",
                age            = None,
                gender         = None,
                body_part      = "wrist",
                fractured      = fractured,
                dataset_source = "fracatlas",
                split          = None,      # included in two-group split
                annotations    = annotations,
            ))

    log.info(
        "FracAtlas: %d wrist records | %d non-hand skipped | %d missing images",
        len(records), skipped_non_hand, missing_images,
    )
    return records


# =============================================================================
# PEDIASHF PARSER
# =============================================================================

def _pediashf_patient_id(stem: str) -> str:
    """Extract numeric ID from PediaSHF filename. train_1000 -> '1000'."""
    parts = stem.rsplit("_", maxsplit=1)
    if len(parts) == 2 and parts[1].isdigit():
        return parts[1]
    return stem


def parse_pediashf() -> List[ImageRecord]:
    """
    Parse PediaSHF-DX — elbow images.

    01.train/ annotated    -> fractured or non-fractured based on label
    03.validation/ images  -> hard negatives (fractured=0, no label)

    All records split=None — two-group split applied later.

    Returns
    -------
    List[ImageRecord] with split=None.
    """
    log.info("Parsing PediaSHF-DX ...")

    for d in [PEDIASHF_TRAIN_IMGS, PEDIASHF_TRAIN_LBLS, PEDIASHF_VAL_IMGS]:
        if not d.exists():
            log.error("PediaSHF directory not found: %s", d)
            sys.exit(1)

    label_index = build_file_index([PEDIASHF_TRAIN_LBLS], (".txt",))
    records: List[ImageRecord] = []

    # Annotated training images
    train_imgs = [
        p for p in sorted(PEDIASHF_TRAIN_IMGS.rglob("*"))
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ]
    with Progress(
        SpinnerColumn(),
        TextColumn("[magenta]PediaSHF train[/magenta]"),
        BarColumn(), MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("", total=len(train_imgs))
        for img_path in train_imgs:
            progress.advance(task)
            stem_key              = img_path.stem.lower()
            patient_id            = _pediashf_patient_id(img_path.stem)
            lbl_path              = label_index.get(stem_key)
            annotations, has_frac = parse_label_file(lbl_path, PEDIASHF_CLASS_MAP)

            records.append(ImageRecord(
                image_path     = img_path,
                label_path     = lbl_path,
                patient_id     = f"pshf_{patient_id}",
                age            = None,
                gender         = None,
                body_part      = "elbow",
                fractured      = 1 if has_frac else 0,
                dataset_source = "pediashf",
                split          = None,
                annotations    = annotations,
            ))

    # Unannotated validation images -> hard negatives
    val_imgs = [
        p for p in sorted(PEDIASHF_VAL_IMGS.rglob("*"))
        if p.suffix.lower() in (".jpg", ".jpeg", ".png")
    ]
    with Progress(
        SpinnerColumn(),
        TextColumn("[magenta]PediaSHF hard-neg[/magenta]"),
        BarColumn(), MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("", total=len(val_imgs))
        for img_path in val_imgs:
            progress.advance(task)
            patient_id = _pediashf_patient_id(img_path.stem)

            records.append(ImageRecord(
                image_path     = img_path,
                label_path     = None,
                patient_id     = f"pshf_{patient_id}",
                age            = None,
                gender         = None,
                body_part      = "elbow",
                fractured      = 0,
                dataset_source = "pediashf",
                split          = None,      # included in two-group split
                annotations    = [],
            ))

    fractured_count = sum(1 for r in records if r.fractured == 1)
    negative_count  = sum(1 for r in records if r.fractured == 0)
    log.info(
        "PediaSHF: %d fractured | %d negatives",
        fractured_count, negative_count,
    )
    return records


# =============================================================================
# TWO-GROUP IMAGE-LEVEL SPLITTER
# =============================================================================

def assign_splits(records: List[ImageRecord]) -> List[ImageRecord]:
    """
    Assign train/val/test split to every ImageRecord.

    For each region independently:
        1. Separate all images into fractured and negative groups
        2. Split each group 70/15/15 at image level
        3. Merge -> guaranteed balanced splits

    Parameters
    ----------
    records : All ImageRecord objects from all parsers.

    Returns
    -------
    Same list with .split populated for every record.
    """
    log.info("Assigning two-group image-level splits ...")

    all_records = list(records)

    for region in ACTIVE_REGIONS:
        region_recs = [r for r in all_records if r.body_part == region]

        fractured_recs = [r for r in region_recs if r.fractured == 1]
        negative_recs  = [r for r in region_recs if r.fractured == 0]

        log.info(
            "%s: %d fractured | %d negative",
            region.upper(), len(fractured_recs), len(negative_recs),
        )

        for group, group_name in [
            (fractured_recs, "fractured"),
            (negative_recs,  "negative"),
        ]:
            if not group:
                continue

            indices = list(range(len(group)))
            n = len(indices)

            if n < 3:
                # Too small to split — all go to train
                for rec in group:
                    rec.split = "train"
                continue

            try:
                train_val_idx, test_idx = train_test_split(
                    indices,
                    test_size    = TEST_RATIO,
                    random_state = RANDOM_SEED,
                )
                val_size = VAL_RATIO / (TRAIN_RATIO + VAL_RATIO)
                train_idx, val_idx = train_test_split(
                    train_val_idx,
                    test_size    = val_size,
                    random_state = RANDOM_SEED,
                )
            except ValueError:
                # Fallback for very small groups
                train_idx = indices[:max(1, int(n * TRAIN_RATIO))]
                val_idx   = indices[len(train_idx):len(train_idx) + max(1, int(n * VAL_RATIO))]
                test_idx  = indices[len(train_idx) + len(val_idx):]

            for i in train_idx: group[i].split = "train"
            for i in val_idx:   group[i].split = "val"
            for i in test_idx:  group[i].split = "test"

            log.info(
                "  %s %s: %d train | %d val | %d test",
                region, group_name,
                len(train_idx), len(val_idx), len(test_idx),
            )

    # Catch any unassigned records (should not happen)
    unassigned = [r for r in all_records if r.split is None]
    if unassigned:
        log.warning("%d unassigned records -> defaulting to train", len(unassigned))
        for r in unassigned:
            r.split = "train"

    return all_records


# =============================================================================
# FILE WRITER
# =============================================================================

def _link_or_copy(src: Path, dst: Path, use_hardlink: bool) -> None:
    """Hard-link src to dst. Falls back to copy. Idempotent."""
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    if use_hardlink:
        try:
            os.link(src, dst)
            return
        except OSError:
            pass
    shutil.copy2(src, dst)


def _write_label(dst: Path, annotations: List[List[float]]) -> None:
    """Write YOLO label file. Empty list -> empty file (valid negative)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "w", encoding="utf-8") as fh:
        for ann in annotations:
            fh.write(
                f"{int(ann[0])} {ann[1]:.6f} {ann[2]:.6f} "
                f"{ann[3]:.6f} {ann[4]:.6f}\n"
            )


def write_processed(
    records:      List[ImageRecord],
    use_hardlink: bool = True,
    dry_run:      bool = False,
) -> Tuple[List[Dict], List[Dict], List[Dict]]:
    """
    Write all processed images and label files to data/processed/.

    Output:
        data/processed/{region}/images/{split}/{filename}
        data/processed/{region}/labels/{split}/{stem}.txt

    Returns
    -------
    (train_rows, val_rows, test_rows) — manifest row dicts.
    """
    log.info("Writing processed files%s ...", " [DRY RUN]" if dry_run else "")

    train_rows: List[Dict] = []
    val_rows:   List[Dict] = []
    test_rows:  List[Dict] = []

    with Progress(
        SpinnerColumn(),
        TextColumn("Writing"),
        BarColumn(), MofNCompleteColumn(),
        console=console,
    ) as progress:
        task = progress.add_task("", total=len(records))

        for rec in records:
            progress.advance(task)
            assert rec.split in ("train", "val", "test"), \
                f"Unassigned split: {rec.image_path}"

            img_dst = (
                DATA_PROC / rec.body_part / "images" / rec.split
                / (rec.image_path.stem + rec.image_path.suffix.lower())
            )
            lbl_dst = (
                DATA_PROC / rec.body_part / "labels" / rec.split
                / (rec.image_path.stem + ".txt")
            )

            if not dry_run:
                _link_or_copy(rec.image_path, img_dst, use_hardlink)
                _write_label(lbl_dst, rec.annotations)

            row = {
                "image_path":       str(img_dst),
                "label_path":       str(lbl_dst),
                "patient_id":       rec.patient_id,
                "age":              rec.age,
                "gender":           rec.gender,
                "body_part":        rec.body_part,
                "fractured":        rec.fractured,
                "dataset_source":   rec.dataset_source,
                "split":            rec.split,
                "annotation_count": len(rec.annotations),
            }

            if rec.split == "train":   train_rows.append(row)
            elif rec.split == "val":   val_rows.append(row)
            else:                      test_rows.append(row)

    log.info(
        "Processed: %d train | %d val | %d test%s",
        len(train_rows), len(val_rows), len(test_rows),
        " (dry run)" if dry_run else "",
    )
    return train_rows, val_rows, test_rows


# =============================================================================
# MANIFEST + YAML + PROVENANCE
# =============================================================================

def write_manifests(
    train_rows: List[Dict],
    val_rows:   List[Dict],
    test_rows:  List[Dict],
    dry_run:    bool = False,
) -> None:
    """Write data/splits/{train,val,test}_manifest.csv."""
    DATA_SPLITS.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("train", train_rows),
        ("val",   val_rows),
        ("test",  test_rows),
    ]:
        out = DATA_SPLITS / f"{name}_manifest.csv"
        if dry_run:
            log.info("[DRY RUN] Would write %d rows -> %s", len(rows), out.name)
            continue
        pd.DataFrame(rows).to_csv(out, index=False)
        log.info("Manifest: %s (%d rows)", out.name, len(rows))


def write_dataset_yamls(dry_run: bool = False) -> None:
    """Write YOLO dataset.yaml for each active region."""
    for region in ACTIVE_REGIONS:
        lines = [
            f"# Auto-generated by prepare_dataset.py — {region}",
            f"path:  {DATA_PROC / region}",
            "train: images/train",
            "val:   images/val",
            "test:  images/test",
            "",
            f"nc: {len(UNIFIED_CLASSES)}",
            "names:",
        ] + [f"  {k}: {v}" for k, v in UNIFIED_CLASSES.items()]

        out = DATA_PROC / region / "dataset.yaml"
        if dry_run:
            log.info("[DRY RUN] Would write %s", out)
            continue
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        log.info("YAML: %s", out)


def write_provenance(
    records: List[ImageRecord],
    dry_run: bool = False,
) -> None:
    """Write data/splits/provenance.json — audit trail."""
    provenance = {
        "script":           "scripts/prepare_dataset.py",
        "random_seed":      RANDOM_SEED,
        "split_ratios":     {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "split_strategy":   "image-level two-group (fractured / negative) per region",
        "active_regions":   ACTIVE_REGIONS,
        "forearm_dropped":  True,
        "forearm_reason":   "Only 119 fracture annotations — insufficient for separate model",
        "model_wrist":      "YOLOv11-Seg fine-tuned from COCO pretrained weights",
        "model_elbow":      "YOLOv11-Seg fine-tuned from PediaSHF authors weights",
        "unified_classes":  UNIFIED_CLASSES,
        "stripped_classes": list(STRIP_CLASSES),
        "total_records":    len(records),
        "per_dataset": {
            ds: sum(1 for r in records if r.dataset_source == ds)
            for ds in ["grazpedwri", "fracatlas", "pediashf"]
        },
        "per_body_part": {
            bp: sum(1 for r in records if r.body_part == bp)
            for bp in ACTIVE_REGIONS
        },
        "per_split": {
            sp: sum(1 for r in records if r.split == sp)
            for sp in ["train", "val", "test"]
        },
    }
    out = DATA_SPLITS / "provenance.json"
    if dry_run:
        log.info("[DRY RUN] Would write %s", out)
        return
    DATA_SPLITS.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(provenance, indent=2), encoding="utf-8")
    log.info("Provenance: %s", out.name)


# =============================================================================
# STATISTICS PRINTER
# =============================================================================

def print_statistics(
    train_rows: List[Dict],
    val_rows:   List[Dict],
    test_rows:  List[Dict],
) -> None:
    """Print per-region per-split statistics as Rich tables."""
    df = pd.DataFrame(train_rows + val_rows + test_rows)
    if df.empty:
        return

    console.print()
    console.print(Panel("[bold green]DATASET STATISTICS[/bold green]", expand=False))

    for region in ACTIVE_REGIONS:
        rdf = df[df["body_part"] == region]
        if rdf.empty:
            continue

        table = Table(
            title=f"[cyan]{region.upper()}[/cyan]",
            show_header=True,
            header_style="bold",
        )
        table.add_column("Split",     style="bold", min_width=8)
        table.add_column("Images",    justify="right")
        table.add_column("Fractured", justify="right")
        table.add_column("Frac %",    justify="right")
        table.add_column("Sources")

        for split in ["train", "val", "test"]:
            sdf = rdf[rdf["split"] == split]
            if sdf.empty:
                table.add_row(split, "0", "0", "—", "—")
                continue
            n_frac  = int(sdf["fractured"].sum())
            pct     = 100.0 * n_frac / len(sdf)
            sources = ", ".join(sorted(sdf["dataset_source"].unique()))
            table.add_row(
                split, str(len(sdf)), str(n_frac), f"{pct:.1f}%", sources
            )

        n_total = len(rdf)
        n_frac  = int(rdf["fractured"].sum())
        pct     = 100.0 * n_frac / n_total if n_total else 0
        table.add_row(
            "[bold]TOTAL[/bold]",
            f"[bold]{n_total}[/bold]",
            f"[bold]{n_frac}[/bold]",
            f"[bold]{pct:.1f}%[/bold]",
            "",
        )
        console.print(table)
        console.print()


# =============================================================================
# INTEGRITY AUDIT
# =============================================================================

def run_audit() -> bool:
    """Verify all raw dataset paths exist. Returns True if all pass."""
    console.print(Panel("[bold yellow]INTEGRITY AUDIT[/bold yellow]", expand=False))
    passed = True

    checks = [
        (GRAZ_CSV,             "GRAZPEDWRI dataset.csv"),
        (GRAZ_LABELS_DIR,      "GRAZPEDWRI labels dir"),
        (FRACATLAS_CSV,        "FracAtlas dataset.csv"),
        (FRACATLAS_LABELS_DIR, "FracAtlas labels dir"),
        (PEDIASHF_TRAIN_IMGS,  "PediaSHF 01.train/"),
        (PEDIASHF_TRAIN_LBLS,  "PediaSHF 02.train_txt/"),
        (PEDIASHF_VAL_IMGS,    "PediaSHF 03.validation/"),
    ]
    for path, name in checks:
        if not path.exists():
            log.error("MISSING: %-35s %s", name, path)
            passed = False
        else:
            log.info("OK:      %s", name)

    for part in GRAZ_IMAGE_PARTS:
        if not part.exists():
            log.error("MISSING image part: %s", part.name)
            passed = False
        else:
            log.info("OK:      %s", part.name)

    return passed


# =============================================================================
# ENTRY POINT
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Prepare fracture detection datasets for YOLOv11-Seg training.",
    )
    p.add_argument("--dry-run",     action="store_true",
                   help="Parse and validate. Do NOT write any files.")
    p.add_argument("--audit-only",  action="store_true",
                   help="Run integrity audit only, then exit.")
    p.add_argument("--force",       action="store_true",
                   help="Overwrite existing data/processed/ directory.")
    p.add_argument("--no-hardlink", action="store_true",
                   help="Copy files instead of hard-linking.")
    return p.parse_args()


def _guard_output_dir(force: bool) -> None:
    """Abort if data/processed/ non-empty and --force not set."""
    if DATA_PROC.exists() and any(DATA_PROC.iterdir()):
        if not force:
            console.print(
                "[red]data/processed/ already exists and is not empty.[/red]\n"
                "Use [bold]--force[/bold] to overwrite or delete manually.\n"
                "Use [bold]--dry-run[/bold] to inspect without writing."
            )
            sys.exit(1)
        log.warning("--force: removing existing data/processed/")
        shutil.rmtree(DATA_PROC)


def main() -> None:
    args = parse_args()

    console.print(Panel(
        "[bold cyan]FRACTURE DETECTION — DATA PREPARATION[/bold cyan]\n"
        f"Project root: {PROJECT_ROOT}\n"
        f"Active regions: {', '.join(ACTIVE_REGIONS)}",
        expand=False,
    ))

    if not run_audit():
        console.print("[red]Audit failed — fix missing paths.[/red]")
        sys.exit(1)

    if args.audit_only:
        console.print("[green]Audit passed. Exiting (--audit-only).[/green]")
        sys.exit(0)

    if not args.dry_run:
        _guard_output_dir(args.force)

    # Parse
    graz_records      = parse_grazpedwri()
    fracatlas_records = parse_fracatlas()
    pediashf_records  = parse_pediashf()

    all_records = graz_records + fracatlas_records + pediashf_records
    log.info(
        "Total: %d records (GRAZ: %d | FracAtlas: %d | PediaSHF: %d)",
        len(all_records), len(graz_records),
        len(fracatlas_records), len(pediashf_records),
    )

    # Split
    all_records = assign_splits(all_records)

    # Write
    train_rows, val_rows, test_rows = write_processed(
        all_records,
        use_hardlink = not args.no_hardlink,
        dry_run      = args.dry_run,
    )

    write_manifests(train_rows, val_rows, test_rows, dry_run=args.dry_run)
    write_dataset_yamls(dry_run=args.dry_run)
    write_provenance(all_records, dry_run=args.dry_run)
    print_statistics(train_rows, val_rows, test_rows)

    console.print(Panel("[bold green]DONE[/bold green]", expand=False))


if __name__ == "__main__":
    main()