"""
prepare_dataset.py
==================
Pediatric Fracture Detection System — Sprint 1: Data Foundation

PURPOSE
-------
Reads GRAZPEDWRI-DX, FracAtlas, and PediaSHF-DX raw datasets,
normalises all YOLO labels to a unified single-class schema,
splits images into balanced train/val/test sets, hard-links
images and writes label files into data/processed/, and writes
manifest CSVs + YOLO dataset.yaml files into data/splits/.

CLASS REMAPPING DECISIONS (data-driven)
----------------------------------------
GRAZPEDWRI originally has 8 annotation classes (0-7) plus text (8).
Investigation showed only 135 of 9,480 fractured images have a
class 0 (fracture line) annotation. The remaining 9,345 are annotated
with indirect fracture signs: soft_tissue (3), periosteal_reaction (1),
vascular (6), metal (5), etc.

Decision: remap ALL GRAZPEDWRI classes 0-7 → class 0 (fracture).
Rationale: every annotation exists because of a fracture. Radiologists
drew those boxes specifically to indicate fracture-related findings.
Remapping gives 24,270 bounding boxes vs 445 — 54x more training signal.

FracAtlas: class 0 = fracture only — no remapping needed.
PediaSHF:  class 0 = fracture only — no remapping needed.
Text (class 8 in GRAZPEDWRI): stripped always — burned-in film annotation.

FINAL SCHEMA: nc=1, class 0 = fracture (both wrist and elbow models)

SPLIT STRATEGY
--------------
For each region (wrist, elbow) independently:
    1. Collect images WITH any annotation  → split 70/15/15
    2. Collect images WITHOUT annotations  → split 70/15/15
    3. Merge → guaranteed balanced train/val/test

Image-level split. No patient grouping.

REGIONS
-------
WRIST : GRAZPEDWRI 20,327 + FracAtlas hand 1,538
ELBOW : PediaSHF 2,015 annotated + 8,310 hard negatives
FOREARM: DROPPED (Phase 2 — needs radiologist annotation of PediURF)

USAGE
-----
    uv run python scripts/prepare_dataset.py
    uv run python scripts/prepare_dataset.py --dry-run
    uv run python scripts/prepare_dataset.py --audit-only
    uv run python scripts/prepare_dataset.py --force
    uv run python scripts/prepare_dataset.py --no-hardlink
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
# CLASS SCHEMA
# nc=1 for both models — everything is class 0 (fracture)
# =============================================================================

NC = 1
CLASS_NAMES = {0: "fracture"}

# GRAZPEDWRI raw classes 0-7 all remap to 0 (fracture)
# Class 8 (text) is stripped entirely
GRAZ_REMAP: Dict[int, Optional[int]] = {
    0: 0,   # fracture            → fracture
    1: 0,   # periosteal_reaction → fracture (indirect sign)
    2: 0,   # bone_anomaly        → fracture (indirect sign)
    3: 0,   # soft_tissue         → fracture (indirect sign)
    4: 0,   # foreign_body        → fracture (indirect sign)
    5: 0,   # metal               → fracture (indirect sign)
    6: 0,   # vascular            → fracture (indirect sign)
    7: None, # no_finding          → STRIP (not a fracture sign)
    8: None, # text               → STRIP (burned-in film annotation)
}

# FracAtlas and PediaSHF already use class 0 = fracture
FRACATLAS_REMAP: Dict[int, Optional[int]] = {0: 0}
PEDIASHF_REMAP:  Dict[int, Optional[int]] = {0: 0}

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
    label_path     : Absolute path to source YOLO label. None = hard negative.
    patient_id     : Dataset-prefixed identifier (informational only).
    age            : Patient age. None if unavailable.
    gender         : 'M' or 'F'. None if unavailable.
    body_part      : 'wrist' | 'elbow'
    has_annotation : True if any valid annotation after remapping.
    dataset_source : 'grazpedwri' | 'fracatlas' | 'pediashf'
    split          : 'train' | 'val' | 'test'. None until assigned.
    annotations    : List of [0, cx, cy, w, h] — all class 0.
    """
    image_path:     Path
    label_path:     Optional[Path]
    patient_id:     str
    age:            Optional[float]
    gender:         Optional[str]
    body_part:      str
    has_annotation: bool
    dataset_source: str
    split:          Optional[str]     = None
    annotations:    List[List[float]] = field(default_factory=list)


# =============================================================================
# LABEL PARSER
# =============================================================================

def parse_label_file(
    label_path: Optional[Path],
    remap:      Dict[int, Optional[int]],
) -> Tuple[List[List[float]], bool]:
    """
    Parse a YOLO .txt label file and remap all classes.

    Parameters
    ----------
    label_path : Path to .txt file. None or missing -> empty result.
    remap      : {raw_class_id: output_class_id or None to strip}

    Returns
    -------
    annotations  : List of [output_class_id, cx, cy, w, h].
    has_annotation : True if any annotation survived remapping.
    """
    annotations:    List[List[float]] = []
    has_annotation: bool = False

    if label_path is None or not label_path.exists():
        return annotations, has_annotation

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

            # Apply remap — None means strip this annotation
            out_id = remap.get(raw_id)
            if out_id is None:
                continue

            annotations.append([float(out_id), cx, cy, w, h])
            has_annotation = True

    return annotations, has_annotation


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

    All images → body_part='wrist' (forearm merged in).
    All annotation classes 0-7 → class 0 (fracture).
    Class 8 (text) stripped.

    Returns
    -------
    List[ImageRecord] with split=None.
    """
    log.info("Parsing GRAZPEDWRI-DX ...")

    if not GRAZ_CSV.exists():
        log.error("GRAZPEDWRI dataset.csv not found: %s", GRAZ_CSV)
        sys.exit(1)

    df = pd.read_csv(GRAZ_CSV)
    required = {"filestem", "patient_id", "gender", "age"}
    missing  = required - set(df.columns)
    if missing:
        log.error("GRAZPEDWRI CSV missing columns: %s", missing)
        sys.exit(1)

    image_index = build_file_index(GRAZ_IMAGE_PARTS, (".png", ".jpg", ".jpeg"))
    label_index = build_file_index([GRAZ_LABELS_DIR], (".txt",))

    records:        List[ImageRecord] = []
    missing_images: int = 0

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
            annotations, has_annotation = parse_label_file(lbl_path, GRAZ_REMAP)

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
                has_annotation = has_annotation,
                dataset_source = "grazpedwri",
                annotations    = annotations,
            ))

    log.info(
        "GRAZPEDWRI: %d records | %d with annotations | %d missing images",
        len(records),
        sum(1 for r in records if r.has_annotation),
        missing_images,
    )
    return records


# =============================================================================
# FRACATLAS PARSER
# =============================================================================

def parse_fracatlas() -> List[ImageRecord]:
    """
    Parse FracAtlas — hand/wrist images only.
    Class 0 = fracture — no remapping needed.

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

            lbl_path               = label_index.get(stem_key)
            annotations, has_ann   = parse_label_file(lbl_path, FRACATLAS_REMAP)

            records.append(ImageRecord(
                image_path     = img_path,
                label_path     = lbl_path,
                patient_id     = f"frac_{stem_key}",
                age            = None,
                gender         = None,
                body_part      = "wrist",
                has_annotation = has_ann,
                dataset_source = "fracatlas",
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

    01.train/ annotated    → fractured or negative based on label content
    03.validation/ images  → hard negatives (no labels)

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
            stem_key   = img_path.stem.lower()
            patient_id = _pediashf_patient_id(img_path.stem)
            lbl_path   = label_index.get(stem_key)
            annotations, has_ann = parse_label_file(lbl_path, PEDIASHF_REMAP)

            records.append(ImageRecord(
                image_path     = img_path,
                label_path     = lbl_path,
                patient_id     = f"pshf_{patient_id}",
                age            = None,
                gender         = None,
                body_part      = "elbow",
                has_annotation = has_ann,
                dataset_source = "pediashf",
                annotations    = annotations,
            ))

    # Unannotated validation images → hard negatives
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
                has_annotation = False,
                dataset_source = "pediashf",
                annotations    = [],
            ))

    annotated = sum(1 for r in records if r.has_annotation)
    negative  = sum(1 for r in records if not r.has_annotation)
    log.info("PediaSHF: %d annotated | %d negatives", annotated, negative)
    return records


# =============================================================================
# TWO-GROUP IMAGE-LEVEL SPLITTER
# =============================================================================

def assign_splits(records: List[ImageRecord]) -> List[ImageRecord]:
    """
    Assign train/val/test split to every ImageRecord.

    For each region independently:
        1. Images WITH annotations  → split 70/15/15
        2. Images WITHOUT annotations → split 70/15/15
        3. Merge → guaranteed balanced splits

    Split is based on has_annotation — the real signal of whether
    a detection model can learn from this image.

    Parameters
    ----------
    records : All ImageRecord objects from all parsers.

    Returns
    -------
    Same list with .split populated for every record.
    """
    log.info("Assigning two-group image-level splits ...")

    for region in ACTIVE_REGIONS:
        region_recs    = [r for r in records if r.body_part == region]
        annotated_recs = [r for r in region_recs if r.has_annotation]
        negative_recs  = [r for r in region_recs if not r.has_annotation]

        log.info(
            "%s: %d annotated | %d negative",
            region.upper(), len(annotated_recs), len(negative_recs),
        )

        for group, group_name in [
            (annotated_recs, "annotated"),
            (negative_recs,  "negative"),
        ]:
            if not group:
                continue

            indices = list(range(len(group)))
            n = len(indices)

            if n < 3:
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

    unassigned = [r for r in records if r.split is None]
    if unassigned:
        log.warning("%d unassigned records → train", len(unassigned))
        for r in unassigned:
            r.split = "train"

    return records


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
    """Write YOLO label file. Empty list → empty file (valid negative)."""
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
                "has_annotation":   rec.has_annotation,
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
    """
    Write YOLO dataset.yaml for each active region.
    nc=1 for both — single class (fracture) detection.
    """
    for region in ACTIVE_REGIONS:
        lines = [
            f"# Auto-generated by prepare_dataset.py — {region}",
            f"# nc=1: all annotations remapped to class 0 (fracture)",
            f"path:  {DATA_PROC / region}",
            "train: images/train",
            "val:   images/val",
            "test:  images/test",
            "",
            f"nc: {NC}",
            "names:",
            f"  0: fracture",
        ]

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
        "split_strategy":   "image-level two-group (annotated / negative) per region",
        "active_regions":   ACTIVE_REGIONS,
        "nc":               NC,
        "class_schema":     CLASS_NAMES,
        "graz_remapping":   "all classes 0-7 → 0 (fracture), class 8 stripped",
        "remapping_reason": (
            "GRAZPEDWRI investigation: only 135/9480 fractured images have "
            "class 0 box. All 8 classes are fracture-related findings. "
            "Remapping gives 24,270 boxes vs 445 — 54x more training signal."
        ),
        "forearm_dropped":  True,
        "forearm_reason":   "Only 119 fracture annotations — insufficient for separate model",
        "model_wrist":      "YOLOv11n-Seg fine-tuned from COCO pretrained weights",
        "model_elbow":      "YOLOv11n-Seg fine-tuned from PediaSHF authors weights",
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
        "annotated_per_split": {
            sp: sum(1 for r in records if r.split == sp and r.has_annotation)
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
            show_header=True, header_style="bold",
        )
        table.add_column("Split",      style="bold", min_width=8)
        table.add_column("Images",     justify="right")
        table.add_column("Annotated",  justify="right")
        table.add_column("Ann %",      justify="right")
        table.add_column("Ann boxes",  justify="right")
        table.add_column("Sources")

        for split in ["train", "val", "test"]:
            sdf = rdf[rdf["split"] == split]
            if sdf.empty:
                table.add_row(split, "0", "0", "—", "—", "—")
                continue
            n_ann   = int(sdf["has_annotation"].sum())
            pct     = 100.0 * n_ann / len(sdf)
            n_boxes = int(sdf["annotation_count"].sum())
            sources = ", ".join(sorted(sdf["dataset_source"].unique()))
            table.add_row(
                split, str(len(sdf)), str(n_ann),
                f"{pct:.1f}%", str(n_boxes), sources
            )

        n_total = len(rdf)
        n_ann   = int(rdf["has_annotation"].sum())
        pct     = 100.0 * n_ann / n_total if n_total else 0
        n_boxes = int(rdf["annotation_count"].sum())
        table.add_row(
            "[bold]TOTAL[/bold]",
            f"[bold]{n_total}[/bold]",
            f"[bold]{n_ann}[/bold]",
            f"[bold]{pct:.1f}%[/bold]",
            f"[bold]{n_boxes}[/bold]",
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
        f"Active regions: {', '.join(ACTIVE_REGIONS)}\n"
        f"Class schema: nc={NC} (all annotations → class 0 fracture)",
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