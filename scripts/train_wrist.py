"""
train_wrist.py
==============
Pediatric Wrist Fracture Detection — YOLOv11s-Det Training

WHAT THIS SCRIPT DOES
---------------------
Fine-tunes YOLOv11s-Det from COCO pretrained weights on the
processed wrist dataset (GRAZPEDWRI + FracAtlas hand subset).

Single class: fracture (nc=1)
All GRAZPEDWRI annotation classes remapped to fracture.
See prepare_dataset.py for full remapping rationale.

STARTING WEIGHTS
----------------
model_registry/wrist/pediatric/yolo11s.pt
(official YOLOv11s-Det COCO pretrained — downloaded by prepare_dataset.py)

OUTPUT
------
model_registry/wrist/pediatric/wrist_ped_v1.pt  ← best checkpoint
runs/wrist/                                       ← training logs
mlruns/                                           ← MLflow experiment

USAGE
-----
    uv run python scripts/train_wrist.py
    uv run python scripts/train_wrist.py --epochs 50
    uv run python scripts/train_wrist.py --batch 4
    uv run python scripts/train_wrist.py --resume
    uv run python scripts/train_wrist.py --dry-run

HARDWARE
--------
RTX 4070 | 11.6GB VRAM | FP16 | batch=8 | imgsz=1024
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from pathlib import Path
from datetime import datetime

# =============================================================================
# LOGGING
# =============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("train_wrist")

# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT   = Path(__file__).resolve().parent.parent
DATA_PROC      = PROJECT_ROOT / "data" / "processed"
MODEL_REGISTRY = PROJECT_ROOT / "model_registry" / "wrist" / "pediatric"
RUNS_DIR       = PROJECT_ROOT / "runs" / "wrist"

DATASET_YAML   = DATA_PROC / "wrist" / "dataset.yaml"
PRETRAINED     = MODEL_REGISTRY / "yolo11s.pt"
OUTPUT_WEIGHTS = MODEL_REGISTRY / "wrist_ped_v1.pt"

# =============================================================================
# TRAINING CONFIGURATION
# =============================================================================

# Safe defaults for RTX 4070 11.6GB VRAM in FP16
DEFAULT_CONFIG = {
    # Data
    "data":         str(DATASET_YAML),
    "imgsz":        1024,        # 1024 is safe for FP16 batch=8 on 11.6GB
                                # increase to 1024 only if VRAM allows after monitoring

    # Training
    "epochs":       100,
    "batch":        8,          # FP16 safe batch for 11.6GB
    "workers":      4,          # matches RAM budget
    "patience":     15,         # early stopping

    # Optimiser
    "optimizer":    "AdamW",
    "lr0":          0.001,      # initial learning rate
    "lrf":          0.01,       # final lr = lr0 * lrf
    "momentum":     0.937,
    "weight_decay": 0.0005,
    "warmup_epochs":3,

    # Precision — medical grade, no exceptions
    "amp":          True,       # FP16 mixed precision — stable on RTX 4070

    # Augmentation — medical-safe only
    "fliplr":       0.5,        # horizontal flip (left/right wrist symmetry)
    "degrees":      15.0,       # rotation limit
    "translate":    0.1,        # translation
    "scale":        0.1,        # scale variation
    "shear":        0.0,        # no shear — destroys bone geometry
    "perspective":  0.0,        # no perspective — destroys bone geometry
    "flipud":       0.0,        # NO vertical flip — destroys anatomy
    "mosaic":       0.0,        # NO mosaic — mixing X-rays destroys context
    "mixup":        0.0,        # NO mixup — nonsensical for X-rays
    "copy_paste":   0.0,        # NO copy-paste — invalid for medical images
    "hsv_h":        0.0,        # NO hue — X-rays are grayscale
    "hsv_s":        0.0,        # NO saturation
    "hsv_v":        0.2,        # slight brightness variation (scanner variation)
    "erasing":      0.0,        # NO random erasing

    # Output
    "project":      str(RUNS_DIR),
    "name":         "wrist_v1",
    "save":         True,
    "save_period":  10,         # save checkpoint every 10 epochs
    "exist_ok":     True,

    # Validation
    "val":          True,
    "plots":        True,

    # Task
    "task":         "detect",
    "device":       0,          # GPU 0
    "verbose":      True,
}


# =============================================================================
# ARGUMENT PARSER
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train YOLOv11s-Det wrist fracture detector.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--epochs",  type=int,   default=DEFAULT_CONFIG["epochs"],
                   help="Number of training epochs.")
    p.add_argument("--batch",   type=int,   default=DEFAULT_CONFIG["batch"],
                   help="Batch size. Reduce to 4 if VRAM OOM.")
    p.add_argument("--imgsz",   type=int,   default=DEFAULT_CONFIG["imgsz"],
                   help="Image size. 640 safe, 1024 possible but tight.")
    p.add_argument("--resume",  action="store_true",
                   help="Resume training from last checkpoint.")
    p.add_argument("--dry-run", action="store_true",
                   help="Validate setup without starting training.")
    p.add_argument("--lr",      type=float, default=DEFAULT_CONFIG["lr0"],
                   help="Initial learning rate.")
    return p.parse_args()


# =============================================================================
# PRE-FLIGHT CHECKS
# =============================================================================

def preflight_checks() -> bool:
    """
    Verify everything is in place before training starts.
    Returns True if all checks pass.
    """
    passed = True

    log.info("Running pre-flight checks ...")

    # Dataset
    if not DATASET_YAML.exists():
        log.error("Dataset YAML not found: %s", DATASET_YAML)
        log.error("Run: uv run python scripts/prepare_dataset.py --force")
        passed = False
    else:
        log.info("OK: dataset.yaml found")

    # Verify train/val/test image folders exist and are non-empty
    for split in ["train", "val", "test"]:
        img_dir = DATA_PROC / "wrist" / "images" / split
        lbl_dir = DATA_PROC / "wrist" / "labels" / split
        if not img_dir.exists() or not any(img_dir.iterdir()):
            log.error("Empty or missing: %s", img_dir)
            passed = False
        else:
            n = sum(1 for _ in img_dir.iterdir())
            log.info("OK: wrist/%s — %d images", split, n)
        if not lbl_dir.exists():
            log.error("Missing labels dir: %s", lbl_dir)
            passed = False

    # Pretrained weights
    if not PRETRAINED.exists():
        log.error("Pretrained weights not found: %s", PRETRAINED)
        log.error(
            "Run: uv run python -c \"from ultralytics import YOLO; "
            "YOLO('yolo11s.pt')\" then move to model_registry/"
        )
        passed = False
    else:
        size_mb = PRETRAINED.stat().st_size / 1024**2
        log.info("OK: pretrained weights %.1fMB", size_mb)

    # GPU
    try:
        import torch
        if not torch.cuda.is_available():
            log.error("CUDA not available — training will be extremely slow on CPU")
            passed = False
        else:
            vram = torch.cuda.get_device_properties(0).total_memory / 1024**3
            log.info("OK: GPU %s — %.1fGB VRAM",
                     torch.cuda.get_device_name(0), vram)
            if vram < 8.0:
                log.warning("Low VRAM (%.1fGB) — reduce batch size to 4", vram)
    except ImportError:
        log.error("PyTorch not installed")
        passed = False

    # Output directory
    MODEL_REGISTRY.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    log.info("OK: output directories ready")

    return passed


# =============================================================================
# MLFLOW LOGGING
# =============================================================================

def setup_mlflow(config: dict) -> str:
    """
    Initialise MLflow experiment and start a run.

    Returns
    -------
    MLflow run ID string.
    """
    try:
        import mlflow
        mlflow.set_tracking_uri(str(PROJECT_ROOT / "mlruns"))
        mlflow.set_experiment("wrist_fracture_detection")
        run = mlflow.start_run(
            run_name=f"wrist_v1_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        mlflow.log_params({
            "model":          "yolo11s",
            "region":         "wrist",
            "nc":             1,
            "imgsz":          config["imgsz"],
            "batch":          config["batch"],
            "epochs":         config["epochs"],
            "lr0":            config["lr0"],
            "optimizer":      config["optimizer"],
            "amp":            config["amp"],
            "pretrained":     str(PRETRAINED.name),
            "dataset":        "grazpedwri+fracatlas_hand",
            "class_remapping":"all_graz_classes_to_fracture",
        })
        log.info("MLflow run started: %s", run.info.run_id)
        return run.info.run_id
    except ImportError:
        log.warning("MLflow not installed — skipping experiment tracking")
        return "no_mlflow"


def log_results_to_mlflow(results) -> None:
    """Log final training metrics to MLflow."""
    try:
        import mlflow
        if results is None:
            return
        # ultralytics results object has .results_dict
        metrics = results.results_dict if hasattr(results, "results_dict") else {}
        for key, value in metrics.items():
            try:
                mlflow.log_metric(key.replace("(", "").replace(")", ""), float(value))
            except (TypeError, ValueError):
                pass
        mlflow.end_run()
        log.info("MLflow run completed")
    except ImportError:
        pass


# =============================================================================
# TRAINING
# =============================================================================

def train(args: argparse.Namespace) -> None:
    """Main training function."""
    from ultralytics import YOLO

    # Build config from defaults + args
    config = DEFAULT_CONFIG.copy()
    config["epochs"] = args.epochs
    config["batch"]  = args.batch
    config["imgsz"]  = args.imgsz
    config["lr0"]    = args.lr

    log.info("=" * 60)
    log.info("WRIST FRACTURE DETECTOR — TRAINING")
    log.info("Model:    YOLOv11s-Det")
    log.info("Weights:  %s", PRETRAINED.name)
    log.info("Dataset:  %s", DATASET_YAML)
    log.info("Epochs:   %d", config["epochs"])
    log.info("Batch:    %d", config["batch"])
    log.info("ImgSz:    %d", config["imgsz"])
    log.info("AMP:      %s (FP16 mixed precision)", config["amp"])
    log.info("=" * 60)

    if args.dry_run:
        log.info("DRY RUN — setup verified, training not started.")
        return

    # Start MLflow
    run_id = setup_mlflow(config)

    # Load model
    if args.resume:
        # Look for last checkpoint in runs directory
        last_ckpt = RUNS_DIR / "wrist_v1" / "weights" / "last.pt"
        if not last_ckpt.exists():
            log.error("No checkpoint to resume from: %s", last_ckpt)
            sys.exit(1)
        log.info("Resuming from: %s", last_ckpt)
        model = YOLO(str(last_ckpt))
    else:
        log.info("Loading pretrained weights: %s", PRETRAINED)
        model = YOLO(str(PRETRAINED))

    # Train
    log.info("Starting training ...")
    try:
        results = model.train(
            data         = config["data"],
            imgsz        = config["imgsz"],
            epochs       = config["epochs"],
            batch        = config["batch"],
            workers      = config["workers"],
            patience     = config["patience"],
            optimizer    = config["optimizer"],
            lr0          = config["lr0"],
            lrf          = config["lrf"],
            momentum     = config["momentum"],
            weight_decay = config["weight_decay"],
            warmup_epochs= config["warmup_epochs"],
            amp          = config["amp"],
            fliplr       = config["fliplr"],
            degrees      = config["degrees"],
            translate    = config["translate"],
            scale        = config["scale"],
            shear        = config["shear"],
            perspective  = config["perspective"],
            flipud       = config["flipud"],
            mosaic       = config["mosaic"],
            mixup        = config["mixup"],
            copy_paste   = config["copy_paste"],
            hsv_h        = config["hsv_h"],
            hsv_s        = config["hsv_s"],
            hsv_v        = config["hsv_v"],
            erasing      = config["erasing"],
            project      = config["project"],
            name         = config["name"],
            save         = config["save"],
            save_period  = config["save_period"],
            exist_ok     = config["exist_ok"],
            val          = config["val"],
            plots        = config["plots"],
            device       = config["device"],
            verbose      = config["verbose"],
        )
    except Exception as exc:
        log.error("Training failed: %s", exc)
        try:
            import mlflow
            mlflow.end_run(status="FAILED")
        except ImportError:
            pass
        raise

    # Copy best weights to model registry
    best_ckpt = RUNS_DIR / "wrist_v1" / "weights" / "best.pt"
    if best_ckpt.exists():
        shutil.copy2(best_ckpt, OUTPUT_WEIGHTS)
        size_mb = OUTPUT_WEIGHTS.stat().st_size / 1024**2
        log.info("Best weights saved: %s (%.1fMB)", OUTPUT_WEIGHTS, size_mb)
    else:
        log.warning("best.pt not found at %s", best_ckpt)

    # Log results to MLflow
    log_results_to_mlflow(results)

    log.info("=" * 60)
    log.info("TRAINING COMPLETE")
    log.info("Best weights: %s", OUTPUT_WEIGHTS)
    log.info("Run logs:     %s", RUNS_DIR / 'wrist_v1')
    log.info("MLflow run:   %s", run_id)
    log.info("=" * 60)


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    args = parse_args()

    if not preflight_checks():
        log.error("Pre-flight checks failed — fix errors above before training.")
        sys.exit(1)

    train(args)


if __name__ == "__main__":
    main()