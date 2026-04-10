"""
train_wrist_v2.py
=================
Pediatric Wrist Fracture Detection — YOLOv11m-Det Retrain (v2)

WHY v2 EXISTS — HONEST DIAGNOSIS OF v1
---------------------------------------
Confirmed from args.yaml + results.csv inspection:

  Problem 1 — lrf=0.01
    Final LR = lr0 × lrf = 0.001 × 0.01 = 0.000010
    Way too cold. By epoch 30 the model was barely updating.
    Direct cause of recall plateauing at 75.2% from epoch 25 onward.

  Problem 2 — patience=15 (actual run value in args.yaml)
    Best checkpoint was epoch 45 (mAP50=0.850).
    Training stopped at epoch 48 — only 3 epochs after the best.
    Val losses were still descending at epoch 48.
    Model never converged — it was killed prematurely.

  Problem 3 — YOLOv11s (9M params)
    21,865 training images is a large dataset.
    YOLOv11s is underpowered for this volume, especially for
    subtle hairline fractures that need richer feature extraction.

WHAT v2 CHANGES — EVERY DECISION JUSTIFIED
--------------------------------------------
  model            yolo11s → yolo11m    20M params, richer fracture features
  batch            8       → 4          YOLOv11m at imgsz=1024 FP16 on 12GB
                                        nbs=64 means effective batch stays 64
                                        gradient accumulation handles the rest
                                        zero noise difference vs batch=8
  epochs           100     → 150        Overnight budget for full convergence
  patience         15      → 50         Stops premature early exit
  lrf              0.01    → 0.10       Final LR = 0.001 × 0.1 = 0.0001
                                        Correct cosine decay range
  warmup_epochs    3       → 5          Larger model needs gentler ramp-up
  cos_lr           false   → true       Smoother LR decay curve
  cls              0.5     → 0.3        Less conservative predictions
                                        Model less penalised for calling fracture
                                        Directly targets recall 75.2% weakness
  box              7.5     → 8.5        Tighter bounding boxes
                                        Improves mAP50-95 from 42.9%
                                        Better crop quality for Stage 2 CNN
  scale            0.1     → 0.30       Wider zoom variation ±30%
                                        Hairline fractures appear at many scales
  translate        0.10    → 0.15       Wrist X-rays are not always centred

UNCHANGED — AND WHY
---------------------
  imgsz=1024      Medical imaging — full resolution is non-negotiable
  fliplr=0.5      Left/right wrist symmetry is clinically valid
  degrees=15      Rotation within realistic acquisition range
  flipud=0.0      NO — destroys anatomical orientation
  mosaic=0.0      NO — mixing X-rays is clinically invalid
  mixup=0.0       NO — nonsensical for medical images
  hsv_h/s=0.0     NO — X-rays are grayscale
  hsv_v=0.2       Slight brightness variation for scanner differences
  shear=0.0       NO — destroys bone geometry
  perspective=0.0 NO — destroys bone geometry

TARGET METRICS (v1 baseline → v2 target)
------------------------------------------
  Precision   85.6%  →  84%+   slight drop acceptable to gain recall
  Recall      75.2%  →  84%+   PRIMARY TARGET — close the 10pt gap
  mAP50       84.3%  →  88%+
  mAP50-95    42.9%  →  50%+   tighter boxes for Stage 2 crop quality

BEFORE RUNNING — ONE TIME ONLY
--------------------------------
yolo26m.pt is already in model_registry/wrist/pediatric/ — no download needed.

USAGE
-----
    uv run python scripts/train_wrist_v2.py              # full overnight run
    uv run python scripts/train_wrist_v2.py --dry-run    # check setup only
    uv run python scripts/train_wrist_v2.py --epochs 50  # quick smoke test
    uv run python scripts/train_wrist_v2.py --batch 2    # if VRAM OOM

MONITOR VRAM DURING TRAINING
------------------------------
    watch -n2 nvidia-smi

OUTPUT
------
    model_registry/wrist/pediatric/wrist_ped_v2.pt   best checkpoint
    runs/wrist/wrist_v2/results.csv                  per-epoch metrics
    runs/wrist/wrist_v2/weights/best.pt              raw ultralytics best
    runs/wrist/wrist_v2/weights/last.pt              resume checkpoint
    mlruns/                                          MLflow experiment

HARDWARE
--------
    RTX 4070 | 12 GB VRAM | FP16 | batch=4 | imgsz=1024
    Ryzen 5 7600 | 16 GB DDR5 | workers=4
    Estimated training time : ~21 hours for 100 epochs (early stop ~70-90)
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
from datetime import datetime
from pathlib import Path

# =============================================================================
# LOGGING
# =============================================================================

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s [%(levelname)s] %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger("train_wrist_v2")

# =============================================================================
# PATHS  — scripts/ is one level below project root
# =============================================================================

PROJECT_ROOT   = Path(__file__).resolve().parent.parent
DATA_PROC      = PROJECT_ROOT / "data"           / "processed"
MODEL_REGISTRY = PROJECT_ROOT / "model_registry" / "wrist" / "pediatric"
RUNS_DIR       = PROJECT_ROOT / "runs"           / "wrist"

DATASET_YAML   = DATA_PROC      / "wrist"          / "dataset.yaml"
PRETRAINED     = MODEL_REGISTRY / "yolo26m.pt"      # YOLO26m COCO weights (ultralytics 8.4.23)
OUTPUT_WEIGHTS = MODEL_REGISTRY / "wrist_ped_v2.pt" # v2 best checkpoint
V1_WEIGHTS     = MODEL_REGISTRY / "wrist_ped_v1.pt" # v1 kept — never touched


# =============================================================================
# DEVICE HELPER
# =============================================================================

def _auto_device() -> int | str:
    """
    Return 0 (GPU) if CUDA is available, else 'cpu'.
    Never hardcodes device index — handles CPU-only machines cleanly.
    """
    try:
        import torch
        return 0 if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


# =============================================================================
# TRAINING CONFIGURATION
# =============================================================================

DEFAULT_CONFIG: dict = {

    # ── Data ──────────────────────────────────────────────────────────────────
    "data":  str(DATASET_YAML),
    "imgsz": 1024,              # full resolution — medical imaging requirement

    # ── Training schedule ─────────────────────────────────────────────────────
    "epochs":        100,       # realistic overnight budget — ~21hrs on RTX 4070
                                # patience=50 will early stop around epoch 70-90
    "batch":         6,         # v1=8    | 5.88GB at batch=4 → ~8.82GB at batch=6
                                #           2.8GB headroom — safe on 11.6GB VRAM
                                #           nbs=64 → ~11 accumulation steps
                                #           effective batch ~64, slightly faster
    "workers":       4,         # Ryzen 5 7600 (6 core) — safe with 16GB RAM
    "patience":      50,        # v1=15   | was cutting runs short prematurely
    "cos_lr":        True,      # v1=False | smoother LR decay, better convergence

    # ── Optimiser ─────────────────────────────────────────────────────────────
    "optimizer":       "AdamW",
    "lr0":             0.001,   # unchanged — correct starting point
    "lrf":             0.10,    # v1=0.01  | CRITICAL FIX
                                #   v1: final LR = 0.001 × 0.01 = 0.000010 (frozen)
                                #   v2: final LR = 0.001 × 0.10 = 0.000100 (correct)
    "momentum":        0.937,
    "weight_decay":    0.0005,
    "warmup_epochs":   5,       # v1=3    | YOLOv11m needs gentler ramp-up
    "warmup_momentum": 0.8,
    "warmup_bias_lr":  0.1,
    "nbs":             64,      # nominal batch size for gradient accumulation

    # ── Loss weights ──────────────────────────────────────────────────────────
    "box": 8.5,                 # v1=7.5 | tighter box regression
                                #           directly improves mAP50-95
                                #           better crop quality for Stage 2 CNN
    "cls": 0.3,                 # v1=0.5 | less conservative predictions
                                #           model less penalised for predicting fracture
                                #           directly targets recall 75.2% weakness
    "dfl": 1.5,                 # unchanged

    # ── Precision ─────────────────────────────────────────────────────────────
    "amp": True,                # FP16 mixed precision — stable on RTX 4070

    # ── Augmentation — medical-safe only ──────────────────────────────────────
    "fliplr":      0.5,         # left/right wrist symmetry is clinically valid
    "degrees":     15.0,        # rotation within realistic acquisition range
    "translate":   0.15,        # v1=0.10 | wrist X-rays not always centred
    "scale":       0.30,        # v1=0.10 | wider zoom variation ±30%
                                #           hairline fractures appear at many scales
    "hsv_v":       0.2,         # slight brightness variation — scanner differences
    "shear":       0.0,         # NO — destroys bone geometry
    "perspective": 0.0,         # NO — destroys bone geometry
    "flipud":      0.0,         # NO — destroys anatomical orientation
    "mosaic":      0.0,         # NO — mixing X-rays is clinically invalid
    "mixup":       0.0,         # NO — nonsensical for medical images
    "copy_paste":  0.0,         # NO — invalid for medical images
    "hsv_h":       0.0,         # NO — X-rays are grayscale
    "hsv_s":       0.0,         # NO — X-rays are grayscale
    "erasing":     0.0,         # NO — removing bone signal destroys training

    # ── Checkpointing ─────────────────────────────────────────────────────────
    "project":     str(RUNS_DIR),
    "name":        "wrist_v2",  # new run dir — v1 run is never touched
    "save":        True,
    "save_period": 10,          # checkpoint every 10 epochs
    "exist_ok":    True,

    # ── Validation ────────────────────────────────────────────────────────────
    "val":   True,
    "plots": True,

    # ── Hardware ──────────────────────────────────────────────────────────────
    "task":    "detect",
    "device":  _auto_device(),  # auto GPU/CPU — never hardcoded
    "verbose": True,
    "seed":    0,               # reproducibility
}


# =============================================================================
# ARGUMENT PARSER
# =============================================================================

def parse_args() -> argparse.Namespace:
    """Parse CLI arguments. All flags override DEFAULT_CONFIG values."""
    p = argparse.ArgumentParser(
        description=(
            "Train YOLOv11m-Det wrist fracture detector (v2).\n"
            "Fixes lrf, patience, cls, box vs v1. Overnight run recommended."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--epochs", type=int, default=DEFAULT_CONFIG["epochs"],
        help="Total training epochs.",
    )
    p.add_argument(
        "--batch", type=int, default=DEFAULT_CONFIG["batch"],
        help="Batch size. Use --batch 2 if VRAM OOM.",
    )
    p.add_argument(
        "--imgsz", type=int, default=DEFAULT_CONFIG["imgsz"],
        help="Input image size. Keep 1024 for medical imaging.",
    )
    p.add_argument(
        "--resume", action="store_true",
        help="Resume from runs/wrist/wrist_v2/weights/last.pt",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Run all checks and print config. Do not start training.",
    )
    p.add_argument(
        "--lr", type=float, default=DEFAULT_CONFIG["lr0"],
        help="Initial learning rate.",
    )
    return p.parse_args()


# =============================================================================
# PRE-FLIGHT CHECKS
# =============================================================================

def preflight_checks() -> bool:
    """
    Verify dataset, weights, and hardware before training starts.

    Returns
    -------
    bool
        True if all checks pass. False if any critical check fails.
    """
    passed = True
    log.info("=" * 60)
    log.info("PRE-FLIGHT CHECKS")
    log.info("=" * 60)

    # ── Dataset YAML ──────────────────────────────────────────────────────────
    if not DATASET_YAML.exists():
        log.error("Dataset YAML not found  : %s", DATASET_YAML)
        log.error("Fix : uv run python scripts/prepare_dataset.py --force")
        passed = False
    else:
        log.info("OK   dataset.yaml        : %s", DATASET_YAML)

    # ── Split folders ─────────────────────────────────────────────────────────
    for split in ("train", "val", "test"):
        img_dir = DATA_PROC / "wrist" / "images" / split
        lbl_dir = DATA_PROC / "wrist" / "labels" / split
        if not img_dir.exists() or not any(img_dir.iterdir()):
            log.error("Empty or missing        : %s", img_dir)
            passed = False
        else:
            n = sum(1 for _ in img_dir.iterdir())
            log.info("OK   wrist/%-5s         : %d images", split, n)
        if not lbl_dir.exists():
            log.error("Missing labels dir      : %s", lbl_dir)
            passed = False

    # ── YOLOv11m weights ──────────────────────────────────────────────────────
    if not PRETRAINED.exists():
        log.error("YOLOv11m weights missing : %s", PRETRAINED)
        log.error(
            "Download with:\n"
            "  cd \"%s\"\n"
            "  uv run python -c \"from ultralytics import YOLO; YOLO('yolo11m.pt')\"\n"
            "  mv yolo11m.pt %s",
            PROJECT_ROOT,
            PRETRAINED,
        )
        passed = False
    else:
        size_mb = PRETRAINED.stat().st_size / 1024 ** 2
        log.info("OK   yolo26m.pt          : %.1f MB", size_mb)

    # ── v1 fallback ───────────────────────────────────────────────────────────
    if V1_WEIGHTS.exists():
        log.info("OK   v1 fallback         : %s (untouched)", V1_WEIGHTS.name)
    else:
        log.warning("v1 weights not found — no fallback available")

    # ── GPU / VRAM ────────────────────────────────────────────────────────────
    try:
        import torch
        if not torch.cuda.is_available():
            log.warning(
                "CUDA not available — training on CPU will be extremely slow.\n"
                "Expect 50-100x slower than GPU."
            )
        else:
            vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
            gpu_name = torch.cuda.get_device_name(0)
            log.info("OK   GPU                 : %s", gpu_name)
            log.info("OK   VRAM                : %.1f GB", vram_gb)
            if vram_gb < 8.0:
                log.warning(
                    "Low VRAM %.1f GB — reduce batch to 2 and monitor.", vram_gb
                )
            elif vram_gb < 12.0:
                log.warning(
                    "VRAM %.1f GB is tight for YOLO26m batch=4 imgsz=1024. "
                    "Monitor: watch -n2 nvidia-smi", vram_gb
                )
            else:
                log.info(
                    "OK   VRAM headroom       : %.1f GB — batch=4 is safe",
                    vram_gb - 10.0,
                )
    except ImportError:
        log.error("PyTorch not installed.")
        passed = False

    # ── Output directories ────────────────────────────────────────────────────
    MODEL_REGISTRY.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    log.info("OK   output dirs ready")
    log.info("=" * 60)
    return passed


# =============================================================================
# CONFIG PRINTER
# =============================================================================

def print_config(config: dict) -> None:
    """Print the full resolved training configuration before starting."""
    log.info("=" * 60)
    log.info("TRAINING CONFIGURATION — WRIST v2")
    log.info("=" * 60)
    log.info("Model         : YOLO26m   (ultralytics 8.4.23 — replaces yolo11m)")
    log.info("Weights       : %s", PRETRAINED.name)
    log.info("Dataset       : %s", DATASET_YAML)
    log.info("Output        : %s", OUTPUT_WEIGHTS.name)
    log.info("Run dir       : runs/wrist/wrist_v2/")
    log.info("-" * 60)
    log.info("Epochs        : %d   (v1=100)", config["epochs"])
    log.info("Batch         : %d   (v1=8  | ~8.82GB VRAM | eff. batch=64 via nbs)", config["batch"])
    log.info("ImgSz         : %d", config["imgsz"])
    log.info("Patience      : %d   (v1=15)", config["patience"])
    log.info("cos_lr        : %s  (v1=False)", config["cos_lr"])
    log.info("-" * 60)
    log.info("lr0           : %.4f", config["lr0"])
    log.info("lrf           : %.2f  (v1=0.01 — KEY FIX)", config["lrf"])
    log.info("Final LR      : %.6f  (v1=0.000010)", config["lr0"] * config["lrf"])
    log.info("warmup_epochs : %d   (v1=3)", config["warmup_epochs"])
    log.info("-" * 60)
    log.info("box loss      : %.1f  (v1=7.5 — tighter boxes)", config["box"])
    log.info("cls loss      : %.1f  (v1=0.5 — recall fix)", config["cls"])
    log.info("dfl loss      : %.1f", config["dfl"])
    log.info("-" * 60)
    log.info("scale aug     : %.2f  (v1=0.10)", config["scale"])
    log.info("translate aug : %.2f  (v1=0.10)", config["translate"])
    log.info("AMP (FP16)    : %s", config["amp"])
    log.info("Device        : %s", config["device"])
    log.info("=" * 60)


# =============================================================================
# MLFLOW
# =============================================================================

def setup_mlflow(config: dict) -> str:
    """
    Initialise MLflow experiment and log all hyperparameters.

    Returns
    -------
    str
        MLflow run ID, or 'no_mlflow' if package not installed.
    """
    try:
        import mlflow

        mlflow.set_tracking_uri(str(PROJECT_ROOT / "mlruns"))
        mlflow.set_experiment("wrist_fracture_detection")

        run = mlflow.start_run(
            run_name=f"wrist_v2_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        mlflow.log_params({
            # versioning
            "version":           "v2",
            "model_arch":        "yolo26m",
            "region":            "wrist",
            "nc":                1,
            # data
            "dataset":           "grazpedwri+fracatlas_hand",
            "imgsz":             config["imgsz"],
            # schedule
            "epochs":            config["epochs"],
            "batch":             config["batch"],
            "effective_batch":   64,
            "patience":          config["patience"],
            "cos_lr":            config["cos_lr"],
            # optimiser
            "lr0":               config["lr0"],
            "lrf":               config["lrf"],
            "final_lr":          round(config["lr0"] * config["lrf"], 8),
            "warmup_epochs":     config["warmup_epochs"],
            "optimizer":         config["optimizer"],
            "weight_decay":      config["weight_decay"],
            # loss
            "box_loss_weight":   config["box"],
            "cls_loss_weight":   config["cls"],
            # augmentation
            "scale_aug":         config["scale"],
            "translate_aug":     config["translate"],
            "amp":               config["amp"],
            # v1 baselines for comparison
            "v1_precision":      0.856,
            "v1_recall":         0.752,
            "v1_map50":          0.843,
            "v1_map50_95":       0.429,
            "v1_stopped_epoch":  48,
        })
        log.info("MLflow run started : %s", run.info.run_id)
        return run.info.run_id

    except ImportError:
        log.warning("MLflow not installed — skipping experiment tracking.")
        return "no_mlflow"


def log_results_to_mlflow(results) -> None:
    """Log final training metrics to MLflow and close the run."""
    try:
        import mlflow

        if results is None:
            mlflow.end_run(status="FAILED")
            return

        metrics = (
            results.results_dict if hasattr(results, "results_dict") else {}
        )
        for key, value in metrics.items():
            try:
                clean_key = (
                    key.replace("(", "")
                       .replace(")", "")
                       .replace("/", "_")
                       .strip()
                )
                mlflow.log_metric(clean_key, float(value))
            except (TypeError, ValueError):
                pass

        mlflow.end_run()
        log.info("MLflow run closed.")

    except ImportError:
        pass


# =============================================================================
# TRAINING
# =============================================================================

def train(args: argparse.Namespace) -> None:
    """
    Main training function for wrist fracture detector v2.

    Loads YOLOv11m COCO pretrained weights, applies v2 configuration,
    trains on the wrist dataset, and copies the best checkpoint to the
    model registry. v1 weights are never overwritten.

    Parameters
    ----------
    args : Parsed CLI arguments.
    """
    from ultralytics import YOLO

    # Build final config — CLI args override defaults
    config = DEFAULT_CONFIG.copy()
    config["epochs"] = args.epochs
    config["batch"]  = args.batch
    config["imgsz"]  = args.imgsz
    config["lr0"]    = args.lr

    print_config(config)

    if args.dry_run:
        log.info("DRY RUN — all checks passed. Training not started.")
        log.info("Remove --dry-run to begin the full overnight run.")
        return

    # ── MLflow ────────────────────────────────────────────────────────────────
    run_id = setup_mlflow(config)

    # ── Load model ────────────────────────────────────────────────────────────
    if args.resume:
        last_ckpt = RUNS_DIR / "wrist_v2" / "weights" / "last.pt"
        if not last_ckpt.exists():
            log.error(
                "No checkpoint to resume from : %s\n"
                "Run without --resume for a fresh start.",
                last_ckpt,
            )
            sys.exit(1)
        log.info("Resuming from : %s", last_ckpt)
        model = YOLO(str(last_ckpt))
    else:
        log.info("Loading YOLOv11m COCO weights : %s", PRETRAINED)
        model = YOLO(str(PRETRAINED))

    # ── Train ─────────────────────────────────────────────────────────────────
    log.info("Training started — estimated 8–12 hours on RTX 4070.")
    log.info("Monitor VRAM : watch -n2 nvidia-smi")

    results = None
    try:
        results = model.train(
            # data
            data             = config["data"],
            imgsz            = config["imgsz"],
            # schedule
            epochs           = config["epochs"],
            batch            = config["batch"],
            workers          = config["workers"],
            patience         = config["patience"],
            cos_lr           = config["cos_lr"],
            # optimiser
            optimizer        = config["optimizer"],
            lr0              = config["lr0"],
            lrf              = config["lrf"],
            momentum         = config["momentum"],
            weight_decay     = config["weight_decay"],
            warmup_epochs    = config["warmup_epochs"],
            warmup_momentum  = config["warmup_momentum"],
            warmup_bias_lr   = config["warmup_bias_lr"],
            nbs              = config["nbs"],
            # loss weights
            box              = config["box"],
            cls              = config["cls"],
            dfl              = config["dfl"],
            # precision
            amp              = config["amp"],
            # augmentation
            fliplr           = config["fliplr"],
            degrees          = config["degrees"],
            translate        = config["translate"],
            scale            = config["scale"],
            shear            = config["shear"],
            perspective      = config["perspective"],
            flipud           = config["flipud"],
            mosaic           = config["mosaic"],
            mixup            = config["mixup"],
            copy_paste       = config["copy_paste"],
            hsv_h            = config["hsv_h"],
            hsv_s            = config["hsv_s"],
            hsv_v            = config["hsv_v"],
            erasing          = config["erasing"],
            # output
            project          = config["project"],
            name             = config["name"],
            save             = config["save"],
            save_period      = config["save_period"],
            exist_ok         = config["exist_ok"],
            # validation
            val              = config["val"],
            plots            = config["plots"],
            # hardware
            device           = config["device"],
            verbose          = config["verbose"],
            seed             = config["seed"],
        )

    except Exception as exc:
        log.error("Training failed : %s", exc)
        try:
            import mlflow
            mlflow.end_run(status="FAILED")
        except ImportError:
            pass
        raise

    # ── Save best weights to model registry ───────────────────────────────────
    best_ckpt = RUNS_DIR / "wrist_v2" / "weights" / "best.pt"
    if best_ckpt.exists():
        shutil.copy2(best_ckpt, OUTPUT_WEIGHTS)
        size_mb = OUTPUT_WEIGHTS.stat().st_size / 1024 ** 2
        log.info("Best weights saved : %s (%.1f MB)", OUTPUT_WEIGHTS, size_mb)
    else:
        log.warning(
            "best.pt not found at %s — check runs/wrist/wrist_v2/weights/ manually.",
            best_ckpt,
        )

    # ── Log to MLflow ─────────────────────────────────────────────────────────
    log_results_to_mlflow(results)

    # ── Final summary ─────────────────────────────────────────────────────────
    log.info("=" * 60)
    log.info("TRAINING COMPLETE")
    log.info("Best weights : %s", OUTPUT_WEIGHTS)
    log.info("v1 fallback  : %s (untouched)", V1_WEIGHTS)
    log.info("Run logs     : runs/wrist/wrist_v2/")
    log.info("MLflow run   : %s", run_id)
    log.info("=" * 60)
    log.info(
        "Next step : compare v1 vs v2 metrics in results.csv\n"
        "Then      : build Stage 2 EfficientNetV2-S crop classifier"
    )


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    args = parse_args()

    if not preflight_checks():
        log.error(
            "Pre-flight checks failed — fix the errors above before training."
        )
        sys.exit(1)

    train(args)


if __name__ == "__main__":
    main()