"""
train_classifier.py
===================
Pediatric Wrist Fracture Detection — Stage 2 DenseNet-121 Classifier

PURPOSE
-------
Trains a binary fracture / normal classifier on cropped bone regions
extracted by extract_crops.py. This is Stage 2 of the detection pipeline —
it verifies YOLO's uncertain detections (confidence 0.2–0.5) and catches
fractures YOLO missed entirely (nothing detected → full image check).

MODEL CHOICE — WHY DENSENET-121
---------------------------------
DenseNet-121 with TorchXRayVision pretraining was chosen over alternatives:

  vs EfficientNetV2-S : DenseNet wins on small datasets (<50k samples)
                        via dense feature reuse across all layers.
                        EfficientNet needs larger data to shine.

  vs ConvNeXt-Tiny    : ConvNeXt has better ImageNet transfer but
                        TorchXRayVision pretraining gives DenseNet
                        bone-aware features before fine-tuning even starts.
                        Domain-specific pretraining beats architecture
                        novelty at 38k samples.

  vs ViT / Swin       : Transformers need 100k+ samples to generalize.
                        With 38k crops they overfit badly.

TorchXRayVision pretraining: trained on 100k+ real chest X-rays.
Low-level features (bone edges, trabecular patterns, cortical boundaries)
are already learned. Fine-tuning only needs to adapt the final layers
to wrist fracture crops — maximum data efficiency.

DATASET
-------
    data/crops/wrist/fracture/   19,432 crops
    data/crops/wrist/normal/     19,374 crops
    Total                        38,806 crops
    Split                        80/20 train/val (stratified)
    Balance                      1.0 : 1 (fracture : normal)

TRAINING CONFIG
---------------
    Backbone      : DenseNet-121 (TorchXRayVision pretrained on chest X-rays)
    Head          : Linear(1024 → 2) — binary classification
    Optimizer     : AdamW
    LR schedule   : CosineAnnealingLR with warmup
    Loss          : CrossEntropyLoss (balanced classes → no weighting needed)
    Batch size    : 64
    Epochs        : 50 (early stopping patience=10)
    Image size    : 224×224 (DenseNet-121 standard input)
    AMP           : FP16 mixed precision

AUGMENTATION — MEDICAL SAFE
-----------------------------
    RandomHorizontalFlip  : 0.5   (left/right symmetry valid)
    RandomRotation        : ±15°  (within realistic acquisition range)
    ColorJitter brightness: 0.2   (scanner brightness variation)
    RandomAffine translate: 10%   (slight position shift)
    NO vertical flip              (destroys anatomical orientation)
    NO colour jitter saturation   (X-rays are grayscale)

OUTPUT
------
    model_registry/wrist/pediatric/classifier_densenet121_v1.pt
    runs/classifier/densenet121_v1/
    mlruns/

USAGE
-----
    uv run python scripts/train_classifier.py
    uv run python scripts/train_classifier.py --dry-run
    uv run python scripts/train_classifier.py --epochs 30
    uv run python scripts/train_classifier.py --batch 32

INSTALL TORCHXRAYVISION
------------------------
    uv add torchxrayvision

HARDWARE
--------
    RTX 4070 | 11.6 GB VRAM | FP16 | batch=64 | imgsz=224
    Estimated training time : 1–2 hours for 50 epochs
"""

from __future__ import annotations

import argparse
import logging
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import transforms
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
)
from PIL import Image
from tqdm import tqdm

# =============================================================================
# LOGGING
# =============================================================================

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s [%(levelname)s] %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger("train_classifier")

# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT   = Path(__file__).resolve().parent.parent
CROPS_DIR      = PROJECT_ROOT / "data" / "crops" / "wrist"
MODEL_REGISTRY = PROJECT_ROOT / "model_registry" / "wrist" / "pediatric"
RUNS_DIR       = PROJECT_ROOT / "runs" / "classifier" / "densenet121_v1"

MANIFEST_CSV   = CROPS_DIR / "crop_manifest.csv"
OUTPUT_WEIGHTS = MODEL_REGISTRY / "classifier_densenet121_v1.pt"

# =============================================================================
# CONFIG
# =============================================================================

DEFAULT_CONFIG: dict = {
    "imgsz":         224,       # DenseNet-121 standard input size
    "batch":         64,        # safe on 11.6GB VRAM with FP16
    "epochs":        50,        # early stopping patience=10 will stop earlier
    "patience":      10,        # stop if val loss doesn't improve for 10 epochs
    "lr":            1e-4,      # fine-tuning LR — low to preserve pretrained features
    "lr_min":        1e-6,      # cosine annealing minimum LR
    "weight_decay":  1e-4,
    "val_split":     0.20,      # 80/20 train/val
    "random_seed":   42,
    "num_workers":   4,
    "amp":           True,      # FP16 mixed precision
}

# =============================================================================
# DEVICE
# =============================================================================

def _auto_device() -> torch.device:
    """Return GPU if available, else CPU."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
# ARGUMENT PARSER
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=(
            "Train DenseNet-121 Stage 2 fracture classifier.\n"
            "Requires: uv add torchxrayvision"
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--epochs",  type=int,   default=DEFAULT_CONFIG["epochs"])
    p.add_argument("--batch",   type=int,   default=DEFAULT_CONFIG["batch"])
    p.add_argument("--lr",      type=float, default=DEFAULT_CONFIG["lr"])
    p.add_argument("--dry-run", action="store_true",
                   help="Validate setup only. Do not train.")
    return p.parse_args()

# =============================================================================
# DATASET
# =============================================================================

class FractureCropDataset(Dataset):
    """
    PyTorch Dataset for fracture / normal crop classification.

    Loads crops from the manifest CSV, applies transforms,
    and returns (image_tensor, label_int) pairs.

    Parameters
    ----------
    records   : DataFrame rows for this split.
    transform : torchvision transforms to apply.
    """

    def __init__(
        self,
        records:   pd.DataFrame,
        transform: transforms.Compose,
    ) -> None:
        self.records   = records.reset_index(drop=True)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        row       = self.records.iloc[idx]
        img_path  = Path(row["crop_path"])
        label     = int(row["label_int"])

        # Load as grayscale — TorchXRayVision DenseNet-121 expects 1 channel
        # First conv weight is [64, 1, 7, 7] — single channel input only
        try:
            image = Image.open(img_path).convert("L")
        except Exception:
            # Corrupt crop — return blank image
            image = Image.new("L", (224, 224), color=0)

        image = self.transform(image)
        return image, label


def build_transforms(imgsz: int) -> tuple[transforms.Compose, transforms.Compose]:
    """
    Build train and val transforms.

    Train: augmentation + normalisation
    Val:   resize + centre crop + normalisation only

    ImageNet mean/std used for compatibility with TorchXRayVision
    DenseNet-121 pretrained weights.

    Parameters
    ----------
    imgsz : Target image size (both dimensions).

    Returns
    -------
    (train_transform, val_transform)
    """
    # TorchXRayVision normalization:
    # Input PIL "L" image (0-255) → tensor (0-1) → scale to [-1024, 1024]
    # This matches what the model was pretrained on exactly
    normalize = transforms.Compose([
        transforms.ToTensor(),                              # [0, 1]
        transforms.Normalize(mean=[0.5], std=[0.5]),        # [-1, 1]
        transforms.Lambda(lambda x: x * 1024),             # [-1024, 1024]
    ])

    train_transform = transforms.Compose([
        transforms.Resize((imgsz + 32, imgsz + 32)),
        transforms.RandomCrop(imgsz),
        transforms.RandomHorizontalFlip(p=0.5),            # left/right symmetry valid
        transforms.RandomRotation(degrees=15),              # realistic acquisition range
        transforms.RandomAffine(
            degrees   = 0,
            translate = (0.10, 0.10),                      # slight position shift
        ),
        transforms.ColorJitter(brightness=0.2),            # scanner brightness variation
        normalize,
    ])

    val_transform = transforms.Compose([
        transforms.Resize((imgsz + 32, imgsz + 32)),
        transforms.CenterCrop(imgsz),
        normalize,
    ])

    return train_transform, val_transform


# =============================================================================
# MODEL
# =============================================================================

class XRayDenseNet121(nn.Module):
    """
    DenseNet-121 feature extractor from TorchXRayVision with a custom
    binary classification head.

    TorchXRayVision's forward() applies op_norm with 18 hardcoded thresholds
    for 18 pathology classes. Replacing the head breaks this — size mismatch.

    Fix: use features2() directly as the backbone, bypassing forward() and
    op_norm entirely. Our own head handles the final classification.

    Architecture:
        backbone  : xrv.DenseNet.features2()  → (B, 1024)
        head      : Dropout(0.3) → Linear(1024 → 2)
    """

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone          # full xrv DenseNet object
        self.head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(1024, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # features2() returns (B, 1024, H, W) — bypasses op_norm completely
        features = self.backbone.features2(x)
        return self.head(features)

    def named_backbone_parameters(self):
        """Yield backbone parameters for selective freezing."""
        return self.backbone.named_parameters()

    def named_head_parameters(self):
        """Yield head parameters."""
        return self.head.named_parameters()


def build_model(device: torch.device) -> nn.Module:
    """
    Load DenseNet-121 with TorchXRayVision X-ray pretrained weights.
    Wraps backbone in XRayDenseNet121 to bypass op_norm forward hook.

    Parameters
    ----------
    device : Target device (cuda or cpu).

    Returns
    -------
    XRayDenseNet121 model with binary classification head.
    """
    try:
        import torchxrayvision as xrv
    except ImportError:
        log.error(
            "torchxrayvision not installed.\n"
            "Install with: uv add torchxrayvision"
        )
        raise

    log.info("Loading DenseNet-121 TorchXRayVision weights ...")
    backbone = xrv.models.DenseNet(weights="densenet121-res224-all")

    model = XRayDenseNet121(backbone)

    log.info("DenseNet-121 loaded | features2() → head: Linear(1024 → 2)")
    log.info("op_norm bypassed — custom binary head active")

    model = model.to(device)
    return model


# =============================================================================
# TRAINING LOOP
# =============================================================================

def train_one_epoch(
    model:      nn.Module,
    loader:     DataLoader,
    optimizer:  torch.optim.Optimizer,
    criterion:  nn.Module,
    scaler:     GradScaler,
    device:     torch.device,
    amp:        bool,
) -> tuple[float, float]:
    """
    Run one full training epoch.

    Parameters
    ----------
    model     : DenseNet-121 model.
    loader    : Training DataLoader.
    optimizer : AdamW optimizer.
    criterion : CrossEntropyLoss.
    scaler    : GradScaler for AMP.
    device    : Target device.
    amp       : Whether to use FP16 mixed precision.

    Returns
    -------
    (mean_loss, accuracy)
    """
    model.train()
    total_loss = 0.0
    all_preds  = []
    all_labels = []

    for images, labels in tqdm(loader, desc="  Train", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with autocast(enabled=amp):
            logits = model(images)
            loss   = criterion(logits, labels)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        total_loss += loss.item() * images.size(0)
        preds = logits.argmax(dim=1).cpu().numpy()
        all_preds.extend(preds)
        all_labels.extend(labels.cpu().numpy())

    mean_loss = total_loss / len(loader.dataset)
    accuracy  = accuracy_score(all_labels, all_preds)
    return mean_loss, accuracy


@torch.no_grad()
def validate(
    model:     nn.Module,
    loader:    DataLoader,
    criterion: nn.Module,
    device:    torch.device,
    amp:       bool,
) -> tuple[float, float, float]:
    """
    Run validation pass.

    Returns
    -------
    (mean_loss, accuracy, roc_auc)
    """
    model.eval()
    total_loss = 0.0
    all_preds  = []
    all_labels = []
    all_probs  = []

    for images, labels in tqdm(loader, desc="  Val  ", leave=False):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with autocast(enabled=amp):
            logits = model(images)
            loss   = criterion(logits, labels)

        probs = torch.softmax(logits, dim=1)[:, 1]

        total_loss += loss.item() * images.size(0)
        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    mean_loss = total_loss / len(loader.dataset)
    accuracy  = accuracy_score(all_labels, all_preds)

    try:
        roc_auc = roc_auc_score(all_labels, all_probs)
    except ValueError:
        roc_auc = 0.0

    return mean_loss, accuracy, roc_auc


# =============================================================================
# MLFLOW
# =============================================================================

def setup_mlflow(config: dict) -> str:
    """Initialise MLflow experiment for classifier training."""
    try:
        import mlflow
        mlflow.set_tracking_uri(str(PROJECT_ROOT / "mlruns"))
        mlflow.set_experiment("wrist_fracture_classifier")
        run = mlflow.start_run(
            run_name=f"densenet121_v1_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )
        mlflow.log_params({
            "model":           "densenet121",
            "pretrained":      "torchxrayvision-densenet121-res224-all",
            "stage":           2,
            "task":            "binary_classification",
            "classes":         "fracture,normal",
            "imgsz":           config["imgsz"],
            "batch":           config["batch"],
            "epochs":          config["epochs"],
            "patience":        config["patience"],
            "lr":              config["lr"],
            "weight_decay":    config["weight_decay"],
            "val_split":       config["val_split"],
            "amp":             config["amp"],
            "total_crops":     38806,
            "fracture_crops":  19432,
            "normal_crops":    19374,
        })
        log.info("MLflow run started : %s", run.info.run_id)
        return run.info.run_id
    except ImportError:
        log.warning("MLflow not installed — skipping experiment tracking.")
        return "no_mlflow"


def log_final_metrics(
    all_labels: list,
    all_preds:  list,
    all_probs:  list,
) -> None:
    """Log final classification report and ROC-AUC to MLflow."""
    try:
        import mlflow
        roc_auc = roc_auc_score(all_labels, all_probs)
        mlflow.log_metric("final_roc_auc", roc_auc)
        mlflow.log_metric("final_accuracy", accuracy_score(all_labels, all_preds))
        mlflow.end_run()
    except ImportError:
        pass


# =============================================================================
# PREFLIGHT
# =============================================================================

def preflight_checks() -> bool:
    """Verify crops and manifest exist before training."""
    passed = True
    log.info("=" * 60)
    log.info("PRE-FLIGHT CHECKS")
    log.info("=" * 60)

    if not MANIFEST_CSV.exists():
        log.error("Manifest not found : %s", MANIFEST_CSV)
        log.error("Run : uv run python scripts/extract_crops.py")
        passed = False
    else:
        df = pd.read_csv(MANIFEST_CSV)
        log.info("OK   manifest       : %d crops", len(df))
        vc = df["label"].value_counts()
        log.info("OK   fracture crops : %d", vc.get("fracture", 0))
        log.info("OK   normal crops   : %d", vc.get("normal",   0))

    if not (CROPS_DIR / "fracture").exists():
        log.error("Fracture crops dir missing : %s", CROPS_DIR / "fracture")
        passed = False

    if not (CROPS_DIR / "normal").exists():
        log.error("Normal crops dir missing : %s", CROPS_DIR / "normal")
        passed = False

    try:
        import torchxrayvision  # noqa: F401
        log.info("OK   torchxrayvision installed")
    except ImportError:
        log.error(
            "torchxrayvision not installed.\n"
            "Fix : uv add torchxrayvision"
        )
        passed = False

    device = _auto_device()
    if device.type == "cuda":
        vram_gb  = torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
        gpu_name = torch.cuda.get_device_name(0)
        log.info("OK   GPU            : %s", gpu_name)
        log.info("OK   VRAM           : %.1f GB", vram_gb)
    else:
        log.warning("CUDA not available — training on CPU will be slow.")

    MODEL_REGISTRY.mkdir(parents=True, exist_ok=True)
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    log.info("OK   output dirs ready")
    log.info("=" * 60)
    return passed


# =============================================================================
# MAIN TRAINING
# =============================================================================

def train(args: argparse.Namespace) -> None:
    """
    Full training loop for DenseNet-121 Stage 2 classifier.

    1. Load manifest and split 80/20 (stratified)
    2. Build datasets and dataloaders
    3. Load DenseNet-121 with TorchXRayVision weights
    4. Phase 1 (epochs 1-5)  : train head only, backbone frozen
    5. Phase 2 (epochs 6-50) : fine-tune full network with low LR
    6. Early stopping on val loss
    7. Save best checkpoint to model registry
    """
    device = _auto_device()

    config = DEFAULT_CONFIG.copy()
    config["epochs"] = args.epochs
    config["batch"]  = args.batch
    config["lr"]     = args.lr

    log.info("=" * 60)
    log.info("STAGE 2 CLASSIFIER TRAINING — DenseNet-121")
    log.info("=" * 60)
    log.info("Device     : %s", device)
    log.info("Batch      : %d", config["batch"])
    log.info("Epochs     : %d", config["epochs"])
    log.info("LR         : %.0e", config["lr"])
    log.info("AMP        : %s", config["amp"])
    log.info("=" * 60)

    if args.dry_run:
        log.info("DRY RUN — setup verified. Training not started.")
        return

    # ── Load manifest and split ────────────────────────────────────────────────
    df = pd.read_csv(MANIFEST_CSV)

    # Verify all crop files exist — drop missing
    df = df[df["crop_path"].apply(lambda p: Path(p).exists())]
    log.info("Crops verified : %d / %d exist on disk", len(df), len(pd.read_csv(MANIFEST_CSV)))

    train_df, val_df = train_test_split(
        df,
        test_size    = config["val_split"],
        stratify     = df["label_int"],
        random_state = config["random_seed"],
    )
    log.info("Train : %d  |  Val : %d", len(train_df), len(val_df))

    # ── Transforms ────────────────────────────────────────────────────────────
    train_transform, val_transform = build_transforms(config["imgsz"])

    # ── Datasets ──────────────────────────────────────────────────────────────
    train_ds = FractureCropDataset(train_df, train_transform)
    val_ds   = FractureCropDataset(val_df,   val_transform)

    # ── Dataloaders ───────────────────────────────────────────────────────────
    train_loader = DataLoader(
        train_ds,
        batch_size  = config["batch"],
        shuffle     = True,
        num_workers = config["num_workers"],
        pin_memory  = device.type == "cuda",
        drop_last   = True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = config["batch"] * 2,
        shuffle     = False,
        num_workers = config["num_workers"],
        pin_memory  = device.type == "cuda",
    )

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(device)

    # ── Loss ──────────────────────────────────────────────────────────────────
    # Classes are balanced 1:1 — no weighting needed
    criterion = nn.CrossEntropyLoss()

    # ── Phase 1: freeze backbone, train head only (epochs 1-5) ───────────────
    for param in model.backbone.parameters():
        param.requires_grad = False
    for param in model.head.parameters():
        param.requires_grad = True

    optimizer = torch.optim.AdamW(
        model.head.parameters(),
        lr           = config["lr"] * 10,   # higher LR for head warmup
        weight_decay = config["weight_decay"],
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max  = config["epochs"],
        eta_min= config["lr_min"],
    )

    scaler = GradScaler(enabled=config["amp"])

    # ── MLflow ────────────────────────────────────────────────────────────────
    run_id = setup_mlflow(config)

    # ── Training loop ─────────────────────────────────────────────────────────
    best_val_loss    = float("inf")
    best_val_auc     = 0.0
    patience_counter = 0
    best_epoch       = 0
    history          = []

    RUNS_DIR.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, config["epochs"] + 1):

        # Phase 2: unfreeze backbone after 5 warmup epochs
        if epoch == 6:
            log.info("Epoch 6 — unfreezing backbone for full fine-tuning.")
            for param in model.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr           = config["lr"],
                weight_decay = config["weight_decay"],
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max   = config["epochs"] - 5,
                eta_min = config["lr_min"],
            )

        t0 = time.time()

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device, config["amp"]
        )
        val_loss, val_acc, val_auc = validate(
            model, val_loader, criterion, device, config["amp"]
        )

        scheduler.step()
        elapsed = time.time() - t0

        log.info(
            "Epoch %3d/%d | train_loss=%.4f acc=%.3f | "
            "val_loss=%.4f acc=%.3f AUC=%.3f | %.0fs",
            epoch, config["epochs"],
            train_loss, train_acc,
            val_loss, val_acc, val_auc,
            elapsed,
        )

        history.append({
            "epoch":      epoch,
            "train_loss": train_loss,
            "train_acc":  train_acc,
            "val_loss":   val_loss,
            "val_acc":    val_acc,
            "val_auc":    val_auc,
        })

        # ── Save best checkpoint ───────────────────────────────────────────────
        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            best_val_auc     = val_auc
            best_epoch       = epoch
            patience_counter = 0

            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_loss":    val_loss,
                "val_acc":     val_acc,
                "val_auc":     val_auc,
                "config":      config,
            }, OUTPUT_WEIGHTS)

            log.info("  ✓ Best checkpoint saved (val_loss=%.4f AUC=%.3f)", val_loss, val_auc)

        else:
            patience_counter += 1
            if patience_counter >= config["patience"]:
                log.info(
                    "Early stopping at epoch %d — "
                    "no improvement for %d epochs.",
                    epoch, config["patience"],
                )
                break

    # ── Save training history ──────────────────────────────────────────────────
    history_df = pd.DataFrame(history)
    history_csv = RUNS_DIR / "results.csv"
    history_df.to_csv(history_csv, index=False)

    # ── Final validation on best model ────────────────────────────────────────
    log.info("Loading best checkpoint for final evaluation ...")
    ckpt = torch.load(OUTPUT_WEIGHTS, map_location=device)
    model.load_state_dict(ckpt["model_state"])

    _, final_acc, final_auc = validate(
        model, val_loader, criterion, device, config["amp"]
    )

    # Full classification report
    model.eval()
    all_labels, all_preds, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            with autocast(enabled=config["amp"]):
                logits = model(images)
            probs = torch.softmax(logits, dim=1)[:, 1]
            all_labels.extend(labels.numpy())
            all_preds.extend(logits.argmax(dim=1).cpu().numpy())
            all_probs.extend(probs.cpu().numpy())

    log.info("=" * 60)
    log.info("TRAINING COMPLETE")
    log.info("=" * 60)
    log.info("Best epoch     : %d", best_epoch)
    log.info("Best val loss  : %.4f", best_val_loss)
    log.info("Final accuracy : %.3f", final_acc)
    log.info("Final AUC      : %.3f", final_auc)
    log.info("Weights saved  : %s", OUTPUT_WEIGHTS)
    log.info("=" * 60)
    log.info("\n%s", classification_report(
        all_labels, all_preds,
        target_names=["normal", "fracture"],
        digits=3,
    ))

    log_final_metrics(all_labels, all_preds, all_probs)


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    args = parse_args()

    if not preflight_checks():
        log.error("Pre-flight checks failed — fix errors above before training.")
        return

    train(args)


if __name__ == "__main__":
    main()