"""
pipeline.py
===========
Pediatric Wrist Fracture Detection — Full 4-Stage Inference Pipeline

ARCHITECTURE
------------
Stage 1 — YOLO wrist v1 (YOLOv11s, mAP50=84.3%)
    Scans the full X-ray. Outputs bounding boxes with confidence scores.

Stage 2 — DenseNet-121 classifier (AUC=0.9993, acc=98.96%)
    Verifies YOLO's uncertain detections and catches missed fractures.
    Input: cropped bone region from YOLO's uncertain/missing detections.
    Output: fracture probability per crop.

Stage 3 — Decision fusion
    Combines YOLO + DenseNet outputs into one final verdict.

    YOLO conf ≥ 0.5              → FRACTURE_DETECTED  (Stage 2 skipped)
    YOLO conf 0.2–0.5            → crop → DenseNet → verify
    YOLO nothing detected        → full image → DenseNet → catch misses
    DenseNet prob > 0.5          → fracture confirmed
    DenseNet prob ≤ 0.5          → normal dismissed

Stage 4 — Radiologist output
    Annotated image + structured JSON report.

CONFIDENCE THRESHOLDS
---------------------
    YOLO_HIGH_CONF    = 0.50   detections above this go straight to output
    YOLO_LOW_CONF     = 0.20   detections below this are ignored by YOLO
    CLASSIFIER_THRESH = 0.50   DenseNet fracture probability threshold
    REFER_THRESHOLD   = 0.35   below this always refer to radiologist

USAGE
-----
    # As a module (imported by demo.py and run_inference.py)
    from scripts.pipeline import FracturePipeline
    pipeline = FracturePipeline(region='wrist')
    annotated_img, report = pipeline.run(raw_bgr_image)

    # CLI — single image
    uv run python scripts/pipeline.py --image path/to/xray.jpg
    uv run python scripts/pipeline.py --image path/to/xray.jpg --conf 0.25

OUTPUT REPORT KEYS
------------------
    region                  : 'wrist'
    stage_used              : 1 or 2
    yolo_detections         : list of YOLO boxes with confidence
    classifier_results      : list of DenseNet results per crop (if Stage 2)
    clinical_output         : 'FRACTURE_DETECTED' | 'LOW_CONFIDENCE_FINDING'
                              | 'NO_FRACTURE_DETECTED'
    refer_to_radiologist    : bool
    max_yolo_confidence     : float
    max_classifier_prob     : float (0.0 if Stage 2 not used)
    inference_ms            : total pipeline time in milliseconds
    disclaimer              : clinical disclaimer string
"""

from __future__ import annotations

import argparse
import json
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms

log = logging.getLogger("pipeline")

# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT   = Path(__file__).resolve().parent.parent
MODEL_REGISTRY = PROJECT_ROOT / "model_registry"
OUTPUTS_IMAGES  = PROJECT_ROOT / "outputs" / "images"
OUTPUTS_REPORTS = PROJECT_ROOT / "outputs" / "reports"

WEIGHT_MAP = {
    "yolo": {
        "wrist": MODEL_REGISTRY / "wrist" / "pediatric" / "wrist_ped_v1.pt",
        "elbow": MODEL_REGISTRY / "elbow" / "pediatric" / "elbow_ped_v1.pt",
    },
    "classifier": {
        "wrist": MODEL_REGISTRY / "wrist" / "pediatric" / "classifier_densenet121_v1.pt",
        "elbow": None,   # Stage 2 not yet trained for elbow
    },
}

# =============================================================================
# THRESHOLDS
# =============================================================================

YOLO_HIGH_CONF    = 0.50   # above this → direct fracture, skip Stage 2
YOLO_LOW_CONF     = 0.20   # below this → nothing detected, send to Stage 2
CLASSIFIER_THRESH = 0.50   # DenseNet fracture probability threshold
REFER_THRESHOLD   = 0.35   # below this always refer to radiologist
CROP_PADDING      = 0.20   # 20% padding around YOLO boxes for classifier crops

# =============================================================================
# DENSENET-121 WRAPPER
# =============================================================================

class XRayDenseNet121(nn.Module):
    """
    DenseNet-121 feature extractor from TorchXRayVision with binary head.

    TorchXRayVision forward() applies op_norm with 18 hardcoded thresholds.
    We bypass this by calling features2() directly and applying our own head.

    Architecture:
        backbone : xrv.DenseNet.features2() → (B, 1024)
        head     : Dropout(0.3) → Linear(1024 → 2)
    """

    def __init__(self, backbone: nn.Module) -> None:
        super().__init__()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Dropout(p=0.3),
            nn.Linear(1024, 2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.backbone.features2(x)
        return self.head(features)


# =============================================================================
# IMAGE UTILITIES
# =============================================================================

def apply_clahe(img_bgr: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE enhancement for display only.
    Never applied to model inputs — inference always uses raw image.

    Parameters
    ----------
    img_bgr : BGR image array.

    Returns
    -------
    CLAHE-enhanced BGR array.
    """
    if len(img_bgr.shape) == 2:
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        return clahe.apply(img_bgr)

    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    enhanced = cv2.merge([l_enhanced, a, b])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def draw_annotations(
    img_bgr:         np.ndarray,
    detections:      list,
    clinical_output: str,
    stage_used:      int,
) -> np.ndarray:
    """
    Draw bounding boxes, stage indicator, status banner and watermark.

    Parameters
    ----------
    img_bgr         : CLAHE-enhanced BGR display image.
    detections      : List of detection dicts with bbox and confidence.
    clinical_output : Clinical verdict string.
    stage_used      : 1 or 2 — shown in banner for radiologist.

    Returns
    -------
    Annotated BGR image.
    """
    img = img_bgr.copy()
    img_h, img_w = img.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        conf_val = det["confidence"]
        source   = det.get("source", "yolo")

        # Green = high conf YOLO, Orange = classifier-confirmed, Blue = classifier-only
        if source == "yolo" and conf_val >= YOLO_HIGH_CONF:
            colour = (0, 200, 0)
        elif source == "classifier":
            colour = (255, 140, 0)
        else:
            colour = (0, 165, 255)

        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 3)

        label = f"{source} {conf_val:.2f}"
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2
        )
        cv2.rectangle(img, (x1, y1 - th - 10), (x1 + tw + 6, y1), colour, -1)
        cv2.putText(
            img, label,
            (x1 + 3, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 0), 2,
        )

    # Status banner
    if clinical_output == "FRACTURE_DETECTED":
        banner_colour = (30, 30, 180)
    elif clinical_output == "LOW_CONFIDENCE_FINDING":
        banner_colour = (0, 140, 255)
    else:
        banner_colour = (30, 120, 30)

    banner_text = f"{clinical_output}  [Stage {stage_used}]"
    (bw, bh), _ = cv2.getTextSize(
        banner_text, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2
    )
    cv2.rectangle(img, (0, 0), (bw + 20, bh + 18), banner_colour, -1)
    cv2.putText(
        img, banner_text,
        (10, bh + 9),
        cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2,
    )

    # Watermark
    watermark = "AI ASSIST ONLY - NOT FOR PRIMARY DIAGNOSIS"
    (ww, wh), _ = cv2.getTextSize(
        watermark, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
    )
    cv2.rectangle(
        img,
        (img_w // 2 - ww // 2 - 10, img_h - wh - 14),
        (img_w // 2 + ww // 2 + 10, img_h - 2),
        (40, 40, 40), -1,
    )
    cv2.putText(
        img, watermark,
        (img_w // 2 - ww // 2, img_h - 6),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2,
    )

    return img


def extract_crop(
    image:   np.ndarray,
    x1:      float,
    y1:      float,
    x2:      float,
    y2:      float,
    padding: float = CROP_PADDING,
) -> Optional[np.ndarray]:
    """
    Extract a padded crop from a BGR image given pixel-space bbox coords.

    Parameters
    ----------
    image   : BGR image array.
    x1,y1   : Top-left corner in pixels.
    x2,y2   : Bottom-right corner in pixels.
    padding : Fractional padding on each side.

    Returns
    -------
    Cropped BGR array, or None if degenerate.
    """
    img_h, img_w = image.shape[:2]

    bw = x2 - x1
    bh = y2 - y1

    pad_x = bw * padding
    pad_y = bh * padding

    cx1 = max(0, int(x1 - pad_x))
    cy1 = max(0, int(y1 - pad_y))
    cx2 = min(img_w, int(x2 + pad_x))
    cy2 = min(img_h, int(y2 + pad_y))

    if cx2 <= cx1 or cy2 <= cy1:
        return None

    return image[cy1:cy2, cx1:cx2]


# =============================================================================
# FRACTURE PIPELINE
# =============================================================================

class FracturePipeline:
    """
    Full 4-stage wrist fracture detection pipeline.

    Wraps YOLO detector (Stage 1) and DenseNet-121 classifier (Stage 2)
    into a single interface. Handles model loading, inference, crop
    extraction, decision fusion, and annotation.

    Parameters
    ----------
    region    : 'wrist' or 'elbow'. Currently Stage 2 only for wrist.
    yolo_conf : YOLO confidence threshold for detections.
    device    : 'cuda', 'cpu', or None for auto-detect.

    Example
    -------
    pipeline = FracturePipeline(region='wrist')
    annotated_img, report = pipeline.run(raw_bgr_image)
    """

    def __init__(
        self,
        region:    str = "wrist",
        yolo_conf: float = 0.25,
        device:    Optional[str] = None,
    ) -> None:
        self.region    = region
        self.yolo_conf = yolo_conf
        self.device    = self._resolve_device(device)

        self._yolo_model       = None
        self._classifier_model = None
        self._classifier_transform = self._build_classifier_transform()

        log.info(
            "FracturePipeline initialised | region=%s device=%s",
            region, self.device,
        )

    # ── Setup ──────────────────────────────────────────────────────────────

    @staticmethod
    def _resolve_device(device: Optional[str]) -> torch.device:
        if device is not None:
            return torch.device(device)
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    @staticmethod
    def _build_classifier_transform() -> transforms.Compose:
        """
        Build DenseNet-121 inference transform.
        Matches training: grayscale, [-1024, 1024] range, 224×224.
        """
        return transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),                       # [0, 1]
            transforms.Normalize(mean=[0.5], std=[0.5]), # [-1, 1]
            transforms.Lambda(lambda x: x * 1024),      # [-1024, 1024]
        ])

    def _load_yolo(self) -> None:
        """Lazy-load YOLO model on first inference call."""
        if self._yolo_model is not None:
            return

        from ultralytics import YOLO

        weights = WEIGHT_MAP["yolo"][self.region]
        if not weights.exists():
            raise FileNotFoundError(
                f"YOLO weights not found: {weights}\n"
                f"Train first: uv run python scripts/train_wrist.py"
            )
        self._yolo_model = YOLO(str(weights))
        log.info("YOLO loaded : %s", weights.name)

    def _load_classifier(self) -> bool:
        """
        Lazy-load DenseNet-121 classifier.

        Returns
        -------
        True if classifier loaded successfully, False if not available.
        """
        if self._classifier_model is not None:
            return True

        weights = WEIGHT_MAP["classifier"].get(self.region)
        if weights is None or not weights.exists():
            log.warning(
                "Classifier weights not found for region '%s'. "
                "Stage 2 will be skipped — YOLO only.",
                self.region,
            )
            return False

        try:
            import torchxrayvision as xrv
        except ImportError:
            log.warning(
                "torchxrayvision not installed. Stage 2 skipped.\n"
                "Install: uv add torchxrayvision"
            )
            return False

        backbone = xrv.models.DenseNet(weights="densenet121-res224-all")
        model    = XRayDenseNet121(backbone)

        ckpt = torch.load(str(weights), map_location=self.device)
        model.load_state_dict(ckpt["model_state"])
        model.eval()
        model.to(self.device)

        self._classifier_model = model
        log.info(
            "DenseNet-121 loaded : %s (epoch %d, AUC=%.4f)",
            weights.name, ckpt["epoch"], ckpt["val_auc"],
        )
        return True

    # ── Stage 2 crop classifier ───────────────────────────────────────────

    @torch.no_grad()
    def _classify_crop(self, crop_bgr: np.ndarray) -> float:
        """
        Run DenseNet-121 on a single cropped bone region.

        Parameters
        ----------
        crop_bgr : BGR crop array.

        Returns
        -------
        Fracture probability (0.0–1.0).
        """
        # Convert BGR → grayscale PIL
        gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY)
        pil  = Image.fromarray(gray).convert("L")

        tensor = self._classifier_transform(pil)
        tensor = tensor.unsqueeze(0).to(self.device)  # (1, 1, 224, 224)

        logits = self._classifier_model(tensor)
        probs  = torch.softmax(logits, dim=1)
        return float(probs[0, 1].cpu())  # fracture probability

    # ── Main pipeline ─────────────────────────────────────────────────────

    def run(
        self,
        image_bgr: np.ndarray,
    ) -> tuple[np.ndarray, dict]:
        """
        Run the full 4-stage fracture detection pipeline on a raw X-ray.

        Parameters
        ----------
        image_bgr : Raw BGR numpy array — no preprocessing applied.
                    CLAHE is applied to the display image only.

        Returns
        -------
        (annotated_display_image, report_dict)

        annotated_display_image : CLAHE-enhanced BGR with boxes + banner.
        report_dict             : Structured JSON-serialisable report.
        """
        t_start = time.time()

        self._load_yolo()
        classifier_available = self._load_classifier()

        # ── Stage 1 — YOLO detection ──────────────────────────────────────
        yolo_results = self._yolo_model.predict(
            source  = image_bgr,
            conf    = self.yolo_conf,
            imgsz   = 1024,
            device  = self.device.index if self.device.type == "cuda" else "cpu",
            verbose = False,
        )

        result = yolo_results[0]
        boxes  = result.boxes

        yolo_detections = []
        if boxes is not None and len(boxes) > 0:
            for box in boxes:
                conf = float(box.conf[0])
                x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
                yolo_detections.append({
                    "confidence": round(conf, 4),
                    "bbox":       [round(x1, 1), round(y1, 1),
                                   round(x2, 1), round(y2, 1)],
                    "source":     "yolo",
                })

        # ── Stage 2 — DenseNet-121 classifier ─────────────────────────────
        classifier_results = []
        final_detections   = []
        stage_used         = 1

        if classifier_available:

            # Case A — high confidence detections → pass directly
            high_conf = [
                d for d in yolo_detections
                if d["confidence"] >= YOLO_HIGH_CONF
            ]
            final_detections.extend(high_conf)

            # Case B — uncertain detections → verify with classifier
            uncertain = [
                d for d in yolo_detections
                if YOLO_LOW_CONF <= d["confidence"] < YOLO_HIGH_CONF
            ]
            for det in uncertain:
                stage_used = 2
                crop = extract_crop(image_bgr, *det["bbox"])
                if crop is None:
                    continue
                prob = self._classify_crop(crop)
                classifier_results.append({
                    "bbox":             det["bbox"],
                    "yolo_confidence":  det["confidence"],
                    "classifier_prob":  round(prob, 4),
                    "verdict":          "fracture" if prob > CLASSIFIER_THRESH else "normal",
                })
                if prob > CLASSIFIER_THRESH:
                    final_detections.append({
                        "confidence": round(prob, 4),
                        "bbox":       det["bbox"],
                        "source":     "classifier",
                    })

            # Case C — nothing detected → run classifier on full image
            if not yolo_detections:
                stage_used = 2
                h, w = image_bgr.shape[:2]
                full_crop = extract_crop(
                    image_bgr,
                    w * 0.1, h * 0.1,   # slight inset to remove borders
                    w * 0.9, h * 0.9,
                    padding=0.0,
                )
                if full_crop is not None:
                    prob = self._classify_crop(full_crop)
                    classifier_results.append({
                        "bbox":             [w*0.1, h*0.1, w*0.9, h*0.9],
                        "yolo_confidence":  0.0,
                        "classifier_prob":  round(prob, 4),
                        "verdict":          "fracture" if prob > CLASSIFIER_THRESH else "normal",
                    })
                    if prob > CLASSIFIER_THRESH:
                        final_detections.append({
                            "confidence": round(prob, 4),
                            "bbox":       [w*0.1, h*0.1, w*0.9, h*0.9],
                            "source":     "classifier_fullimg",
                        })

        else:
            # No classifier — use YOLO detections directly
            final_detections = yolo_detections

        # ── Stage 3 — Decision fusion ──────────────────────────────────────
        max_yolo_conf      = max(
            (d["confidence"] for d in yolo_detections), default=0.0
        )
        max_classifier_prob = max(
            (r["classifier_prob"] for r in classifier_results), default=0.0
        )

        if not final_detections:
            clinical_output = "NO_FRACTURE_DETECTED"
            refer           = False
        elif max(d["confidence"] for d in final_detections) < REFER_THRESHOLD:
            clinical_output = "LOW_CONFIDENCE_FINDING"
            refer           = True
        else:
            clinical_output = "FRACTURE_DETECTED"
            refer           = True

        elapsed_ms = round((time.time() - t_start) * 1000, 1)

        # ── Stage 4 — Annotated output ────────────────────────────────────
        display_img = apply_clahe(result.orig_img.copy())
        annotated   = draw_annotations(
            display_img, final_detections, clinical_output, stage_used
        )

        # ── Report ────────────────────────────────────────────────────────
        report = {
            "timestamp":             datetime.utcnow().isoformat() + "Z",
            "region":                self.region,
            "yolo_model":            WEIGHT_MAP["yolo"][self.region].name,
            "classifier_model":      (
                WEIGHT_MAP["classifier"][self.region].name
                if WEIGHT_MAP["classifier"].get(self.region)
                else None
            ),
            "yolo_conf_threshold":   self.yolo_conf,
            "stage_used":            stage_used,
            "yolo_detections":       yolo_detections,
            "classifier_results":    classifier_results,
            "final_detections":      final_detections,
            "detection_count":       len(final_detections),
            "max_yolo_confidence":   round(max_yolo_conf, 4),
            "max_classifier_prob":   round(max_classifier_prob, 4),
            "clinical_output":       clinical_output,
            "refer_to_radiologist":  refer,
            "inference_ms":          elapsed_ms,
            "disclaimer": (
                "AI assistance only. Not for primary diagnosis. "
                "Refer to qualified radiologist for interpretation."
            ),
        }

        return annotated, report


# =============================================================================
# CLI — single image inference
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run full 4-stage fracture detection pipeline on a single X-ray.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--image",  required=True,
                   help="Path to input X-ray image (JPG or PNG).")
    p.add_argument("--region", default="wrist", choices=["wrist", "elbow"],
                   help="Body region.")
    p.add_argument("--conf",   type=float, default=0.25,
                   help="YOLO confidence threshold.")
    p.add_argument("--show",   action="store_true",
                   help="Display annotated result.")
    return p.parse_args()


def main() -> None:
    logging.basicConfig(
        level   = logging.INFO,
        format  = "%(asctime)s [%(levelname)s] %(message)s",
        datefmt = "%H:%M:%S",
    )

    args       = parse_args()
    image_path = Path(args.image).resolve()

    if not image_path.exists():
        log.error("Image not found: %s", image_path)
        return

    image = cv2.imread(str(image_path))
    if image is None:
        log.error("Could not read image: %s", image_path)
        return

    pipeline   = FracturePipeline(region=args.region, yolo_conf=args.conf)
    annotated, report = pipeline.run(image)

    # Save outputs
    OUTPUTS_IMAGES.mkdir(parents=True, exist_ok=True)
    OUTPUTS_REPORTS.mkdir(parents=True, exist_ok=True)

    out_img    = OUTPUTS_IMAGES  / f"{image_path.stem}_{args.region}_pipeline.jpg"
    out_report = OUTPUTS_REPORTS / f"{image_path.stem}_{args.region}_pipeline.json"

    cv2.imwrite(str(out_img), annotated)
    out_report.write_text(json.dumps(report, indent=2), encoding="utf-8")

    log.info("=" * 55)
    log.info("RESULT          : %s", report["clinical_output"])
    log.info("Stage used      : %d", report["stage_used"])
    log.info("YOLO detections : %d", len(report["yolo_detections"]))
    log.info("Classifier runs : %d", len(report["classifier_results"]))
    log.info("Inference time  : %.0f ms", report["inference_ms"])
    log.info("Annotated image : %s", out_img)
    log.info("JSON report     : %s", out_report)
    log.info("=" * 55)

    if args.show:
        cv2.imshow("Fracture Pipeline", annotated)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()