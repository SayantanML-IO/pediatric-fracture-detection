"""
run_inference.py
================
Pediatric Fracture Detection — Demo Inference Script

Runs a single X-ray image through the wrist or elbow fracture
detector and saves an annotated output image + JSON report.

USAGE
-----
    uv run python scripts/run_inference.py --image path/to/xray.jpg --region wrist
    uv run python scripts/run_inference.py --image path/to/xray.jpg --region elbow
    uv run python scripts/run_inference.py --image path/to/xray.jpg --region wrist --conf 0.35

FLAGS
-----
    --image   : Path to input X-ray image (JPG or PNG)
    --region  : 'wrist' or 'elbow'
    --conf    : Confidence threshold (default 0.35)
    --show    : Display result image after inference

OUTPUT
------
    outputs/images/{stem}_result.jpg   ← annotated X-ray
    outputs/reports/{stem}_report.json ← structured JSON report
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import datetime
from pathlib import Path

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("run_inference")

# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_REGISTRY = PROJECT_ROOT / "model_registry"
OUTPUTS_IMAGES  = PROJECT_ROOT / "outputs" / "images"
OUTPUTS_REPORTS = PROJECT_ROOT / "outputs" / "reports"

WEIGHT_MAP = {
    "wrist": MODEL_REGISTRY / "wrist" / "pediatric" / "wrist_ped_v1.pt",
    "elbow": MODEL_REGISTRY / "elbow" / "pediatric" / "elbow_ped_v1.pt",
}

# Clinical confidence threshold — below this always refer to radiologist
REFER_THRESHOLD = 0.35

# =============================================================================
# ARGUMENT PARSER
# =============================================================================

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Run fracture detection inference on a single X-ray.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--image",  required=True,
                   help="Path to input X-ray image (JPG or PNG).")
    p.add_argument("--region", required=True, choices=["wrist", "elbow"],
                   help="Body region — selects the correct model.")
    p.add_argument("--conf",   type=float, default=0.35,
                   help="Confidence threshold for detections.")
    p.add_argument("--show",   action="store_true",
                   help="Display annotated result after inference.")
    return p.parse_args()

# =============================================================================
# INFERENCE
# =============================================================================

def run_inference(
    image_path: Path,
    region:     str,
    conf:       float,
    show:       bool,
) -> dict:
    """
    Run fracture detection on a single image.

    Parameters
    ----------
    image_path : Path to input X-ray image.
    region     : 'wrist' or 'elbow'
    conf       : Confidence threshold.
    show       : Display result image.

    Returns
    -------
    Report dict written to outputs/reports/.
    """
    from ultralytics import YOLO
    import cv2

    # Resolve weights
    weights = WEIGHT_MAP[region]
    if not weights.exists():
        log.error("Model weights not found: %s", weights)
        log.error("Train first: uv run python scripts/train_%s.py", region)
        sys.exit(1)

    if not image_path.exists():
        log.error("Image not found: %s", image_path)
        sys.exit(1)

    # Create output directories
    OUTPUTS_IMAGES.mkdir(parents=True, exist_ok=True)
    OUTPUTS_REPORTS.mkdir(parents=True, exist_ok=True)

    log.info("=" * 55)
    log.info("FRACTURE DETECTION INFERENCE")
    log.info("Image:   %s", image_path.name)
    log.info("Region:  %s", region)
    log.info("Model:   %s", weights.name)
    log.info("Conf:    %.2f", conf)
    log.info("=" * 55)

    # Load model
    model = YOLO(str(weights))

    # Run inference
    results = model.predict(
        source  = str(image_path),
        conf    = conf,
        imgsz   = 1024,
        device  = 0,
        verbose = False,
        save    = False,        # we handle saving ourselves
    )

    result = results[0]

    # Extract detections
    boxes       = result.boxes
    detections  = []
    has_fracture = False

    if boxes is not None and len(boxes) > 0:
        for box in boxes:
            confidence = float(box.conf[0])
            x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
            detections.append({
                "class":      "fracture",
                "confidence": round(confidence, 4),
                "bbox":       [round(x1, 1), round(y1, 1),
                               round(x2, 1), round(y2, 1)],
            })
            if confidence >= conf:
                has_fracture = True

    # Clinical decision
    max_conf = max((d["confidence"] for d in detections), default=0.0)

    if not detections:
        clinical_output = "NO_FRACTURE_DETECTED"
        refer           = False
    elif max_conf < REFER_THRESHOLD:
        clinical_output = "LOW_CONFIDENCE_FINDING"
        refer           = True
    else:
        clinical_output = "FRACTURE_DETECTED"
        refer           = True      # always refer — AI assistance only

    # Build annotated image
    img = result.orig_img.copy()
    img_h, img_w = img.shape[:2]

    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        conf_val = det["confidence"]

        # Box colour — green if confident, orange if borderline
        colour = (0, 200, 0) if conf_val >= 0.5 else (0, 165, 255)
        thickness = 3

        cv2.rectangle(img, (x1, y1), (x2, y2), colour, thickness)

        # Label
        label = f"fracture {conf_val:.2f}"
        font_scale = 0.8
        font_thick = 2
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, font_thick
        )
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1), colour, -1)
        cv2.putText(
            img, label,
            (x1 + 2, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale, (0, 0, 0), font_thick,
        )

    # Watermark
    watermark = "AI ASSIST ONLY - NOT FOR PRIMARY DIAGNOSIS"
    (ww, wh), _ = cv2.getTextSize(
        watermark, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
    )
    cv2.rectangle(
        img,
        (img_w // 2 - ww // 2 - 8, img_h - wh - 16),
        (img_w // 2 + ww // 2 + 8, img_h - 4),
        (40, 40, 40), -1,
    )
    cv2.putText(
        img, watermark,
        (img_w // 2 - ww // 2, img_h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6, (255, 255, 255), 2,
    )

    # Status banner
    banner_colour = (0, 60, 0) if not has_fracture else (0, 0, 140)
    banner_text   = f"  {clinical_output}  "
    (bw, bh), _   = cv2.getTextSize(
        banner_text, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 2
    )
    cv2.rectangle(img, (0, 0), (bw + 16, bh + 16), banner_colour, -1)
    cv2.putText(
        img, banner_text,
        (8, bh + 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        1.0, (255, 255, 255), 2,
    )

    # Save annotated image
    out_img_path = OUTPUTS_IMAGES / f"{image_path.stem}_{region}_result.jpg"
    cv2.imwrite(str(out_img_path), img)
    log.info("Annotated image: %s", out_img_path)

    if show:
        cv2.imshow("Fracture Detection", img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    # Build JSON report
    report = {
        "timestamp":        datetime.utcnow().isoformat() + "Z",
        "image":            str(image_path),
        "region":           region,
        "model":            weights.name,
        "conf_threshold":   conf,
        "detections":       detections,
        "detection_count":  len(detections),
        "max_confidence":   round(max_conf, 4),
        "clinical_output":  clinical_output,
        "refer_to_radiologist": refer,
        "disclaimer": (
            "AI assistance only. Not for primary diagnosis. "
            "Refer to qualified radiologist for interpretation."
        ),
    }

    out_report_path = OUTPUTS_REPORTS / f"{image_path.stem}_{region}_report.json"
    out_report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    log.info("JSON report:     %s", out_report_path)

    # Print summary
    log.info("=" * 55)
    log.info("RESULT: %s", clinical_output)
    log.info("Detections: %d | Max confidence: %.2f", len(detections), max_conf)
    log.info("Refer to radiologist: %s", refer)
    log.info("=" * 55)

    return report


# =============================================================================
# ENTRY POINT
# =============================================================================

def main() -> None:
    args  = parse_args()
    image = Path(args.image).resolve()
    run_inference(
        image_path = image,
        region     = args.region,
        conf       = args.conf,
        show       = args.show,
    )


if __name__ == "__main__":
    main()