"""
demo.py
=======
Pediatric Fracture Detection System — Demo UI

Streamlit-based demo interface for the diagnostic centre presentation.

USAGE
-----
    uv run streamlit run scripts/demo.py

CLAHE NOTE
----------
CLAHE is applied to the OUTPUT display image only.
Model inference always runs on the raw input image to match training.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO

# =============================================================================
# PATHS
# =============================================================================

PROJECT_ROOT   = Path(__file__).resolve().parent.parent
MODEL_REGISTRY = PROJECT_ROOT / "model_registry"
RUNS_DIR       = PROJECT_ROOT / "runs"
OUTPUTS_DIR    = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUTS_DIR / "images").mkdir(exist_ok=True)
(OUTPUTS_DIR / "reports").mkdir(exist_ok=True)

WEIGHT_MAP = {
    "wrist": MODEL_REGISTRY / "wrist" / "pediatric" / "wrist_ped_v1.pt",
    "elbow": MODEL_REGISTRY / "elbow" / "pediatric" / "elbow_ped_v1.pt",
}

RESULTS_CSV = {
    "wrist": RUNS_DIR / "wrist" / "wrist_v1" / "results.csv",
    "elbow": RUNS_DIR / "elbow" / "elbow_v1" / "results.csv",
}

MODEL_METRICS = {
    "wrist": {
        "precision": 0.856,
        "recall":    0.752,
        "mAP50":     0.843,
        "mAP50_95":  0.429,
        "inference": "5.0ms",
        "dataset":   "GRAZPEDWRI-DX + FracAtlas",
        "images":    "21,865",
        "epochs":    48,
    },
    "elbow": {
        "precision": 0.450,
        "recall":    0.528,
        "mAP50":     0.442,
        "mAP50_95":  0.198,
        "inference": "4.8ms",
        "dataset":   "PediaSHF-DX",
        "images":    "10,325",
        "epochs":    80,
    },
}

REFER_THRESHOLD = 0.35

# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title  = "Pediatric Fracture Detection",
    page_icon   = "🦴",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# =============================================================================
# CUSTOM CSS
# =============================================================================

st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: inherit;
    }
    .sub-title {
        font-size: 1rem;
        color: inherit; opacity: 0.7;
        margin-top: -0.5rem;
        margin-bottom: 1.5rem;
    }
    .result-detected {
        background: #ffebee;
        border: 2px solid #f44336;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
        font-size: 1.4rem;
        font-weight: 700;
        color: #c62828;
    }
    .result-clear {
        background: #e8f5e9;
        border: 2px solid #4caf50;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
        font-size: 1.4rem;
        font-weight: 700;
        color: #2e7d32;
    }
    .result-low {
        background: #fff3e0;
        border: 2px solid #ff9800;
        border-radius: 10px;
        padding: 1.2rem;
        text-align: center;
        font-size: 1.4rem;
        font-weight: 700;
        color: #e65100;
    }
    .disclaimer {
        background: #fff8e1;
        border: 1px solid #ffc107;
        border-radius: 8px;
        padding: 0.8rem;
        font-size: 0.82rem;
        color: #5d4037;
        text-align: center;
        margin-top: 1rem;
    }
    .metric-box {
        background: #f5f7fa;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        border-left: 4px solid #2196F3;
        margin-bottom: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

# =============================================================================
# HELPERS
# =============================================================================

@st.cache_resource
def load_model(region: str) -> YOLO:
    """Load and cache YOLO model — only loaded once per session."""
    weights = WEIGHT_MAP[region]
    if not weights.exists():
        st.error(f"Model weights not found: {weights}\n"
                 f"Run: uv run python scripts/train_{region}.py")
        st.stop()
    return YOLO(str(weights))


def apply_clahe(img_bgr: np.ndarray) -> np.ndarray:
    """
    Apply CLAHE enhancement for display only.
    Converts to LAB, enhances L channel, converts back to BGR.
    clipLimit=1.5 — gentle enhancement, not aggressive.
    """
    if len(img_bgr.shape) == 2:
        # Grayscale
        clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
        return clahe.apply(img_bgr)

    lab   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l)
    enhanced   = cv2.merge([l_enhanced, a, b])
    return cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)


def draw_annotations(
    img_bgr:    np.ndarray,
    detections: list,
    clinical_output: str,
) -> np.ndarray:
    """
    Draw bounding boxes, labels, status banner and watermark on image.
    Input: CLAHE-enhanced BGR image.
    """
    img = img_bgr.copy()
    img_h, img_w = img.shape[:2]

    # Draw each detection box
    for det in detections:
        x1, y1, x2, y2 = [int(v) for v in det["bbox"]]
        conf_val = det["confidence"]
        colour   = (0, 200, 0) if conf_val >= 0.5 else (0, 165, 255)

        cv2.rectangle(img, (x1, y1), (x2, y2), colour, 3)

        label = f"fracture {conf_val:.2f}"
        (tw, th), _ = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2
        )
        cv2.rectangle(img, (x1, y1 - th - 10), (x1 + tw + 6, y1), colour, -1)
        cv2.putText(
            img, label,
            (x1 + 3, y1 - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2,
        )

    # Status banner
    if clinical_output == "FRACTURE_DETECTED":
        banner_colour = (30, 30, 180)
    elif clinical_output == "LOW_CONFIDENCE_FINDING":
        banner_colour = (0, 140, 255)
    else:
        banner_colour = (30, 120, 30)

    (bw, bh), _ = cv2.getTextSize(
        clinical_output, cv2.FONT_HERSHEY_SIMPLEX, 0.9, 2
    )
    cv2.rectangle(img, (0, 0), (bw + 20, bh + 18), banner_colour, -1)
    cv2.putText(
        img, clinical_output,
        (10, bh + 9),
        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2,
    )

    # Watermark at bottom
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


def run_inference(
    image_array: np.ndarray,
    region:      str,
    conf:        float,
) -> tuple[np.ndarray, dict, float]:
    """
    Run fracture detection.

    Parameters
    ----------
    image_array : Raw BGR numpy array (no CLAHE — must match training)
    region      : 'wrist' or 'elbow'
    conf        : Confidence threshold

    Returns
    -------
    (annotated_display_image, report_dict, elapsed_ms)
    annotated_display_image: CLAHE-enhanced with boxes drawn
    """
    model = load_model(region)

    start = time.time()
    results = model.predict(
        source  = image_array,  # raw image — no CLAHE
        conf    = conf,
        imgsz   = 1024,
        device  = 0,
        verbose = False,
    )
    elapsed_ms = (time.time() - start) * 1000

    result     = results[0]
    boxes      = result.boxes
    detections = []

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

    max_conf = max((d["confidence"] for d in detections), default=0.0)

    if not detections:
        clinical_output = "NO_FRACTURE_DETECTED"
        refer = False
    elif max_conf < REFER_THRESHOLD:
        clinical_output = "LOW_CONFIDENCE_FINDING"
        refer = True
    else:
        clinical_output = "FRACTURE_DETECTED"
        refer = True

    # Apply CLAHE to display image only
    display_img = apply_clahe(result.orig_img.copy())

    # Draw annotations on CLAHE-enhanced image
    annotated = draw_annotations(display_img, detections, clinical_output)

    report = {
        "region":               region,
        "model":                WEIGHT_MAP[region].name,
        "conf_threshold":       conf,
        "inference_ms":         round(elapsed_ms, 1),
        "detections":           detections,
        "detection_count":      len(detections),
        "max_confidence":       round(max_conf, 4),
        "clinical_output":      clinical_output,
        "refer_to_radiologist": refer,
        "disclaimer":           (
            "AI assistance only. Not for primary diagnosis. "
            "Refer to qualified radiologist for interpretation."
        ),
    }

    return annotated, report, elapsed_ms


# =============================================================================
# SIDEBAR
# =============================================================================

def render_sidebar() -> tuple[str, float]:
    """Render sidebar controls. Returns (region, conf_threshold)."""
    st.sidebar.markdown("## Settings")

    region = st.sidebar.radio(
        "Body Region",
        options=["wrist", "elbow"],
        format_func=lambda x: f"{'Wrist / Forearm' if x == 'wrist' else 'Elbow'}",
        help="Select the anatomical region to analyse.",
    )

    conf = st.sidebar.slider(
        "Confidence Threshold",
        min_value = 0.10,
        max_value = 0.90,
        value     = 0.35,
        step      = 0.05,
        help      = "Detections below this threshold are ignored.",
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.markdown(
        "Pediatric fracture detection AI assistant. "
        "For wrist/forearm and elbow X-rays aged 0-18 years."
    )
    st.sidebar.markdown(
        "**Not for autonomous diagnosis.** "
        "All findings must be reviewed by a qualified radiologist."
    )

    return region, conf


# =============================================================================
# METRICS DASHBOARD
# =============================================================================

def render_metrics_dashboard() -> None:
    """Render model performance metrics for both regions."""
    st.markdown("---")
    st.markdown("## Model Performance")
    st.caption("Evaluated on held-out test sets not seen during training.")

    col1, col2 = st.columns(2)

    for col, region in zip([col1, col2], ["wrist", "elbow"]):
        m = MODEL_METRICS[region]
        label = "Wrist / Forearm" if region == "wrist" else "Elbow"

        with col:
            st.markdown(f"### {label} Model")

            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Precision",  f"{m['precision']:.1%}")
            mc2.metric("Recall",     f"{m['recall']:.1%}")
            mc3.metric("mAP50",      f"{m['mAP50']:.1%}")
            mc4.metric("Inference",  m["inference"])

            st.caption(
                f"Dataset: {m['dataset']} — {m['images']} images — "
                f"{m['epochs']} epochs"
            )

            # Training curves if available
            csv_path = RESULTS_CSV[region]
            if csv_path.exists():
                try:
                    df = pd.read_csv(csv_path)
                    df.columns = df.columns.str.strip()

                    if "metrics/mAP50(B)" in df.columns:
                        chart_data = pd.DataFrame({
                            "Epoch":     df.index + 1,
                            "mAP50":     df["metrics/mAP50(B)"],
                            "Precision": df["metrics/precision(B)"],
                            "Recall":    df["metrics/recall(B)"],
                        }).set_index("Epoch")

                        st.line_chart(
                            chart_data,
                            height = 200,
                            use_container_width = True,
                        )
                except Exception:
                    pass


# =============================================================================
# MAIN APP
# =============================================================================

def main() -> None:
    # Header
    st.markdown(
        '<p class="main-title">🦴 Pediatric Fracture Detection</p>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<p class="sub-title">AI-assisted wrist and elbow fracture detection '
        'for pediatric radiographs — Radiologist assistance tool</p>',
        unsafe_allow_html=True,
    )

    # Sidebar
    region, conf = render_sidebar()

    # Main layout
    upload_col, result_col = st.columns([1, 1], gap="large")

    with upload_col:
        st.markdown(f"### Upload X-Ray — {region.capitalize()}")
        uploaded = st.file_uploader(
            "Upload a pediatric wrist or elbow X-ray",
            type   = ["jpg", "jpeg", "png"],
            label_visibility = "collapsed",
        )

        if uploaded:
            file_bytes = np.frombuffer(uploaded.read(), np.uint8)
            raw_img    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if raw_img is None:
                st.error("Could not read image. Please upload a valid JPG or PNG.")
                st.stop()

            # Show original image (with gentle CLAHE for display)
            display_original = apply_clahe(raw_img.copy())
            st.image(
                cv2.cvtColor(display_original, cv2.COLOR_BGR2RGB),
                caption = f"Input: {uploaded.name}",
                use_container_width = True,
            )

            st.markdown(
                f"**Size:** {raw_img.shape[1]} × {raw_img.shape[0]} px  |  "
                f"**Region:** {region.capitalize()}  |  "
                f"**Conf threshold:** {conf:.2f}"
            )

    with result_col:
        if uploaded and raw_img is not None:
            st.markdown("### Detection Result")

            with st.spinner("Running fracture detection ..."):
                annotated, report, elapsed_ms = run_inference(
                    raw_img, region, conf
                )

            # Result banner
            clinical = report["clinical_output"]
            if clinical == "FRACTURE_DETECTED":
                st.markdown(
                    f'<div class="result-detected">'
                    f'⚠️ FRACTURE DETECTED<br>'
                    f'<span style="font-size:0.9rem;font-weight:400;">'
                    f'Max confidence: {report["max_confidence"]:.2f} | '
                    f'{len(report["detections"])} detection(s)</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            elif clinical == "LOW_CONFIDENCE_FINDING":
                st.markdown(
                    f'<div class="result-low">'
                    f'⚠️ LOW CONFIDENCE FINDING<br>'
                    f'<span style="font-size:0.9rem;font-weight:400;">'
                    f'Confidence below threshold — refer to radiologist</span>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="result-clear">'
                    '✓ NO FRACTURE DETECTED<br>'
                    '<span style="font-size:0.9rem;font-weight:400;">'
                    'No fracture-related findings above threshold</span>'
                    '</div>',
                    unsafe_allow_html=True,
                )

            st.markdown("<br>", unsafe_allow_html=True)

            # Annotated image
            st.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                caption = f"Result — CLAHE enhanced display | {elapsed_ms:.0f}ms inference",
                use_container_width = True,
            )

            # Refer to radiologist notice
            if report["refer_to_radiologist"]:
                st.warning(
                    "**Refer to radiologist** — This finding requires "
                    "review by a qualified radiologist before any clinical decision."
                )

            # Disclaimer
            st.markdown(
                '<div class="disclaimer">'
                'AI assistance only. Not for primary diagnosis. '
                'All findings must be reviewed by a qualified radiologist.'
                '</div>',
                unsafe_allow_html=True,
            )

            # JSON Report expander
            with st.expander("View Full JSON Report"):
                st.json(report)

            # Download buttons
            dl_col1, dl_col2 = st.columns(2)

            with dl_col1:
                _, img_encoded = cv2.imencode(".jpg", annotated)
                st.download_button(
                    label     = "Download Annotated Image",
                    data      = img_encoded.tobytes(),
                    file_name = f"{Path(uploaded.name).stem}_{region}_result.jpg",
                    mime      = "image/jpeg",
                )

            with dl_col2:
                st.download_button(
                    label     = "Download JSON Report",
                    data      = json.dumps(report, indent=2),
                    file_name = f"{Path(uploaded.name).stem}_{region}_report.json",
                    mime      = "application/json",
                )

        else:
            st.info(
                "Upload an X-ray image on the left to run fracture detection."
            )
            st.markdown("""
            **How to use:**
            1. Select the body region in the sidebar (Wrist or Elbow)
            2. Adjust confidence threshold if needed
            3. Upload a pediatric X-ray image
            4. View the detection result and download the report

            **Supported regions:**
            - Wrist / Distal Forearm (ages 0-18)
            - Elbow — Supracondylar fractures (ages 0-18)
            """)

    # Metrics dashboard
    render_metrics_dashboard()


if __name__ == "__main__":
    main()