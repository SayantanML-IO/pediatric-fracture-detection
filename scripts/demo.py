"""
demo.py
=======
Pediatric Fracture Detection System — Demo UI (v2)

Streamlit-based demo interface for the diagnostic centre presentation.

WHAT CHANGED FROM v1
---------------------
v1 ran YOLO only — single stage detection.
v2 uses the full FracturePipeline (pipeline.py):
    Stage 1 — YOLO wrist v1   (mAP50=84.3%)
    Stage 2 — DenseNet-121    (AUC=0.9993, acc=98.96%)
    Stage 3 — Decision fusion
    Stage 4 — Annotated output

The UI now shows:
    - Which stage produced the result (1 or 2)
    - YOLO detections count + classifier runs count
    - Classifier confidence when Stage 2 fired
    - Colour-coded boxes: green=YOLO high conf,
      orange=classifier-confirmed, blue=uncertain

CLAHE NOTE
----------
CLAHE is applied to the OUTPUT display image only.
Both YOLO and DenseNet-121 always run on the raw input image.

USAGE
-----
    uv run streamlit run scripts/demo.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

# =============================================================================
# PIPELINE IMPORT
# scripts/ is one level below project root — import pipeline dynamically
# =============================================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
_pipeline_path = PROJECT_ROOT / "scripts" / "pipeline.py"

spec   = importlib.util.spec_from_file_location("pipeline", _pipeline_path)
_mod   = importlib.util.module_from_spec(spec)
spec.loader.exec_module(_mod)
FracturePipeline = _mod.FracturePipeline

# =============================================================================
# PATHS
# =============================================================================

MODEL_REGISTRY = PROJECT_ROOT / "model_registry"
RUNS_DIR       = PROJECT_ROOT / "runs"
OUTPUTS_DIR    = PROJECT_ROOT / "outputs"
OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
(OUTPUTS_DIR / "images").mkdir(exist_ok=True)
(OUTPUTS_DIR / "reports").mkdir(exist_ok=True)

RESULTS_CSV = {
    "wrist": RUNS_DIR / "wrist" / "wrist_v1" / "results.csv",
    "elbow": RUNS_DIR / "elbow" / "elbow_v1" / "results.csv",
}

# =============================================================================
# MODEL METRICS
# =============================================================================

MODEL_METRICS = {
    "wrist": {
        "yolo_precision": 0.856,
        "yolo_recall":    0.752,
        "yolo_mAP50":     0.843,
        "yolo_mAP50_95":  0.429,
        "cls_accuracy":   0.9896,
        "cls_auc":        0.9993,
        "yolo_inference": "5.0ms",
        "cls_inference":  "~50ms",
        "dataset":        "GRAZPEDWRI-DX + FracAtlas",
        "images":         "21,865",
        "epochs":         48,
    },
    "elbow": {
        "yolo_precision": 0.450,
        "yolo_recall":    0.528,
        "yolo_mAP50":     0.442,
        "yolo_mAP50_95":  0.198,
        "cls_accuracy":   None,
        "cls_auc":        None,
        "yolo_inference": "4.8ms",
        "cls_inference":  "N/A",
        "dataset":        "PediaSHF-DX",
        "images":         "10,325",
        "epochs":         80,
    },
}

# =============================================================================
# PAGE CONFIG
# =============================================================================

st.set_page_config(
    page_title            = "Pediatric Fracture Detection",
    page_icon             = "🦴",
    layout                = "wide",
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
        color: inherit;
        opacity: 0.7;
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
    .stage-badge {
        background: #e3f2fd;
        border: 1px solid #1976d2;
        border-radius: 6px;
        padding: 0.4rem 0.8rem;
        font-size: 0.85rem;
        font-weight: 600;
        color: #0d47a1;
        display: inline-block;
        margin-bottom: 0.5rem;
    }
    .stage-badge-2 {
        background: #f3e5f5;
        border: 1px solid #7b1fa2;
        border-radius: 6px;
        padding: 0.4rem 0.8rem;
        font-size: 0.85rem;
        font-weight: 600;
        color: #4a148c;
        display: inline-block;
        margin-bottom: 0.5rem;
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
# PIPELINE CACHE
# =============================================================================

@st.cache_resource
def load_pipeline(region: str, conf: float) -> FracturePipeline:
    """
    Load and cache FracturePipeline — only initialised once per session.
    Both YOLO and DenseNet-121 are loaded at this point.
    """
    return FracturePipeline(region=region, yolo_conf=conf)


# =============================================================================
# SIDEBAR
# =============================================================================

def render_sidebar() -> tuple[str, float]:
    """Render sidebar controls. Returns (region, conf_threshold)."""
    st.sidebar.markdown("## Settings")

    region = st.sidebar.radio(
        "Body Region",
        options      = ["wrist", "elbow"],
        format_func  = lambda x: "Wrist / Forearm" if x == "wrist" else "Elbow",
        help         = "Select the anatomical region to analyse.",
    )

    conf = st.sidebar.slider(
        "YOLO Confidence Threshold",
        min_value = 0.10,
        max_value = 0.90,
        value     = 0.25,
        step      = 0.05,
        help      = (
            "YOLO detections below this threshold are sent to Stage 2 classifier. "
            "Detections above 0.5 go directly to output."
        ),
    )

    st.sidebar.markdown("---")
    st.sidebar.markdown("### Pipeline")
    st.sidebar.markdown(
        "**Stage 1** — YOLO wrist v1 (mAP50=84.3%)  \n"
        "**Stage 2** — DenseNet-121 (AUC=0.9993)  \n"
        "Wrist only. Elbow uses Stage 1 only."
    )
    st.sidebar.markdown("---")
    st.sidebar.markdown("### About")
    st.sidebar.markdown(
        "Pediatric fracture detection AI assistant. "
        "For wrist/forearm and elbow X-rays aged 0–18 years."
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
        m     = MODEL_METRICS[region]
        label = "Wrist / Forearm" if region == "wrist" else "Elbow"

        with col:
            st.markdown(f"### {label}")
            st.markdown("**Stage 1 — YOLO**")

            mc1, mc2, mc3, mc4 = st.columns(4)
            mc1.metric("Precision",  f"{m['yolo_precision']:.1%}")
            mc2.metric("Recall",     f"{m['yolo_recall']:.1%}")
            mc3.metric("mAP50",      f"{m['yolo_mAP50']:.1%}")
            mc4.metric("Inference",  m["yolo_inference"])

            if m["cls_accuracy"] is not None:
                st.markdown("**Stage 2 — DenseNet-121**")
                cc1, cc2 = st.columns(2)
                cc1.metric("Accuracy", f"{m['cls_accuracy']:.1%}")
                cc2.metric("AUC",      f"{m['cls_auc']:.4f}")
            else:
                st.caption("Stage 2 classifier not available for elbow.")

            st.caption(
                f"Dataset: {m['dataset']} — {m['images']} images — "
                f"{m['epochs']} epochs"
            )

            # Training curves from results.csv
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
                            height              = 200,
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
        'for pediatric radiographs — 2-stage pipeline: YOLO + DenseNet-121</p>',
        unsafe_allow_html=True,
    )

    region, conf = render_sidebar()

    upload_col, result_col = st.columns([1, 1], gap="large")

    with upload_col:
        st.markdown(f"### Upload X-Ray — {region.capitalize()}")
        uploaded = st.file_uploader(
            "Upload a pediatric wrist or elbow X-ray",
            type             = ["jpg", "jpeg", "png"],
            label_visibility = "collapsed",
        )

        if uploaded:
            file_bytes = np.frombuffer(uploaded.read(), np.uint8)
            raw_img    = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

            if raw_img is None:
                st.error("Could not read image. Please upload a valid JPG or PNG.")
                st.stop()

            # Display original with CLAHE enhancement
            # _mod is the pipeline module loaded dynamically at top of file
            display_original = _mod.apply_clahe(raw_img.copy())
            st.image(
                cv2.cvtColor(display_original, cv2.COLOR_BGR2RGB),
                caption             = f"Input: {uploaded.name}",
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

            with st.spinner("Running 2-stage fracture detection ..."):
                pipeline          = load_pipeline(region, conf)
                annotated, report = pipeline.run(raw_img)
                elapsed_ms        = report["inference_ms"]

            clinical    = report["clinical_output"]
            stage_used  = report["stage_used"]
            cls_results = report.get("classifier_results", [])

            # Stage badge
            if stage_used == 1:
                st.markdown(
                    '<span class="stage-badge">⚡ Stage 1 — YOLO direct detection</span>',
                    unsafe_allow_html=True,
                )
            else:
                cls_count = len(cls_results)
                st.markdown(
                    f'<span class="stage-badge-2">'
                    f'🔬 Stage 2 — DenseNet-121 verified ({cls_count} crop(s) classified)'
                    f'</span>',
                    unsafe_allow_html=True,
                )

            # Result banner
            if clinical == "FRACTURE_DETECTED":
                max_conf = report["max_yolo_confidence"]
                max_cls  = report["max_classifier_prob"]
                conf_str = (
                    f"Classifier prob: {max_cls:.2f}"
                    if stage_used == 2 and max_cls > 0
                    else f"YOLO conf: {max_conf:.2f}"
                )
                st.markdown(
                    f'<div class="result-detected">'
                    f'⚠️ FRACTURE DETECTED<br>'
                    f'<span style="font-size:0.9rem;font-weight:400;">'
                    f'{conf_str} | {report["detection_count"]} detection(s)'
                    f'</span></div>',
                    unsafe_allow_html=True,
                )
            elif clinical == "LOW_CONFIDENCE_FINDING":
                st.markdown(
                    '<div class="result-low">'
                    '⚠️ LOW CONFIDENCE FINDING<br>'
                    '<span style="font-size:0.9rem;font-weight:400;">'
                    'Confidence below threshold — refer to radiologist'
                    '</span></div>',
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    '<div class="result-clear">'
                    '✓ NO FRACTURE DETECTED<br>'
                    '<span style="font-size:0.9rem;font-weight:400;">'
                    'No fracture-related findings above threshold'
                    '</span></div>',
                    unsafe_allow_html=True,
                )

            st.markdown("<br>", unsafe_allow_html=True)

            # Annotated image
            st.image(
                cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB),
                caption             = (
                    f"Result — CLAHE display | {elapsed_ms:.0f}ms | "
                    f"Stage {stage_used} | "
                    f"YOLO:{len(report['yolo_detections'])} det | "
                    f"Classifier:{len(cls_results)} runs"
                ),
                use_container_width = True,
            )

            # Classifier detail — shown when Stage 2 fired
            if cls_results:
                with st.expander(f"Stage 2 Classifier Details ({len(cls_results)} crops)"):
                    for i, cr in enumerate(cls_results):
                        verdict_color = "🔴" if cr["verdict"] == "fracture" else "🟢"
                        st.markdown(
                            f"**Crop {i+1}** {verdict_color}  "
                            f"YOLO conf: `{cr['yolo_confidence']:.2f}` → "
                            f"DenseNet prob: `{cr['classifier_prob']:.4f}` → "
                            f"**{cr['verdict'].upper()}**"
                        )

            # Refer notice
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

            # JSON report
            with st.expander("View Full JSON Report"):
                st.json(report)

            # Downloads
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
            st.info("Upload an X-ray image on the left to run fracture detection.")
            st.markdown("""
            **How to use:**
            1. Select the body region in the sidebar (Wrist or Elbow)
            2. Adjust YOLO confidence threshold if needed
            3. Upload a pediatric X-ray image
            4. View the 2-stage detection result and download the report

            **Stage 1 — YOLO** scans the full X-ray for fractures.  
            **Stage 2 — DenseNet-121** verifies uncertain YOLO detections  
            and catches fractures YOLO missed entirely.

            **Supported regions:**
            - Wrist / Distal Forearm (ages 0-18) — 2-stage pipeline
            - Elbow — Supracondylar fractures (ages 0-18) — Stage 1 only
            """)

    render_metrics_dashboard()


if __name__ == "__main__":
    main()