---
title: Pediatric Fracture Detection
emoji: 🦴
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
license: mit
---

# 🦴 Pediatric Fracture Detection

AI-assisted wrist and elbow fracture detection for pediatric radiographs.

## Pipeline

- **Stage 1** — YOLOv11s object detector (mAP50 = 84.3%)
- **Stage 2** — DenseNet-121 classifier (AUC = 0.9993, accuracy = 98.96%)
- **Stage 3** — Decision fusion
- **Stage 4** — Annotated output with clinical report

## Usage

Upload a pediatric wrist or elbow X-ray (JPG/PNG) and the system will detect fractures using the 2-stage pipeline.

## Disclaimer

AI assistance only. Not for primary diagnosis. All findings must be reviewed by a qualified radiologist.
