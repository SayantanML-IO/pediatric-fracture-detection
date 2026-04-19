# =============================================================================
# Pediatric Fracture Detection — Hugging Face Spaces Docker Deployment
# =============================================================================
# Uses python:3.10-slim + standard PyTorch (GPU when available, CPU fallback).
# HF Spaces runs containers as non-root user (UID 1000) — handled below.
# =============================================================================

FROM python:3.10-slim

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Install uv
RUN pip install --no-cache-dir uv

# Create non-root user (HF Spaces requirement — runs as UID 1000)
RUN useradd -m -u 1000 user
USER user

ENV HOME=/home/user
WORKDIR $HOME/app

# Copy dependency files first for Docker layer caching
COPY --chown=user pyproject.toml uv.lock ./

# Install Python dependencies (standard PyTorch from PyPI — GPU/CPU auto-detect)
RUN uv sync --frozen --no-dev

# Copy rest of the project (model weights included via Git LFS)
COPY --chown=user . .

# Ensure outputs directory is writable at runtime
RUN mkdir -p outputs/images outputs/reports

# HF Spaces expects port 7860 by default
EXPOSE 7860

# Run Streamlit on port 7860 bound to all interfaces
CMD ["uv", "run", "streamlit", "run", "scripts/demo.py", \
     "--server.port=7860", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]
