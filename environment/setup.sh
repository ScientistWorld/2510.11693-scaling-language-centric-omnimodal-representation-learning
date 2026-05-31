#!/bin/bash
# Install Python packages into the container overlay.
#
# This script is run by the system on the login node (which has internet)
# inside the container with a persistent overlay. Changes persist across
# job submissions without rebuilding the container.
#
# Put ALL pip installs here, NOT in container.def.
# Only use container.def for the base Docker image and apt-get packages.
#
# IMPORTANT: Install into the SYSTEM Python, not a virtual environment.
# The overlay may be recreated on container rebuilds — a venv inside
# it will be lost and all subsequent jobs will fail.
# Use: uv pip install --system <packages>
# Do NOT create a venv (python -m venv, virtualenv, etc.).

set -e

if ! command -v uv >/dev/null 2>&1; then
  python -m pip install --break-system-packages uv
fi

uv pip install --system \
  "torch>=2.3" \
  "torchvision>=0.18" \
  "transformers>=4.51.0" \
  "accelerate>=0.33.0" \
  "peft>=0.12.0" \
  "datasets>=2.20.0" \
  "pandas>=2.2.0" \
  "pyarrow>=16.0.0" \
  "pillow>=10.0.0" \
  "tqdm>=4.66.0" \
  "numpy>=1.26.0" \
  "qwen-vl-utils>=0.0.8"
