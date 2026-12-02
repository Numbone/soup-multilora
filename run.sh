#!/usr/bin/env bash
# Starts the multi-LoRA training service on 127.0.0.1:8000. Network is used only before readiness.
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

if [ "${SOUP_SKIP_PIP:-0}" != "1" ]; then
  # torch comes from the Kaggle image; torchao 0.10 from the image breaks PEFT's LoRA, so it is removed.
  pip install -q --no-input 'soup-cli[train]==0.78.0' 'transformers==5.25.0' 'peft==0.22.0' \
    'safetensors==0.8.0' 'fastapi==0.165.0' 'uvicorn==0.55.0'
  pip uninstall -y -q torchao || true
fi

export SOUP_MODEL_NAME=Qwen/Qwen3-0.6B
export SOUP_MODEL_PATH=$(python -c "from huggingface_hub import snapshot_download as s; print(s('Qwen/Qwen3-0.6B'))")
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
exec python server.py
