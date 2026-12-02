# Soup Backend: multi-LoRA service

Service for the Kaggle hackathon "Soup Backend: multi-LoRA": trains many LoRA adapters on one frozen Qwen3-0.6B
in shared iterations. Start with `bash run.sh` (HTTP API on 127.0.0.1:8000).

- `engine.py` — shared multi-LoRA forward/backward, per-adapter loss normalisation, fp16 loss scale, clip and AdamW
- `worker.py` — one process per GPU: admission, deadline-aware token budget, adapter export
- `server.py` — FastAPI endpoints, tokens, dispatch to GPUs
- `data.py` — job validation, Soup-identical formatting (soup-cli 0.78.0)
