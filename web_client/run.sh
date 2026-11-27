#!/usr/bin/env bash
#
# Start the ABot-World Real-time Interactive World Model Gradio server
#
# Usage:
#   bash web_client/run.sh              # default GPU 0
#   CUDA_ID=0 bash web_client/run.sh    # select a GPU
#   DEBUG=1 bash web_client/run.sh      # frontend debug mode (do not load the model)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

export CUDA_VISIBLE_DEVICES="${CUDA_ID:-0}"

# Frontend debug mode: do not load the model, run the UI only
# export ABOTWORLD_DEBUG_FRONTEND=1
export ABOTWORLD_DEBUG_FRONTEND=0

# RAM hygiene (same defaults app.py applies; see abot_world/iris/utils/memory_hygiene.py)
export MALLOC_ARENA_MAX="${MALLOC_ARENA_MAX:-2}"
export TORCHINDUCTOR_COMPILE_THREADS="${TORCHINDUCTOR_COMPILE_THREADS:-4}"

echo "=== ABot-World Streaming UI ==="
echo "  GPU:  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"
echo "  Root: $PROJECT_ROOT"
echo "================================="

cd "$PROJECT_ROOT"
python web_client/app.py
