#!/bin/bash
PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Default local model
MODEL="${1:-qwen3-vl-4b-instruct-local}"
shift || true

tmux new-session -d -s vlm
tmux send-keys -t vlm "cd $PROJ_DIR && set -a && source .env && set +a" C-m
tmux send-keys -t vlm "conda activate memfrontier_local_vlm" C-m
tmux send-keys -t vlm "python -m server.vlm_server --model $MODEL $*" C-m
