#!/bin/bash
PROJ_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

tmux new-session -d -s sam3
tmux send-keys -t sam3 "cd $PROJ_DIR && set -a && source .env && set +a" C-m
tmux send-keys -t sam3 "conda activate memfrontier" C-m
tmux send-keys -t sam3 "python -m server.sam3_server" C-m
