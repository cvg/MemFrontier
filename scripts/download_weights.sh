#!/bin/bash
# Model weights -> model_weights/ (FrontierNet UNet; the DD-PPO PointNav weights are committed in the repo).
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p model_weights

[ -f model_weights/rgbd_11cls.pth ] || gdown 11SugqEg3LR2voKdLvq9Xe_zch10ek006 -O model_weights/rgbd_11cls.pth
