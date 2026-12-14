#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

GOAT_BENCH=0
for arg in "$@"; do
    case "$arg" in
        --goat-bench) GOAT_BENCH=1 ;;
        *) echo "unknown flag: $arg" >&2; exit 1 ;;
    esac
done
# no flag = everything
[ $# -gt 0 ] || GOAT_BENCH=1

source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${ENV_MAIN:-memfrontier}"
[ -f .env ] && { set -a; source .env; set +a; }

if [ "$GOAT_BENCH" -eq 1 ]; then
    # Google drive -> data/goat_bench/
    if [ -d data/goat_bench/hm3d/v1/val_unseen/content ]; then
        echo "GOAT-Bench episodes present, skipping"
    else
        mkdir -p data/downloads
        [ -f data/downloads/goat-bench.zip ] || gdown 1N0UbpXK3v7oTphC4LoDqlNeMHbrwkbPe -O data/downloads/goat-bench.zip
        rm -rf data/downloads/goat_extract
        unzip -q data/downloads/goat-bench.zip -d data/downloads/goat_extract
        mv data/downloads/goat_extract/data/datasets/goat_bench data/goat_bench   # zip has an extra data/datasets/ level
        rm -rf data/downloads
    fi

    # HM3D v0.2 val scenes
    if [ -f data/scene_datasets/hm3d/hm3d_annotated_basis.scene_dataset_config.json ]; then
        echo "HM3D scenes present, skipping"
    else
        : "${MATTERPORT_TOKEN_ID:?set MATTERPORT_TOKEN_ID in .env}"
        : "${MATTERPORT_TOKEN_SECRET:?set MATTERPORT_TOKEN_SECRET in .env}"
        python -m habitat_sim.utils.datasets_download \
            --username "$MATTERPORT_TOKEN_ID" --password "$MATTERPORT_TOKEN_SECRET" \
            --uids hm3d_val_v0.2 --data-path data/
    fi

    # replace the downloader's symlink (scene_datasets/hm3d -> versioned_data/...) with the real folder
    if [ -L data/scene_datasets/hm3d ]; then
        target="$(readlink -f data/scene_datasets/hm3d)"
        rm data/scene_datasets/hm3d
        mv "$target" data/scene_datasets/hm3d
        rm -rf data/versioned_data
    fi
fi

echo "Dataset setup successful."
