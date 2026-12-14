#!/bin/bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

ENV_MAIN="${ENV_MAIN:-memfrontier}"
ENV_VLM="${ENV_VLM:-memfrontier_local_vlm}"
WITH_LOCAL_VLM=0
# headless habitat-sim (EGL) by default when there is no display, e.g. on a cluster
HEADLESS=0
[ -z "${DISPLAY:-}" ] && HEADLESS=1
for arg in "$@"; do
    case "$arg" in
        --local-vlm) WITH_LOCAL_VLM=1 ;;
        --headless) HEADLESS=1 ;;
        *) echo "unknown option: $arg" >&2; exit 1 ;;
    esac
done
HABITAT_SIM_PKGS="habitat-sim=0.3.3"
[ "$HEADLESS" -eq 1 ] && HABITAT_SIM_PKGS="$HABITAT_SIM_PKGS headless"

command -v conda >/dev/null || { echo "conda not found" >&2; exit 1; }
command -v cmake >/dev/null || { echo "cmake not found (needed for pywavemap)" >&2; exit 1; }
for sm in third_party/goat-bench third_party/sam3; do
    [ -f "$sm/setup.py" ] || [ -f "$sm/pyproject.toml" ] || { echo "$sm empty: git submodule update --init --recursive" >&2; exit 1; }
done

source "$(conda info --base)/etc/profile.d/conda.sh"
env_exists() { conda env list | grep -qE "^$1\s"; }

# memfrontier
env_exists "$ENV_MAIN" || conda create -n "$ENV_MAIN" python=3.9 -y
conda activate "$ENV_MAIN"
# checked separately so a rerun after a failed first attempt still installs it
python -c "import habitat_sim" 2>/dev/null \
    || conda install -n "$ENV_MAIN" $HABITAT_SIM_PKGS -c conda-forge -c aihabitat -y

export CMAKE_POLICY_VERSION_MINIMUM=3.5
pip install -r requirements_memfrontier.txt
pip install --no-deps segmentation-models-pytorch==0.3.3

# keep the editable installs from swapping torch out
CONSTRAINTS="$(mktemp)"
trap 'rm -f "$CONSTRAINTS"' EXIT
grep -E '^(torch|torchvision|numpy|transformers|timm)==' requirements_memfrontier.txt > "$CONSTRAINTS"
pip install -e third_party/goat-bench -e third_party/sam3 -c "$CONSTRAINTS" \
    --extra-index-url https://download.pytorch.org/whl/cu128

bash scripts/download_weights.sh

python -c "import torch, habitat_sim, habitat, pywavemap, sam3; print('memfrontier OK: torch', torch.__version__, '| habitat_sim', habitat_sim.__version__)"
conda deactivate

# memfrontier_local_vlm (optional)
if [ "$WITH_LOCAL_VLM" -eq 1 ]; then
    env_exists "$ENV_VLM" || conda create -n "$ENV_VLM" python=3.10 -y
    conda activate "$ENV_VLM"
    pip install -r requirements_memfrontier_local_vlm.txt
    python -c "import torch, transformers; print('memfrontier_local_vlm OK: torch', torch.__version__, '| transformers', transformers.__version__)"
    conda deactivate
fi

[ -f .env ] || cp .env.example .env

echo "Installation successful."
