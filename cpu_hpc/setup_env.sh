#!/bin/bash
# Run ONCE on the LOGIN node (compute nodes have no internet):  bash setup_env.sh
# Creates the venv, installs CPU packages, downloads the DA3-BASE weights, runs an import test.
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh

PY="${PY:-python3}"        # override with e.g.  PY=~/miniforge3/bin/python3 bash setup_env.sh
"$PY" - <<'EOF' || { echo "This Python has no working ssl or is older than 3.10. See README step 2b."; exit 1; }
import ssl, sys
assert sys.version_info >= (3, 10), sys.version
EOF

if [ ! -d "$DA3_SRC" ]; then                # Depth Anything 3 source (official repo)
    git clone --depth 1 https://github.com/ByteDance-Seed/Depth-Anything-3.git "$WORK/depth-anything-3"
fi
mkdir -p "$WORK/weights" "$HF_HOME" "$YOLO_CONFIG_DIR" "$CACHE" "$EVAL" logs
[ -d "$VENV" ] || "$PY" -m venv "$VENV"
source "$VENV/bin/activate"
python3 -m pip install --upgrade pip
python3 -m pip install --prefer-binary torch==2.6.0 torchvision==0.21.0 \
    --index-url https://download.pytorch.org/whl/cpu --extra-index-url https://pypi.org/simple
python3 -m pip install --prefer-binary -r requirements_cpu.txt

python3 - <<EOF
from huggingface_hub import snapshot_download
print(snapshot_download("depth-anything/da3-base", local_dir="$DA3_W"))
EOF

export PYTHONPATH="$DA3_SRC:${PYTHONPATH:-}" HF_HUB_OFFLINE=1 YOLO_OFFLINE=1
python3 - <<EOF
import torch, ultralytics
from depth_anything_3.api import DepthAnything3
from models_cpu import MaskSegmenter, RawDepth
MaskSegmenter("$YOLO_W"); RawDepth("$DA3_W")
print("OK  torch", torch.__version__, "| ultralytics", ultralytics.__version__)
EOF
echo "Setup finished."
