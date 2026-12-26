#!/usr/bin/env bash
# GraspGenX (NVlabs, CVPR 2026) for grasp candidates on object point clouds.
#
#   bash scripts/setup_graspgenx.sh          # CPU build of PyTorch (on macOS it includes MPS, Apple's GPU backend)
#   bash scripts/setup_graspgenx.sh --cuda   # CUDA 13.0 build (RTX 50xx needs CUDA ≥ 12.8); harder_study.py uses it
#
# Clones the pinned commit into external/GraspGenX, makes its own Python 3.12 environment there (GraspGenX pins
# numpy 1.26; IA3R uses numpy 2) with PyTorch, and downloads on first import the released
# checkpoints (huggingface.co/adithyamurali/GraspGenXModel, ~1.6 GiB, NVIDIA Open Model License) and gripper
# descriptions (huggingface.co/datasets/adithyamurali/gripper_descriptions) into external/GraspGenX/ext/.
# scripts/graspgenx_infer.py runs inference with that environment; ia3r.graspgenx calls it.
set -euo pipefail
cd "$(dirname "$0")/.."

REPO=https://github.com/NVlabs/GraspGenX.git
REVISION=16349a5c5d5cea1da6c3b0541d60c8312f0b0db6
DEST=external/GraspGenX

if [[ -d "$DEST/.git" ]]; then
    if [[ $(git -C "$DEST" rev-parse HEAD) != "$REVISION" ]]; then
        echo "$DEST is not at $REVISION. Move it aside to install a fresh copy." >&2
        exit 1
    fi
    echo "Using $DEST at $REVISION"
else
    mkdir -p external
    GIT_LFS_SKIP_SMUDGE=1 git clone --quiet "$REPO" "$DEST"
    git -C "$DEST" checkout --quiet --detach "$REVISION"
    echo "Installed $DEST at $REVISION"
fi

if [[ ! -x "$DEST/.venv/bin/python" ]]; then
    uv venv --python 3.12 "$DEST/.venv" -q
fi
if [[ "${1:-}" == "--cuda" ]]; then
    VIRTUAL_ENV="$DEST/.venv" uv pip install -q --reinstall-package torch "torch==2.14.1" \
        --index-url https://download.pytorch.org/whl/cu130
else
    VIRTUAL_ENV="$DEST/.venv" uv pip install -q torch --index-url https://download.pytorch.org/whl/cpu
fi
VIRTUAL_ENV="$DEST/.venv" uv pip install -q -e "$DEST"

# First import clones the checkpoints and gripper descriptions (git + git-lfs).
(cd "$DEST" && .venv/bin/python -c "
from graspgenx import get_checkpoints_version_dir, get_gripper_descriptions_root
import torch
print('checkpoints', get_checkpoints_version_dir())
print('grippers   ', get_gripper_descriptions_root())
print('torch', torch.__version__, 'cuda available:', torch.cuda.is_available())
")
