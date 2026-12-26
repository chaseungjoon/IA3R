#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
    cat <<'EOF'
Usage: bash scripts/setup_assets.sh <asset>

  menagerie            Fetch the pinned Robotiq 2F-85 into data/sim/menagerie.
  baseline-references  Fetch optional pinned source checkouts into baseline/external.
                       Git LFS files are left as pointers.
  ycb                  Download the YCB meshes into data/sim/ycb (~0.85 GiB) and convert them to
                       MuJoCo assets in data/sim/ycb_mj (CoACD, CPU, ~15 min with 6 workers).
  graspgenx            GraspGenX (pinned) with CUDA PyTorch and its checkpoints in external/GraspGenX
                       (PyTorch with MPS on macOS; setup_graspgenx.sh without --cuda for a CPU-only machine).

Requires Git. Existing checkouts are kept at their current revisions.
EOF
}

checkout() (
    origin=$1
    revision=$2
    destination=$3
    sparse_dir=${4:-}

    if [[ -e "$destination" || -L "$destination" ]]; then
        if [[ ! -e "$destination/.git" ]] ||
            [[ $(git -C "$destination" rev-parse --verify HEAD) != "$revision" ]] ||
            [[ -n "$sparse_dir" && ! -f "$destination/$sparse_dir/2f85.xml" ]]; then
            echo "Expected $destination at $revision with its assets present. Move it aside to install a fresh copy." >&2
            exit 1
        fi
        echo "Using $destination at $revision"
        exit 0
    fi

    parent=$(dirname "$destination")
    mkdir -p "$parent"
    temp=$(mktemp -d "$parent/.checkout.XXXXXXXX")
    trap 'rm -rf -- "$temp"' EXIT

    git -C "$temp" init --quiet
    git -C "$temp" remote add origin "$origin"
    if [[ -n "$sparse_dir" ]]; then
        git -C "$temp" fetch --quiet --depth=1 --filter=blob:none origin "$revision"
        git -C "$temp" sparse-checkout set --cone "$sparse_dir"
    else
        git -C "$temp" fetch --quiet --depth=1 origin "$revision"
    fi
    GIT_LFS_SKIP_SMUDGE=1 git -C "$temp" checkout --quiet --detach "$revision"
    if [[ -n "$sparse_dir" && ! -f "$temp/$sparse_dir/2f85.xml" ]]; then
        echo "Missing Robotiq model in $origin at $revision" >&2
        exit 1
    fi
    mv -- "$temp" "$destination"  # destination does not exist (checked above)
    echo "Installed $destination at $revision"
)

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    menagerie|baseline-references|ycb|graspgenx) ;;
    *) usage >&2; exit 2 ;;
esac
if [[ $# != 1 ]]; then
    usage >&2
    exit 2
fi

case "$1" in
    menagerie)
        checkout https://github.com/google-deepmind/mujoco_menagerie.git \
            526cc497b73413ecd990200b926be9357c6e6b26 data/sim/menagerie robotiq_2f85
        ;;
    baseline-references)
        checkout https://github.com/droid-dataset/droid.git \
            33ae6a67274f36d2e29525b86f23a56616ef43a7 baseline/external/droid
        checkout https://github.com/frankarobotics/franka_ros.git \
            ddd2fffd9de44b02ad15b4bbb2bfa2cec4d60d98 baseline/external/franka_ros
        checkout https://github.com/stereolabs/zed-open-capture.git \
            dde69eecbebf6ef49ff39e39a5770e37cd9964d0 baseline/external/zed-open-capture
        checkout https://github.com/stereolabs/zed-examples.git \
            b3aaef6c586843ff58ea667fedff2e36d22a18b3 baseline/external/zed-examples
        checkout https://github.com/Jai2500/depthworld.git \
            6823c13ddcd96484de04604da7d52c9e12f5c86c baseline/external/depthworld
        checkout https://github.com/mikel-zhobro/droid_ez_pz.git \
            abf3553a2a0d842283e780dddeec377bd51ad9d0 baseline/external/droid-ez-pz
        ;;
    ycb)
        uv run --locked --group sim python scripts/download_ycb.py
        uv run --locked --group sim python scripts/prepare_ycb_assets.py --jobs 6
        ;;
    graspgenx)
        if [[ $(uname) == Darwin ]]; then
            bash scripts/setup_graspgenx.sh
        else
            bash scripts/setup_graspgenx.sh --cuda
        fi
        ;;
esac
