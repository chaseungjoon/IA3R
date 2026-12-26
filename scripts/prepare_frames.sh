#!/usr/bin/env bash
# Regenerate the CLVR wrist RGB-D frames and FK poses at native 1280x720 with the baseline pipeline.
# Reuses the episode cached in baseline/data (downloads only missing files, capped at 5 GiB).
# Writes outputs/frames/clvr_native (or _01, _02, ... if it exists). Extra flags go to `droid-fusion run`.
set -euo pipefail
cd "$(dirname "$0")/.."
source_args=(--episode-uri "gs://gresearch/robotics/droid_raw/1.0.1/CLVR/success/2023-08-06/Sun_Aug__6_19:10:50_2023")
for arg in "$@"; do
    case "$arg" in
        --episode-dir|--episode-dir=*|--episode-uri|--episode-uri=*|--auto) source_args=(); break ;;
    esac
done
exec uv run --locked droid-fusion run --config configs/baseline_clvr_native.yaml \
    ${source_args[@]+"${source_args[@]}"} --start-frame 32 --end-frame 120 --stride 4 "$@"
