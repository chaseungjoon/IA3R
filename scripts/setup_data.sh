#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

usage() {
    cat <<'EOF'
Usage: bash scripts/setup_data.sh <dataset> [options]

  clvr          Download/cache the CLVR episode and build native RGB-D frames.
                Writes outputs/frames/clvr_native.
  clvr-1130     Rebuild the 640x360 historical CLVR baseline.
                Writes baseline/outputs/clvr_final.
  iris-1130     Rebuild the 640x360 historical IRIS baseline.
                Writes baseline/outputs/iris_final.
  scenario-a    Download the tracked Scenario A cohort to data/droid.
                Full download is about 10 GiB. Use --skip-lerobot for raw data only.

Run bash scripts/bootstrap.sh first. Existing complete inputs are reused.
Frame runs get a numbered suffix when the output directory already exists.
Options go to droid-fusion run or scripts/download_scenario_a.py (use --help).
For MuJoCo assets, run bash scripts/setup_assets.sh menagerie.
EOF
}

case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    clvr|clvr-1130|iris-1130|scenario-a) dataset=$1; shift ;;
    *) usage >&2; exit 2 ;;
esac

command -v uv >/dev/null || { echo "Install uv and run bash scripts/bootstrap.sh first." >&2; exit 1; }

case "$dataset" in
    clvr)
        exec bash scripts/prepare_frames.sh "$@"
        ;;
    clvr-1130)
        exec bash baseline/scripts/run_experiment.sh \
            --episode-uri 'gs://gresearch/robotics/droid_raw/1.0.1/CLVR/success/2023-08-06/Sun_Aug__6_19:10:50_2023' \
            --start-frame 32 --end-frame 120 --stride 4 --output "$PWD/baseline/outputs/clvr_final" "$@"
        ;;
    iris-1130)
        exec bash baseline/scripts/run_experiment.sh \
            --episode-uri 'gs://gresearch/robotics/droid_raw/1.0.1/IRIS/success/2023-06-05/Mon_Jun__5_14:39:50_2023' \
            --output "$PWD/baseline/outputs/iris_final" "$@"
        ;;
    scenario-a)
        exec uv run --locked python scripts/download_scenario_a.py "$@"
        ;;
esac
