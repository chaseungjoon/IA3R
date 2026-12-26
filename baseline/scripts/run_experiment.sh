#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source_args=(--auto)
for arg in "$@"; do
    case "$arg" in
        --episode-dir|--episode-dir=*|--episode-uri|--episode-uri=*|--auto) source_args=(); break ;;
    esac
done
exec uv run --locked droid-fusion run ${source_args[@]+"${source_args[@]}"} "$@"
