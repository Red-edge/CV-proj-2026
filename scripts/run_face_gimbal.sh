#!/usr/bin/env bash
set -euo pipefail
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo_dir="$(cd -- "$script_dir/.." && pwd)"
binary="${CVPROJ_GIMBAL_BINARY:-$repo_dir/build-gimbal/cpp/cvproj_gimbal}"
config="${CVPROJ_GIMBAL_CONFIG:-$repo_dir/configs/face_gimbal_dryrun.conf}"
if [[ ! -x "$binary" ]]; then
    printf 'Build cvproj_gimbal first. Expected binary: %s\n' "$binary" >&2
    exit 2
fi
exec "$binary" --config "$config" "$@"
