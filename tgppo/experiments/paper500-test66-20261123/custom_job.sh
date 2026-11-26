#!/usr/bin/env bash
set -euo pipefail
eval_package_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$eval_package_dir/../paper-aligned-20261106/env.sh"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$eval_package_dir:$PYTHONPATH"
if [[ "${1:-}" == run ]]; then
  eval_log_dir="$RESEARCH_ROOT/tgppo/runs/paper500-test66-20261123/launcher-logs"
  mkdir -p "$eval_log_dir"
  eval_log=$(mktemp "$eval_log_dir/$(date +%Y%m%dT%H%M%S)-XXXXXX.log")
  exec > >(tee -a "$eval_log") 2>&1
  printf 'Fixed500 CPU evaluation log: %s\n' "$eval_log"
fi
exec "$TGPPO_PYTHON" -u "$eval_package_dir/runner.py" "$@"
