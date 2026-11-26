#!/usr/bin/env bash
set -euo pipefail
recovery_package_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
source "$recovery_package_dir/../paper-aligned-20261106/env.sh"
export CUDA_VISIBLE_DEVICES=""
exec "$TGPPO_PYTHON" -u "$recovery_package_dir/supervise.py" "$@"
