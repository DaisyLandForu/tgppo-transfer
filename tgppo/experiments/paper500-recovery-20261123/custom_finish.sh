#!/usr/bin/env bash
set -euo pipefail
package_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
frozen_dir="$package_dir/../paper500-test66-20261123"
source "$frozen_dir/../paper-aligned-20261106/env.sh"
export CUDA_VISIBLE_DEVICES=""
export PYTHONPATH="$frozen_dir:$PYTHONPATH"
exec "$TGPPO_PYTHON" -u "$package_dir/finish.py" "$@"
