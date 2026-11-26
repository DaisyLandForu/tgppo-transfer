#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PROJECT="$ROOT/research/branching-baselines"
PYTHON="/home/duweiyue25/conda/envs/tgppo/bin/python"
TARGET="$PROJECT/.deps/python38"
mkdir -p "$TARGET"

"$PYTHON" -m pip install --disable-pip-version-check --no-warn-script-location \
  --target "$TARGET" --no-deps torch-geometric==2.3.1 pyparsing==3.1.4
"$PYTHON" -m pip install --disable-pip-version-check --no-warn-script-location \
  --target "$TARGET" --no-deps \
  --find-links https://data.pyg.org/whl/torch-1.13.0+cu117.html \
  torch-scatter==2.1.1
