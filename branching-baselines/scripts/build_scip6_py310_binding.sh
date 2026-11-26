#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PROJECT="$ROOT/research/branching-baselines"
SOURCE="$ROOT/research/tgppo/setup/TBranT/PySCIPOpt"
BUILD_SOURCE="$PROJECT/.deps/pyscipopt310-src-preflight"
BUILD_BASE="$PROJECT/.deps/pyscipopt310-build-preflight"
PYTHON="/home/duweiyue25/conda/envs/mamba-branching/bin/python"

mkdir -p "$BUILD_SOURCE"
cp -a "$SOURCE"/. "$BUILD_SOURCE"/
(cd "$BUILD_SOURCE" && SCIPOPTDIR="$ROOT/research/tgppo/solver" \
  "$PYTHON" setup.py build --build-base "$BUILD_BASE")
printf 'Built extension: %s\n' "$BUILD_BASE/lib.linux-x86_64-cpython-310/pyscipopt/scip.cpython-310-x86_64-linux-gnu.so"
